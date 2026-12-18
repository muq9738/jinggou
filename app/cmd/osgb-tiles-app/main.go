// osgb-tiles-app 是 OSGB → 3D Tiles 转换器的桌面与 HTTP 外壳。
//
// 默认启动桌面窗口；加 --headless 只启动本机 HTTP 服务，供浏览器或自动化调用。
package main

import (
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/plugins/updater"
	"github.com/muq9738/jinggou/app/internal/api"
	"github.com/muq9738/jinggou/app/internal/desktop"
	"github.com/muq9738/jinggou/app/internal/gaussian"
	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/runner"
	"github.com/muq9738/jinggou/app/web"
)

const defaultCompatHTTPSAddr = "0.0.0.0:42225"

// version 由构建参数覆盖。
var version = "0.4.0"

func appVersion() string {
	if v := strings.TrimSpace(mygo.App.Version()); v != "" && v != "0.0.0" {
		return v
	}
	return version
}

func resolveCompatHTTPSAddr(httpsAddr, primaryAddr string, headless, primaryTLS bool) string {
	trimmed := strings.TrimSpace(httpsAddr)
	if strings.EqualFold(trimmed, "off") || strings.EqualFold(trimmed, "none") {
		return ""
	}
	if trimmed != "" {
		return trimmed
	}
	// 双击桌面窗口或浏览器模式下，自动在 0.0.0.0:42225 伴随监听内置 HTTPS 切片兼容服务；
	// --headless 模式保持仅监听 --addr（除非显式传递 --https-addr），避免影响现有自动化测试。
	if !headless && !primaryTLS && strings.TrimSpace(primaryAddr) == "127.0.0.1:0" {
		return defaultCompatHTTPSAddr
	}
	return ""
}

func serveListener(listener net.Listener, handler http.Handler, onErr func(error)) *http.Server {
	srv := &http.Server{Handler: handler, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		if err := srv.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			onErr(err)
		}
	}()
	return srv
}

func init() {
	// MyGo 要求窗口事件循环运行在进程主线程。
	runtime.LockOSThread()
}

func main() {
	if err := run(); err != nil && !errors.Is(err, context.Canceled) {
		fmt.Fprintln(os.Stderr, "osgb-tiles-app:", err)
		showStartupError(err)
		os.Exit(1)
	}
}

func run() error {
	flags := flag.NewFlagSet("osgb-tiles-app", flag.ContinueOnError)
	headless := flags.Bool("headless", false, "只启动 HTTP 服务，不打开桌面窗口")
	browser := flags.Bool("browser", false, "在默认浏览器打开界面；关闭终端或按 Ctrl+C 退出")
	addr := flags.String("addr", "127.0.0.1:0", "HTTP/HTTPS 监听地址（例如 0.0.0.0:42225）")
	httpsAddr := flags.String("https-addr", "", "伴随启动的内置 HTTPS 兼容服务地址（桌面/浏览器模式默认 0.0.0.0:42225，设为 off 禁用）")
	token := flags.String("token", os.Getenv("OSGB_TILES_TOKEN"), "可选访问令牌；留空则不启用鉴权")
	useTLS := flags.Bool("tls", false, "启用内置 HTTPS（未指定证书时自动生成并持久化自签证书）")
	tlsCert := flags.String("tls-cert", "", "HTTPS 证书 PEM 路径（与 --tls-key 配合使用）")
	tlsKey := flags.String("tls-key", "", "HTTPS 私钥 PEM 路径（与 --tls-cert 配合使用）")
	dataDir := flags.String("data-dir", "", "数据目录，保存任务索引与日志")
	sidecar := flags.String("sidecar", "", "转换器路径；默认在本程序旁或 PATH 中查找 osgb-tiles")
	maxParallel := flags.Int("max-parallel", 0, "同时运行的格式转换数（0 为自动，抽帧、补参各有独立名额）")
	showVersion := flags.Bool("version", false, "输出版本后退出")
	doctor := flags.Bool("doctor", false, "检查运行环境与转换器后退出")
	if err := flags.Parse(os.Args[1:]); err != nil {
		return err
	}
	if *headless && *browser {
		return errors.New("--headless 与 --browser 不能同时使用")
	}
	currentVersion := appVersion()
	if *showVersion {
		fmt.Printf("osgb-tiles-app %s (%s/%s)\n", currentVersion, runtime.GOOS, runtime.GOARCH)
		return nil
	}

	converter := &runner.Exec{Binary: *sidecar}
	features := converter.Features()
	if *doctor {
		fmt.Printf("平台：%s/%s\n", runtime.GOOS, runtime.GOARCH)
		fmt.Printf("转换器：%s\n", displayPath(features.Path))
		fmt.Printf("可用：%t\n", features.Available)
		fmt.Printf("结构化进度：%t\n", features.JSONEvents)
		if features.Detail != "" {
			fmt.Printf("说明：%s\n", features.Detail)
		}
		if !features.Available {
			return errors.New("转换器不可用")
		}
		return nil
	}
	if !features.Available {
		return fmt.Errorf("%s（请解压完整分发包并保留 bin 目录；--doctor 可查看检查结果）", features.Detail)
	}
	desktopMode := !*headless && !*browser
	if desktopMode {
		mygo.App.SetName(desktop.AppName)
		if *dataDir == "" && !mygo.App.RequestSingleInstanceLock() {
			// 已有运行中的 JingGou 实例，已唤醒其主窗口，本次启动直接退出。
			return nil
		}
	}
	if runtime.GOOS == "windows" && desktopMode && !mygo.WebViewAvailable() {
		return errors.New("未检测到 Microsoft WebView2 Runtime。\n\n可运行本目录的 Start Browser.cmd，无需安装 WebView2。\n如需桌面窗口，可从 https://go.microsoft.com/fwlink/p/?LinkId=2124703 下载微软安装器，以普通用户身份运行；无需选择“以管理员身份运行”。企业策略可能限制安装")
	}

	if *dataDir == "" {
		def, err := jobs.DefaultDataDir()
		if err != nil {
			return err
		}
		*dataDir = def
	}
	logDir, closeAppLog := setupAppLogging(*dataDir)
	defer closeAppLog()
	log.Printf("JingGou %s (%s/%s) 启动，数据目录：%s", currentVersion, runtime.GOOS, runtime.GOARCH, *dataDir)
	converter.DataDir = *dataDir
	converter.AppVersion = currentVersion
	converter.ReloadGaussian()
	gaussianRuntime := gaussian.NewRuntimeManager(filepath.Dir(features.Path), *dataDir, converter.ReloadGaussian)
	defer gaussianRuntime.Close()
	ffmpegName := "ffmpeg"
	if runtime.GOOS == "windows" {
		ffmpegName += ".exe"
	}
	ff := filepath.Join(filepath.Dir(features.Path), ffmpegName)
	if st, err := os.Stat(ff); err == nil && st.Mode().IsRegular() {
		converter.FFmpeg = ff
	}
	manager, err := jobs.New(jobs.Config{DataDir: *dataDir, MaxParallel: *maxParallel, Runner: converter})
	if err != nil {
		return err
	}
	defer manager.Close()

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	cleanupDone := make(chan struct{})
	go func() {
		defer close(cleanupDone)
		manager.RunArtifactCleanup(ctx)
	}()
	defer func() { cancel(); <-cleanupDone }()

	var picker *desktop.Picker
	var checkUpdates func()
	var updaterStatus func() api.UpdaterInfo
	if desktopMode {
		picker = &desktop.Picker{}
		updateSource := newGitHubUpdateSource(updateGitHubRepo)
		mygo.Updater.SetSource(updateSource)
		var updaterReady atomic.Bool
		mygo.App.WhenReady(func() { updaterReady.Store(true) })
		mygo.Use(updater.Plugin)
		if runtime.GOOS == "darwin" {
			mygo.App.SetMenu(mygo.NewMenu([]*mygo.MenuItem{
				{Label: desktop.AppName, Submenu: []*mygo.MenuItem{
					{Role: mygo.RoleAbout},
					updater.MenuItem(),
					mygo.Separator(),
					{Role: mygo.RoleHide},
					{Role: mygo.RoleHideOthers},
					{Role: mygo.RoleUnhide},
					mygo.Separator(),
					{Role: mygo.RoleQuit},
				}},
				{Role: mygo.RoleEditMenu},
				{Role: mygo.RoleWindowMenu},
			}))
		}
		checkUpdates = func() {
			if !updaterReady.Load() {
				return
			}
			updater.CheckForUpdates()
		}
		updaterStatus = func() api.UpdaterInfo {
			available := ""
			if updaterReady.Load() {
				available = updater.AvailableVersion()
			}
			return api.UpdaterInfo{
				Enabled:          mygo.Updater.Enabled(),
				AvailableVersion: available,
				ActiveProxy:      updateSource.ActiveProxy(),
				ChinaMirror:      updateSource.ChinaMirrorActive(),
			}
		}
	}
	enableTLS := *useTLS || *tlsCert != "" || *tlsKey != ""
	compatHTTPSAddr := resolveCompatHTTPSAddr(*httpsAddr, *addr, *headless, enableTLS)
	listener, err := api.Listen(*addr, *token)
	if err != nil {
		return err
	}
	defer listener.Close()
	managed := listener
	if compatHTTPSAddr != "" {
		managed, err = api.Listen(compatHTTPSAddr, *token)
		if err != nil {
			return fmt.Errorf("无法监听切片兼容端口 %s：%w", compatHTTPSAddr, err)
		}
		defer managed.Close()
	}
	serviceTLS, err := api.NewServiceTLS(*dataDir, managed.Addr().String(), *tlsCert, *tlsKey, compatHTTPSAddr != "" || enableTLS, enableTLS && compatHTTPSAddr == "")
	if err != nil {
		return err
	}
	primaryHTTPSAddr := ""
	if enableTLS {
		primaryHTTPSAddr = listener.Addr().String()
	}
	options := api.Options{
		Manager:       manager,
		FFmpeg:        converter.FFmpeg,
		Runner:        converter,
		Web:           web.Files,
		Version:       currentVersion,
		Token:         *token,
		DataDir:       *dataDir,
		LogDir:        logDir,
		MaxParallel:     manager.MaxParallel(),
		Desktop:         picker != nil,
		HTTPSAddr:       primaryHTTPSAddr,
		ServiceTLS:      serviceTLS,
		GaussianRuntime: gaussianRuntime,
		CheckUpdates:    checkUpdates,
		UpdaterStatus:   updaterStatus,
	}
	if picker != nil {
		options.Picker = picker.Pick
		options.PickVideo = picker.PickVideo
		options.PickFile = picker.PickFile
		options.Reveal = func(path string) error { return mygo.Shell.OpenPath(path) }
	}
	server, err := api.New(options)
	if err != nil {
		return err
	}
	if compatHTTPSAddr == "" {
		listener = serviceTLS.Listener(listener)
	} else if enableTLS {
		cfg, _, err := api.LoadOrGenerateTLSConfig(*tlsCert, *tlsKey, *dataDir, *addr)
		if err != nil {
			return err
		}
		listener = tls.NewListener(listener, cfg)
	}
	onServeError := func(err error) { log.Printf("HTTP 服务结束：%v", err); cancel() }
	handler := server.Handler()
	httpServer := serveListener(listener, handler, onServeError)

	var compatServer *http.Server
	var shutdownOnce sync.Once
	shutdownResources := func() {
		shutdownOnce.Do(func() {
			cancel()
			if compatServer != nil {
				shutdown, stop := context.WithTimeout(context.Background(), time.Second)
				if err := compatServer.Shutdown(shutdown); err != nil {
					_ = compatServer.Close()
				}
				stop()
			}
			shutdown, stop := context.WithTimeout(context.Background(), time.Second)
			if err := httpServer.Shutdown(shutdown); err != nil {
				_ = httpServer.Close()
			}
			stop()
			manager.Close()
		})
	}
	defer shutdownResources()

	if compatHTTPSAddr != "" {
		compatServer = serveListener(serviceTLS.Listener(managed), handler, onServeError)
		log.Printf("切片兼容服务已监听：%s", managed.Addr())
	}
	if picker != nil {
		// 热更新 Relaunch 在 OnQuit 之后重启新进程，必须提前释放数据目录锁与 42225 端口。
		mygo.App.OnQuit(shutdownResources)
	}

	url := pageURL(listener.Addr(), *token, enableTLS)
	log.Printf("界面地址：%s", pageURL(listener.Addr(), "", enableTLS))
	if *browser {
		var command *exec.Cmd
		switch runtime.GOOS {
		case "windows":
			command = exec.Command("rundll32.exe", "url.dll,FileProtocolHandler", url)
		case "darwin":
			command = exec.Command("open", url)
		default:
			command = exec.Command("xdg-open", url)
		}
		if err := command.Run(); err != nil {
			return fmt.Errorf("打开默认浏览器失败：%w", err)
		}
		log.Print("浏览器模式已启动；按 Ctrl+C 停止服务。请手动填写本机输入、输出路径")
	}
	if *headless || *browser {
		<-ctx.Done()
		return nil
	}
	effectiveHTTPS := primaryHTTPSAddr
	if compatHTTPSAddr != "" {
		effectiveHTTPS = managed.Addr().String()
	}
	openLogs := func() error {
		if logDir == "" {
			return errors.New("未配置日志目录")
		}
		if err := os.MkdirAll(logDir, 0o755); err != nil {
			return err
		}
		return mygo.Shell.OpenPath(logDir)
	}
	return desktop.RunWithPicker(ctx, desktop.Options{
		URL:          url,
		Title:        "JingGou Studio",
		DataDir:      *dataDir,
		LogDir:       logDir,
		HTTPSAddr:    effectiveHTTPS,
		Jobs:         manager,
		CheckUpdates: checkUpdates,
		OpenLogs:     openLogs,
	}, picker)
}

func pageURL(addr net.Addr, token string, https bool) string {
	host := "127.0.0.1"
	if tcp, ok := addr.(*net.TCPAddr); ok && tcp.IP != nil && !tcp.IP.IsUnspecified() {
		host = tcp.IP.String()
	}
	scheme := "http"
	if https {
		scheme = "https"
	}
	url := fmt.Sprintf("%s://%s/", scheme, net.JoinHostPort(host, fmt.Sprint(addr.(*net.TCPAddr).Port)))
	if token != "" {
		url += "?token=" + token
	}
	return url
}

func displayPath(path string) string {
	if path == "" {
		return "（未找到）"
	}
	return path
}
