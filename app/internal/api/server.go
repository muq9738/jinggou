// Package api 暴露本机 HTTP 接口与内置 Web 界面。
//
// 桌面窗口与浏览器打开同一个页面、使用同一套接口，因此两种形态的行为一致。
package api

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/runner"
)

// UpdaterInfo 报告应用内签名自动更新的状态。
type UpdaterInfo struct {
	Enabled          bool   `json:"enabled"`
	AvailableVersion string `json:"availableVersion,omitempty"`
	ActiveProxy      string `json:"activeProxy,omitempty"`
	ChinaMirror      bool   `json:"chinaMirror,omitempty"`
}

// Options 配置 Server。
type Options struct {
	Manager     *jobs.Manager
	Runner      runnerFeatures
	Web         fs.FS
	Version     string
	Token       string
	DataDir     string
	MaxParallel int
	Desktop     bool
	HTTPSAddr   string
	ServiceTLS  *ServiceTLS
	// Picker 只在桌面模式下提供，用于调起系统目录选择器。
	Picker    func(ctx context.Context) (string, error)
	PickVideo func(context.Context) (string, error)
	FFmpeg    string
	// Reveal 只在桌面模式下提供，用于在文件管理器中显示输出目录。
	Reveal func(path string) error
	// LogDir 是桌面运行日志目录（通常为 <DataDir>/logs）。
	LogDir string
	// CheckUpdates 只在桌面打包模式下提供，触发版本检查窗口。
	CheckUpdates func()
	// UpdaterStatus 返回自动更新当前配置与检测到的最新版本。
	UpdaterStatus func() UpdaterInfo
}

type runnerFeatures interface {
	Features() runner.Features
}

// Server 提供 HTTP 接口与静态页面。
type Server struct {
	options Options
	started time.Time
	terraMu sync.Mutex
}

// New 构建 Server。
func New(options Options) (*Server, error) {
	if options.Manager == nil {
		return nil, errors.New("api: 需要任务管理器")
	}
	if options.Version == "" {
		options.Version = "0.1.0"
	}
	return &Server{options: options, started: time.Now()}, nil
}

// Handler 返回完整路由。
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	if s.options.ServiceTLS != nil {
		s.options.ServiceTLS.routes(mux)
	}
	mux.HandleFunc("GET /api/health", s.handleHealth)
	mux.HandleFunc("GET /api/config", s.handleConfig)
	mux.HandleFunc("POST /api/artifacts/cleanup", func(w http.ResponseWriter, r *http.Request) {
		if !LocalSettingsRequest(r) {
			writeError(w, http.StatusForbidden, "请从本机设置页面清理产物")
			return
		}
		result, err := s.options.Manager.CleanupArtifacts(false)
		if err != nil {
			writeError(w, http.StatusInternalServerError, fmt.Sprintf("已清理 %d 个文件，清理时发生错误：%v", result.Files, err))
			return
		}
		writeJSON(w, http.StatusOK, result)
	})
	mux.HandleFunc("GET /api/doctor", s.handleDoctor)
	mux.HandleFunc("POST /api/check-updates", s.handleCheckUpdates)
	mux.HandleFunc("POST /api/open-logs", s.handleOpenLogs)
	mux.HandleFunc("POST /api/video/pick", s.handleVideoPick)
	mux.HandleFunc("POST /api/video/preview", s.handleVideoPreview)
	mux.HandleFunc("POST /api/pick-directory", s.handlePickDirectory)
	for _, scope := range []string{"", jobs.Conversions, jobs.VideoFrames, jobs.PhotoParams} {
		s.jobRoutes(mux, scope)
	}
	mux.HandleFunc("POST /api/conversions/task/create", func(w http.ResponseWriter, r *http.Request) {
		r.SetPathValue("scope", jobs.Conversions)
		s.handleCompatCreateTask(w, r)
	})
	mux.HandleFunc("POST /task/create", s.handleCompatCreateTask)
	mux.Handle("GET /", s.staticHandler())
	return s.authenticate(mux)
}

// authenticate 校验 API 的 Bearer 头或 token 查询参数（供 EventSource 使用）。
// 仅在显式配置 Token 时生效；静态界面资源不含用户数据，保持公开以便 Cesium 的 script、CSS 与 Worker 直接加载。
func (s *Server) authenticate(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if s.options.Token != "" && (strings.HasPrefix(r.URL.Path, "/api/") || strings.HasPrefix(r.URL.Path, "/task/")) {
			presented := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if presented == "" {
				presented = r.URL.Query().Get("token")
			}
			if presented != s.options.Token {
				writeError(w, http.StatusUnauthorized, "缺少或错误的访问令牌")
				return
			}
		}
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		next.ServeHTTP(w, r)
	})
}

func (s *Server) staticHandler() http.Handler {
	web := s.options.Web
	files := http.FileServerFS(web)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			writeError(w, http.StatusNotFound, "接口不存在")
			return
		}
		path := strings.TrimPrefix(r.URL.Path, "/")
		if path == "" {
			path = "index.html"
		}
		if _, err := fs.Stat(web, path); err != nil {
			// 单页界面：未知路径回落到首页，便于带状态的前端路由。
			r.URL.Path = "/"
			w.Header().Set("Cache-Control", "no-store")
			files.ServeHTTP(w, r)
			return
		}
		// 界面与逻辑同源下发：禁止缓存，避免窗口在更新后仍用旧脚本或样式。
		w.Header().Set("Cache-Control", "no-store")
		files.ServeHTTP(w, r)
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	features := s.options.Runner.Features()
	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "ok",
		"version":          s.options.Version,
		"uptimeSeconds":    int(time.Since(s.started).Seconds()),
		"sidecarAvailable": features.Available,
		"desktop":          s.options.Desktop,
	})
}

func (s *Server) httpsAddress() string {
	if t := s.options.ServiceTLS; t != nil {
		if t.enabled.Load() {
			return t.addr
		}
		return s.options.HTTPSAddr
	}
	return s.options.HTTPSAddr
}

func (s *Server) handleConfig(w http.ResponseWriter, _ *http.Request) {
	payload := map[string]any{
		"version":              s.options.Version,
		"desktop":              s.options.Desktop,
		"httpsAddr":            s.httpsAddress(),
		"updaterAvailable":     s.options.CheckUpdates != nil,
		"videoAvailable":       s.options.FFmpeg != "",
		"videoPickerAvailable": s.options.PickVideo != nil,
		"pickerAvailable":      s.options.Picker != nil,
		"revealAvailable":      s.options.Reveal != nil,
		"openLogsAvailable":    s.options.Reveal != nil && s.logDir() != "",
		"queueLimits":          s.options.Manager.QueueLimits(),
		"conversionDefaults":   s.options.Manager.ConversionDefaults(),
		"maxParallel":          s.options.MaxParallel,
		"dataDir":              s.options.DataDir,
		"sidecar":              s.options.Runner.Features(),
	}
	if s.options.UpdaterStatus != nil {
		payload["updater"] = s.options.UpdaterStatus()
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handleDoctor(w http.ResponseWriter, _ *http.Request) {
	features := s.options.Runner.Features()
	writable := false
	if s.options.DataDir != "" {
		if info, err := os.Stat(s.options.DataDir); err == nil && info.IsDir() {
			if file, err := os.CreateTemp(s.options.DataDir, ".doctor-*"); err == nil {
				file.Close()
				os.Remove(file.Name())
				writable = true
			}
		}
	}
	payload := map[string]any{
		"version":         s.options.Version,
		"platform":        runtime.GOOS + "/" + runtime.GOARCH,
		"dataDir":         s.options.DataDir,
		"logDir":          s.logDir(),
		"dataDirWritable": writable,
		"httpsAddr":       s.httpsAddress(),
		"sidecar":         features,
		"note":            "转换器为按平台打包的独立二进制；App 与命令行共用随包 native 和 SDK 运行时。",
	}
	if s.options.UpdaterStatus != nil {
		payload["updater"] = s.options.UpdaterStatus()
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) logDir() string {
	if s.options.LogDir != "" {
		return s.options.LogDir
	}
	if s.options.DataDir != "" {
		return filepath.Join(s.options.DataDir, "logs")
	}
	return ""
}

func (s *Server) handleCheckUpdates(w http.ResponseWriter, _ *http.Request) {
	if s.options.CheckUpdates == nil {
		writeError(w, http.StatusNotImplemented, "当前运行模式未启用内置自动更新")
		return
	}
	s.options.CheckUpdates()
	writeJSON(w, http.StatusAccepted, map[string]string{"status": "checking"})
}

func (s *Server) handleOpenLogs(w http.ResponseWriter, r *http.Request) {
	if !LocalSettingsRequest(r) {
		writeError(w, http.StatusForbidden, "请从本机设置页面打开日志目录")
		return
	}
	if s.options.Reveal == nil {
		writeError(w, http.StatusNotImplemented, "当前模式不支持打开文件管理器")
		return
	}
	dir := s.logDir()
	if dir == "" {
		writeError(w, http.StatusNotFound, "未配置日志目录")
		return
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		writeError(w, http.StatusInternalServerError, "无法创建日志目录："+err.Error())
		return
	}
	if err := s.options.Reveal(dir); err != nil {
		writeError(w, http.StatusInternalServerError, "无法打开日志目录："+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"path": dir})
}

func (s *Server) handlePickDirectory(w http.ResponseWriter, r *http.Request) {
	if s.options.Picker == nil {
		writeError(w, http.StatusNotImplemented, "当前模式不支持系统目录选择，请手动填写路径")
		return
	}
	path, err := s.options.Picker(r.Context())
	if err != nil {
		writeError(w, http.StatusInternalServerError, "无法打开目录选择器："+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"path": path})
}

type createRequest = jobs.Spec

// handleReveal 在文件管理器中显示任务输出目录，仅限桌面模式。
func (s *Server) handleReveal(w http.ResponseWriter, r *http.Request) {
	if s.options.Reveal == nil {
		writeError(w, http.StatusNotImplemented, "当前模式不支持打开文件管理器")
		return
	}
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	if _, err := os.Stat(job.Spec.Output); err != nil {
		writeError(w, http.StatusConflict, "输出目录尚不存在")
		return
	}
	if err := s.options.Reveal(job.Spec.Output); err != nil {
		writeError(w, http.StatusInternalServerError, "无法打开文件管理器："+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"path": job.Spec.Output})
}

func (s *Server) handleCreateJob(w http.ResponseWriter, r *http.Request) {
	body := http.MaxBytesReader(w, r.Body, 1<<20)
	var input io.Reader = body
	if r.PathValue("scope") == jobs.Conversions {
		data, err := io.ReadAll(body)
		var fields map[string]json.RawMessage
		if err != nil || json.Unmarshal(data, &fields) != nil {
			writeError(w, http.StatusBadRequest, "请求体必须是有效的 JSON 对象，且不超过 1 MiB")
			return
		}
		if raw, ok := fields["options"]; ok {
			var opts *compatTaskOptions
			if len(fields) != 1 || json.Unmarshal(raw, &opts) != nil || opts == nil {
				writeError(w, http.StatusBadRequest, "旧格式请求应仅包含 options 对象")
				return
			}
			s.createCompatJob(w, r, *opts)
			return
		}
		input = bytes.NewReader(data)
	}
	var request createRequest
	decoder := json.NewDecoder(input)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&request); err != nil {
		writeError(w, http.StatusBadRequest, "请求体不是有效的 JSON："+err.Error())
		return
	}
	if scope := r.PathValue("scope"); scope != "" {
		if request.Type != "" && request.QueueName() != scope {
			writeError(w, http.StatusBadRequest, "任务类型与工具接口不一致")
			return
		}
		if scope != jobs.Conversions {
			request.Type = scope
		}
	}
	job, err := s.submit(request)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *Server) submit(spec jobs.Spec) (jobs.Job, error) {
	if spec.Type == jobs.PhotoParams && !s.options.Runner.Features().PhotoParams {
		return jobs.Job{}, errors.New("当前转换器不支持图片补参")
	}
	if spec.Type == jobs.VideoFrames && s.options.FFmpeg == "" {
		return jobs.Job{}, errors.New("视频抽帧需要随包 FFmpeg")
	}
	return s.options.Manager.Submit(spec)
}

func (s *Server) handleListJobs(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"jobs": s.options.Manager.ListQueue(r.PathValue("scope"))})
}

func (s *Server) handleGetJob(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, job)
}

func (s *Server) handleCancelJob(w http.ResponseWriter, r *http.Request) {
	if err := s.options.Manager.Cancel(r.PathValue("id")); err != nil {
		if errors.Is(err, jobs.ErrNotFound) {
			writeJobError(w, err)
			return
		}
		writeError(w, http.StatusConflict, err.Error())
		return
	}
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *Server) handlePauseJob(w http.ResponseWriter, r *http.Request) {
	s.handlePauseResume(w, r, s.options.Manager.Pause)
}

func (s *Server) handleResumeJob(w http.ResponseWriter, r *http.Request) {
	s.handlePauseResume(w, r, s.options.Manager.Resume)
}

func (s *Server) handlePauseResume(w http.ResponseWriter, r *http.Request, action func(string) error) {
	id := r.PathValue("id")
	if _, err := s.options.Manager.Get(id); err != nil {
		writeJobError(w, err)
		return
	}
	features := s.options.Runner.Features()
	if !features.Available || !features.PauseResume || !s.options.Manager.SupportsPauseResume() {
		writeError(w, http.StatusNotImplemented, jobs.ErrPauseUnsupported.Error())
		return
	}
	if err := action(id); err != nil {
		writeError(w, http.StatusConflict, err.Error())
		return
	}
	job, err := s.options.Manager.Get(id)
	if err != nil {
		writeJobError(w, err)
		return
	}
	writeJSON(w, http.StatusAccepted, job)
}

func (s *Server) handleLogs(w http.ResponseWriter, r *http.Request) {
	after := parseInt64(r.URL.Query().Get("after"))
	limit := parseInt(r.URL.Query().Get("limit"), 500)
	lines, sequence, err := s.options.Manager.Logs(r.PathValue("id"), after, limit)
	if err != nil {
		writeJobError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"lines": lines, "sequence": sequence})
}

// handleEvents 用事件流推送状态、进度与日志；断线后可用 after 续传。
func (s *Server) handleEvents(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	// 先订阅再读取快照，避免暂停/继续恰好发生在初始快照与订阅之间而漏事件。
	channel, unsubscribe, err := s.options.Manager.Subscribe(id)
	if err != nil {
		writeJobError(w, err)
		return
	}
	defer unsubscribe()
	job, err := s.options.Manager.Get(id)
	if err != nil {
		writeJobError(w, err)
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "当前连接不支持事件流")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	after := parseInt64(r.URL.Query().Get("after"))
	send := func(kind string, payload jobs.Notification) bool {
		body, err := json.Marshal(payload)
		if err != nil {
			return false
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", kind, body); err != nil {
			return false
		}
		flusher.Flush()
		return true
	}
	lines, _, err := s.options.Manager.Logs(id, after, 5000)
	if err != nil {
		return
	}
	lastLine := after
	for i := range lines {
		line := lines[i]
		if !send("log", jobs.Notification{Kind: "log", Sequence: line.Seq, Job: job, Line: &line}) {
			return
		}
		lastLine = line.Seq
	}
	if !send("state", jobs.Notification{Kind: "state", Sequence: job.Sequence, Job: job}) {
		return
	}
	if job.State.Terminal() {
		return
	}
	heartbeat := time.NewTicker(15 * time.Second)
	defer heartbeat.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-heartbeat.C:
			if _, err := fmt.Fprint(w, ": heartbeat\n\n"); err != nil {
				return
			}
			flusher.Flush()
		case notification := <-channel:
			// 初始回放期间缓冲的旧状态不应覆盖较新的快照；日志单独按行去重。
			if notification.Kind == "state" && notification.Sequence <= job.Sequence {
				continue
			}
			if notification.Kind == "progress" && notification.Sequence < job.Sequence {
				continue
			}
			if notification.Kind == "log" && notification.Line != nil {
				if notification.Line.Seq <= lastLine {
					continue
				}
				lastLine = notification.Line.Seq
			}
			if !send(notification.Kind, notification) {
				return
			}
			if notification.Kind == "state" {
				job = notification.Job
			}
			if notification.Kind == "state" && notification.Job.State.Terminal() {
				return
			}
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(value)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}

func writeJobError(w http.ResponseWriter, err error) {
	if errors.Is(err, jobs.ErrNotFound) {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	writeError(w, http.StatusInternalServerError, err.Error())
}

func parseInt64(raw string) int64 {
	if raw == "" {
		return 0
	}
	value, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || value < 0 {
		return 0
	}
	return value
}

func parseInt(raw string, fallback int) int {
	if raw == "" {
		return fallback
	}
	value, err := strconv.Atoi(raw)
	if err != nil {
		return fallback
	}
	return value
}

// IsLoopback 报告监听地址是否只接受本机连接。
func IsLoopback(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	if host == "" {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// Listen 在 addr 上启动监听。token 保留参数兼容，当前不强制非本机地址必须提供令牌。
func Listen(addr, _ string) (net.Listener, error) {
	listener, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	return listener, nil
}
