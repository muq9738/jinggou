// Package desktop 用 MyGo 打开桌面窗口，页面由同一个本机 HTTP 服务提供。
//
// 这样桌面端与浏览器使用一份界面、一份接口；桌面端额外提供系统目录选择器、
// 系统托盘/菜单栏常驻、单实例唤醒、防休眠、后台通知与窗口状态记忆。
package desktop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/egoist/mygo"
	"github.com/muq9738/jinggou/app/internal/jobs"
)

const (
	// AppName 是桌面窗口、系统托盘与提示框使用的统一英文品牌名。
	AppName = "JingGou"
	trayID  = "jinggou-main"
)

// Options 配置桌面窗口与后台托盘行为。
type Options struct {
	URL          string
	Title        string
	DataDir      string
	LogDir       string
	HTTPSAddr    string
	Jobs         *jobs.Manager
	CheckUpdates func()
	OpenLogs     func() error
	StartHidden  bool
}

// Picker 通过系统对话框选择目录或文件；窗口未就绪时返回可读错误。
type Picker struct {
	mu     sync.Mutex
	window *mygo.Window
}

// Pick 打开系统目录选择器，用户取消时返回空路径。
func (p *Picker) Pick(ctx context.Context) (string, error) {
	return p.open(ctx, mygo.OpenDialogOptions{Title: "选择目录", Directory: true})
}

func (p *Picker) PickVideo(ctx context.Context) (string, error) {
	return p.open(ctx, mygo.OpenDialogOptions{Title: "选择航拍视频", Filters: []mygo.FileFilter{{Name: "MP4 视频", Extensions: []string{"mp4"}}}})
}

// PickFile opens a system file selector with optional extension filters.
func (p *Picker) PickFile(ctx context.Context, title string, extensions []string) (string, error) {
	if strings.TrimSpace(title) == "" {
		title = "选择文件"
	}
	opts := mygo.OpenDialogOptions{Title: title}
	if len(extensions) > 0 {
		opts.Filters = []mygo.FileFilter{{Name: title, Extensions: extensions}}
	}
	return p.open(ctx, opts)
}

func (p *Picker) open(ctx context.Context, opts mygo.OpenDialogOptions) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	p.mu.Lock()
	window := p.window
	p.mu.Unlock()
	if window == nil {
		return "", errors.New("窗口尚未就绪，请稍后重试")
	}
	opts.Parent = window
	opts.ButtonLabel = "选择"
	paths, err := mygo.Dialog.Open(opts)
	if err != nil {
		return "", err
	}
	if len(paths) == 0 {
		return "", nil
	}
	return paths[0], nil
}

// Run 打开窗口并运行 MyGo 事件循环，直到用户退出或 ctx 结束。
func Run(ctx context.Context, options Options) error {
	if ctx == nil {
		return errors.New("desktop: 需要 context")
	}
	if options.URL == "" {
		return errors.New("desktop: 需要页面地址")
	}
	return RunWithPicker(ctx, options, &Picker{})
}

// RunWithPicker 打开桌面主窗口、挂载系统托盘与后台守卫，并运行 MyGo 事件循环。
func RunWithPicker(ctx context.Context, options Options, picker *Picker) error {
	if ctx == nil {
		return errors.New("desktop: 需要 context")
	}
	if options.URL == "" {
		return errors.New("desktop: 需要页面地址")
	}
	if strings.TrimSpace(options.Title) == "" {
		options.Title = "JingGou Studio"
	}
	if options.DataDir != "" {
		mygo.App.SetWindowStateStore(NewFileWindowStateStore(options.DataDir))
	}

	var (
		mu                sync.Mutex
		mainWindow        *mygo.Window
		tray              *mygo.Tray
		lastStatusText    string
		quitting          atomic.Bool
		confirmedQuit     atomic.Bool
		confirmDialogOpen atomic.Bool
		finished          = make(chan struct{})
		finishOnce        sync.Once
		stopMonitor       = make(chan struct{})
		stopMonitorOnce   sync.Once
	)
	finish := func() { finishOnce.Do(func() { close(finished) }) }
	haltMonitor := func() { stopMonitorOnce.Do(func() { close(stopMonitor) }) }

	powerGuard := NewPowerGuard(func(reason string) func() {
		releaseAwake := mygo.Power.KeepAwake(reason, false)
		releaseRunning := mygo.Power.KeepRunning(reason)
		return func() {
			if releaseRunning != nil {
				releaseRunning()
			}
			if releaseAwake != nil {
				releaseAwake()
			}
		}
	})

	showMainWindow := func() {
		mu.Lock()
		w := mainWindow
		mu.Unlock()
		if w == nil || w.IsDestroyed() {
			return
		}
		if w.IsMinimized() {
			w.Restore()
		}
		w.Show()
		w.Focus()
		mygo.App.Focus()
	}

	var buildTrayMenu func(statusText string) *mygo.Menu
	buildTrayMenu = func(statusText string) *mygo.Menu {
		items := []*mygo.MenuItem{
			{Label: "显示 " + AppName, Click: func(*mygo.MenuItem, *mygo.Window) { showMainWindow() }},
			{Label: statusText, Disabled: true},
			mygo.Separator(),
		}
		hasActions := false
		if runtime.GOOS != "darwin" || mygo.App.IsPackaged() {
			hasActions = true
			items = append(items, &mygo.MenuItem{
				Label:   "开机自动启动",
				Type:    mygo.MenuItemCheckbox,
				Checked: mygo.App.OpenAtLogin(),
				Click: func(item *mygo.MenuItem, _ *mygo.Window) {
					if err := mygo.App.SetOpenAtLogin(item.IsChecked()); err != nil {
						log.Printf("切换开机自启失败：%v", err)
						item.SetChecked(mygo.App.OpenAtLogin())
					}
				},
			})
		}
		if options.CheckUpdates != nil {
			hasActions = true
			items = append(items, &mygo.MenuItem{
				Label: "检查更新…",
				Click: func(*mygo.MenuItem, *mygo.Window) { options.CheckUpdates() },
			})
		}
		if options.OpenLogs != nil {
			hasActions = true
			items = append(items, &mygo.MenuItem{
				Label: "打开日志目录",
				Click: func(*mygo.MenuItem, *mygo.Window) {
					if err := options.OpenLogs(); err != nil {
						log.Printf("打开日志目录失败：%v", err)
					}
				},
			})
		}
		if hasActions {
			items = append(items, mygo.Separator())
		}
		items = append(items, &mygo.MenuItem{
			Label: "退出 " + AppName,
			Click: func(*mygo.MenuItem, *mygo.Window) { mygo.App.Quit() },
		})
		return mygo.NewMenu(items)
	}

	applySnapshot := func(snap ActivitySnapshot) {
		powerGuard.SetActive(snap.Running+snap.Pausing > 0, "JingGou 正在执行实景建模与转换任务")

		mu.Lock()
		t := tray
		w := mainWindow
		statusChanged := snap.StatusText != lastStatusText
		if statusChanged {
			lastStatusText = snap.StatusText
		}
		mu.Unlock()

		if t != nil && statusChanged {
			t.SetToolTip(snap.TooltipText)
			t.SetMenu(buildTrayMenu(snap.StatusText))
		}
		mygo.App.Dock.SetBadge(snap.BadgeText)
		if w != nil && !w.IsDestroyed() {
			switch {
			case snap.HasProgress:
				w.SetProgressBar(mygo.ProgressBar{State: mygo.ProgressNormal, Value: snap.ProgressFraction})
			case snap.Running+snap.Pausing > 0:
				w.SetProgressBar(mygo.ProgressBar{State: mygo.ProgressIndeterminate})
			default:
				w.SetProgressBar(mygo.ProgressBar{State: mygo.ProgressNone})
			}
		}
	}

	// 阻止所有窗口关闭或隐藏时自动退出，保持后台托盘/菜单栏常驻。
	mygo.App.OnWindowAllClosed(func() {})

	// macOS 点击 Dock 图标时唤回已隐藏的主窗口。
	mygo.App.OnActivate(func(_ bool) {
		showMainWindow()
	})

	// 再次双击图标启动第二实例时，唤出并前置当前后台实例的主窗口。
	mygo.App.OnSecondInstance(func(_ []string, _ string) {
		showMainWindow()
	})

	// 点击系统完成/失败通知时唤回主窗口。
	mygo.App.OnNotificationClick(func(_ string) {
		showMainWindow()
	})

	// 真正退出前的保护：有运行中任务时弹窗确认，系统关机/注销时直接放行。
	mygo.App.OnBeforeQuit(func(e *mygo.QuitEvent) {
		if e.SessionEnding || confirmedQuit.Load() || options.Jobs == nil {
			quitting.Store(true)
			return
		}
		snap := SummarizeActivity(options.Jobs.List(), options.HTTPSAddr)
		if snap.ActiveTotal == 0 {
			quitting.Store(true)
			return
		}
		e.PreventDefault()
		if !confirmDialogOpen.CompareAndSwap(false, true) {
			return
		}
		go func(active ActivitySnapshot) {
			defer confirmDialogOpen.Store(false)
			mu.Lock()
			w := mainWindow
			mu.Unlock()
			var parent *mygo.Window
			if w != nil && !w.IsDestroyed() && w.IsVisible() {
				parent = w
			}
			res, err := mygo.Dialog.Message(mygo.MessageOptions{
				Parent:             parent,
				Type:               mygo.MessageWarning,
				Title:              AppName,
				Message:            fmt.Sprintf("当前有 %d 个任务尚未结束", active.ActiveTotal),
				Detail:             "退出 " + AppName + " 将中断进行中的任务，并停止本机后台服务。选择「继续后台运行」可保持任务在托盘运行。",
				Buttons:            []string{"继续后台运行", "仍然退出"},
				DefaultButton:      0,
				CancelButton:       0,
				DestructiveButtons: []int{1},
			})
			if err == nil && res.Button == 1 {
				confirmedQuit.Store(true)
				mygo.App.Quit()
			}
		}(snap)
	})

	mygo.App.OnQuitCanceled(func() {
		quitting.Store(false)
		confirmedQuit.Store(false)
	})

	mygo.App.OnQuit(func() {
		haltMonitor()
		powerGuard.Close()
		mygo.App.Dock.SetBadge("")
		mu.Lock()
		t := tray
		tray = nil
		mu.Unlock()
		if t != nil {
			t.Destroy()
		}
		finish()
	})

	// 外部信号（SIGINT / SIGTERM）触发优雅退出。
	go func() {
		select {
		case <-ctx.Done():
			confirmedQuit.Store(true)
			quitting.Store(true)
			mygo.App.Quit()
		case <-finished:
		}
	}()

	mygo.App.WhenReady(func() {
		startHidden := options.StartHidden || mygo.App.WasOpenedAtLogin()
		winOpts := mygo.WindowOptions{
			Title:                  options.Title,
			URL:                    options.URL,
			Width:                  1400,
			Height:                 900,
			MinWidth:               1020,
			MinHeight:              660,
			StateKey:               "main",
			Hidden:                 true,
			TitleBarStyle:          mygo.TitleBarHiddenInset,
			BackgroundColor:        "light-dark(#f2f2ef, #131315)",
			ConsumeActivationClick: true,
		}
		if runtime.GOOS == "darwin" {
			winOpts.Transparent = true
			winOpts.Vibrancy = mygo.VibrancyUnderWindow
		}
		window := mygo.NewWindow(winOpts)
		window.OnFileDrop(func(e *mygo.FileDropEvent) {
			if e == nil || len(e.Paths) == 0 || window.IsDestroyed() {
				return
			}
			pg := window.Page()
			if pg == nil {
				return
			}
			raw, err := json.Marshal(e.Paths)
			if err != nil {
				return
			}
			if _, err := pg.Eval("window.__jgNativeFileDrop && window.__jgNativeFileDrop(" + string(raw) + ")"); err != nil {
				log.Printf("native file drop eval failed: %v", err)
			}
		})
		if !startHidden {
			var showOnce sync.Once
			reveal := func() {
				showOnce.Do(func() {
					if window.IsDestroyed() {
						return
					}
					if window.IsMinimized() {
						window.Restore()
					}
					window.Show()
					window.Focus()
				})
			}
			window.OnReadyToShow(reveal)
			time.AfterFunc(600*time.Millisecond, reveal)
		}
		mu.Lock()
		mainWindow = window
		mu.Unlock()
		if picker != nil {
			picker.mu.Lock()
			picker.window = window
			picker.mu.Unlock()
		}

		// 点击关闭按钮时隐藏到后台托盘/菜单栏，而非直接退出进程。
		window.OnClose(func(e *mygo.CloseEvent) {
			if quitting.Load() {
				return
			}
			e.PreventDefault()
			window.Hide()
		})
		window.OnClosed(func() {
			if quitting.Load() {
				finish()
			}
		})

		initialSnap := SummarizeActivity(nil, options.HTTPSAddr)
		if options.Jobs != nil {
			initialSnap = SummarizeActivity(options.Jobs.List(), options.HTTPSAddr)
		}
		createdTray, err := mygo.NewTray(mygo.TrayOptions{
			ID:             trayID,
			Icon:           trayIconPNG(),
			IconIsTemplate: true,
			ToolTip:        initialSnap.TooltipText,
			Menu:           buildTrayMenu(initialSnap.StatusText),
		})
		if err != nil {
			log.Printf("创建系统托盘失败：%v", err)
		} else {
			// Windows 左键点击托盘图标直接唤出主窗口，右键弹托盘菜单；
			// macOS 菜单栏点击直接展开菜单，点 Dock 图标也可唤回主窗口。
			if runtime.GOOS != "darwin" {
				createdTray.OnClick(showMainWindow)
			}
			mu.Lock()
			tray = createdTray
			lastStatusText = initialSnap.StatusText
			mu.Unlock()
		}
		applySnapshot(initialSnap)

		if options.Jobs != nil {
			events, unsubscribe := options.Jobs.SubscribeAll()
			go func() {
				defer unsubscribe()
				seenStates := map[string]jobs.State{}
				for _, j := range options.Jobs.List() {
					seenStates[j.ID] = j.State
				}
				var lastProgressAt time.Time
				for {
					select {
					case <-stopMonitor:
						return
					case note := <-events:
						now := time.Now()
						if note.Kind == "progress" && now.Sub(lastProgressAt) < 400*time.Millisecond {
							continue
						}
						if note.Kind == "progress" {
							lastProgressAt = now
						}
						if note.Kind == "state" {
							prev, existed := seenStates[note.Job.ID]
							seenStates[note.Job.ID] = note.Job.State
							if (!existed || prev != note.Job.State) && (note.Job.State == jobs.StateSucceeded || note.Job.State == jobs.StateFailed) {
								mu.Lock()
								w := mainWindow
								mu.Unlock()
								inBackground := w == nil || w.IsDestroyed() || !w.IsVisible() || !w.IsFocused()
								if inBackground {
									if title, body, ok := NotificationForJob(note.Job); ok {
										n := mygo.NewNotification(mygo.NotificationOptions{
											ID:    "job-" + note.Job.ID,
											Title: title,
											Body:  body,
											Group: "jinggou-jobs",
										})
										if err := n.Show(); err != nil {
											log.Printf("发送系统通知失败：%v", err)
										}
									}
								}
							}
						}
						applySnapshot(SummarizeActivity(options.Jobs.List(), options.HTTPSAddr))
					}
				}
			}()
		}
	})

	err := mygo.App.Run()
	haltMonitor()
	powerGuard.Close()
	switch {
	case err == nil:
	case strings.Contains(err.Error(), "App.Run called twice"):
		// 事件循环已由其他组件持有：改为等待退出完成。
	default:
		return err
	}
	select {
	case <-finished:
	case <-ctx.Done():
	}
	return ctx.Err()
}
