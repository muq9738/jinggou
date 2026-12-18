package desktop

import (
	"bytes"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/muq9738/jinggou/app/internal/jobs"
)

func TestTrayIconPNG(t *testing.T) {
	data := trayIconPNG()
	if len(data) == 0 {
		t.Fatal("trayIconPNG returned empty bytes")
	}
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("png.Decode failed: %v", err)
	}
	bounds := img.Bounds()
	if bounds.Dx() != 32 || bounds.Dy() != 32 {
		t.Fatalf("tray icon size = %dx%d, want 32x32", bounds.Dx(), bounds.Dy())
	}
	var transparent, opaque int
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			r, g, b, a := img.At(x, y).RGBA()
			if a == 0 {
				transparent++
				continue
			}
			opaque++
			// 模板图标应仅使用纯黑前景 + alpha，避免彩色像素在深浅色栏异常。
			if r != 0 || g != 0 || b != 0 {
				t.Fatalf("non-black pixel at (%d,%d): rgba=(%d,%d,%d,%d)", x, y, r, g, b, a)
			}
		}
	}
	if transparent == 0 || opaque == 0 {
		t.Fatalf("unexpected icon alpha distribution: transparent=%d opaque=%d", transparent, opaque)
	}
}

func TestFileWindowStateStore(t *testing.T) {
	dir := t.TempDir()
	store := NewFileWindowStateStore(dir)

	loaded, err := store.LoadWindowStates()
	if err != nil || loaded != nil {
		t.Fatalf("empty load = (%v, %v), want (nil, nil)", loaded, err)
	}

	want := map[string]mygo.WindowState{
		"main": {X: 120, Y: 80, Width: 1400, Height: 900, Maximized: true},
	}
	if err := store.SaveWindowStates(want); err != nil {
		t.Fatalf("SaveWindowStates failed: %v", err)
	}
	got, err := store.LoadWindowStates()
	if err != nil {
		t.Fatalf("LoadWindowStates failed: %v", err)
	}
	if got["main"] != want["main"] {
		t.Fatalf("loaded state = %+v, want %+v", got["main"], want["main"])
	}

	// 损坏的 JSON 文件应安全回退为空状态而不阻塞启动。
	if err := os.WriteFile(filepath.Join(dir, "window-state.json"), []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := store.LoadWindowStates(); err != nil || got != nil {
		t.Fatalf("corrupt load = (%v, %v), want (nil, nil)", got, err)
	}

	// 保存空 map 应清理状态文件。
	if err := store.SaveWindowStates(nil); err != nil {
		t.Fatalf("clear SaveWindowStates failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "window-state.json")); !os.IsNotExist(err) {
		t.Fatalf("expected state file removed, stat err=%v", err)
	}
}

func TestSummarizeActivity(t *testing.T) {
	idle := SummarizeActivity(nil, "0.0.0.0:42225")
	if idle.ActiveTotal != 0 || idle.StatusText != "空闲 · HTTPS :42225" || idle.BadgeText != "" {
		t.Fatalf("unexpected idle snapshot: %+v", idle)
	}
	idleNoHTTPS := SummarizeActivity(nil, "")
	if idleNoHTTPS.StatusText != "空闲 · 后台运行中" {
		t.Fatalf("unexpected idleNoHTTPS status: %q", idleNoHTTPS.StatusText)
	}

	running := SummarizeActivity([]jobs.Job{
		{ID: "1", State: jobs.StateRunning, Progress: jobs.Progress{Done: 1, Total: 4}},
		{ID: "2", State: jobs.StateQueued},
		{ID: "3", State: jobs.StateSucceeded},
	}, "0.0.0.0:42225")
	if running.Running != 1 || running.Queued != 1 || running.ActiveTotal != 2 {
		t.Fatalf("unexpected counts: %+v", running)
	}
	if !running.HasProgress || running.ProgressFraction != 0.25 {
		t.Fatalf("unexpected progress: %+v", running)
	}
	if running.BadgeText != "2" || !strings.Contains(running.StatusText, "运行中 1 个，排队 1 个") {
		t.Fatalf("unexpected running summary: %+v", running)
	}
}

func TestNotificationForJob(t *testing.T) {
	title, body, ok := NotificationForJob(jobs.Job{
		ID:    "j1",
		State: jobs.StateSucceeded,
		Spec:  jobs.Spec{Type: jobs.VideoFrames, Name: "航拍抽帧任务"},
	})
	if !ok || title != "JingGou · 视频抽帧已完成" || body != "航拍抽帧任务" {
		t.Fatalf("succeeded notification = (%q, %q, %v)", title, body, ok)
	}

	longErr := strings.Repeat("错", 150)
	title, body, ok = NotificationForJob(jobs.Job{
		ID:    "j2",
		State: jobs.StateFailed,
		Spec:  jobs.Spec{Output: "/tmp/project-a"},
		Error: longErr,
	})
	if !ok || title != "JingGou · 格式转换失败" || !strings.HasPrefix(body, "project-a：") || !strings.HasSuffix(body, "…") {
		t.Fatalf("failed notification = (%q, %q, %v)", title, body, ok)
	}

	if _, _, ok := NotificationForJob(jobs.Job{ID: "j3", State: jobs.StateCanceled}); ok {
		t.Fatal("canceled job should not trigger system notification")
	}
}

func TestPowerGuard(t *testing.T) {
	var acquired, released int
	g := NewPowerGuard(func(reason string) func() {
		acquired++
		return func() { released++ }
	})

	g.SetActive(false, "idle")
	if acquired != 0 || released != 0 {
		t.Fatalf("unexpected counts after idle: acquired=%d released=%d", acquired, released)
	}
	g.SetActive(true, "busy")
	g.SetActive(true, "still busy")
	if acquired != 1 || released != 0 {
		t.Fatalf("expected single acquire: acquired=%d released=%d", acquired, released)
	}
	g.SetActive(false, "done")
	g.SetActive(false, "still done")
	if acquired != 1 || released != 1 {
		t.Fatalf("expected single release: acquired=%d released=%d", acquired, released)
	}
	g.SetActive(true, "busy again")
	g.Close()
	if acquired != 2 || released != 2 {
		t.Fatalf("expected release on Close: acquired=%d released=%d", acquired, released)
	}
}
