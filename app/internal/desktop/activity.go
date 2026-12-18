package desktop

import (
	"fmt"
	"path/filepath"
	"strings"
	"sync"

	"github.com/muq9738/jinggou/app/internal/jobs"
)

// ActivitySnapshot 汇总当前活跃任务状态，用于托盘提示、菜单状态行、Dock 角标、任务栏进度与防休眠。
type ActivitySnapshot struct {
	Running          int
	Pausing          int
	Queued           int
	ActiveTotal      int
	HasProgress      bool
	ProgressFraction float64
	StatusText       string
	TooltipText      string
	BadgeText        string
}

// SummarizeActivity 根据任务列表和内置 HTTPS 监听地址计算桌面状态摘要。
func SummarizeActivity(list []jobs.Job, httpsAddr string) ActivitySnapshot {
	var snap ActivitySnapshot
	var progressSum float64
	var progressCount int
	for _, job := range list {
		switch job.State {
		case jobs.StateRunning:
			snap.Running++
			if job.Progress.Total > 0 {
				frac := float64(job.Progress.Done) / float64(job.Progress.Total)
				if frac < 0 {
					frac = 0
				} else if frac > 1 {
					frac = 1
				}
				progressSum += frac
				progressCount++
			}
		case jobs.StatePausing:
			snap.Pausing++
		case jobs.StateQueued:
			snap.Queued++
		}
	}
	snap.ActiveTotal = snap.Running + snap.Pausing + snap.Queued
	if progressCount > 0 {
		snap.HasProgress = true
		snap.ProgressFraction = progressSum / float64(progressCount)
	}

	activeExec := snap.Running + snap.Pausing
	switch {
	case activeExec > 0 && snap.Queued > 0:
		snap.StatusText = fmt.Sprintf("运行中 %d 个，排队 %d 个", activeExec, snap.Queued)
	case activeExec > 0:
		if snap.HasProgress {
			snap.StatusText = fmt.Sprintf("运行中 %d 个（%.0f%%）", activeExec, snap.ProgressFraction*100)
		} else {
			snap.StatusText = fmt.Sprintf("运行中 %d 个任务", activeExec)
		}
	case snap.Queued > 0:
		snap.StatusText = fmt.Sprintf("排队中 %d 个任务", snap.Queued)
	default:
		if port := shortPortLabel(httpsAddr); port != "" {
			snap.StatusText = fmt.Sprintf("空闲 · HTTPS %s", port)
		} else {
			snap.StatusText = "空闲 · 后台运行中"
		}
	}
	snap.TooltipText = "JingGou — " + snap.StatusText
	if snap.ActiveTotal > 0 {
		snap.BadgeText = fmt.Sprint(snap.ActiveTotal)
	}
	return snap
}

func shortPortLabel(addr string) string {
	trimmed := strings.TrimSpace(addr)
	if trimmed == "" {
		return ""
	}
	if idx := strings.LastIndex(trimmed, ":"); idx >= 0 && idx+1 < len(trimmed) {
		return trimmed[idx:]
	}
	return trimmed
}

// JobKindLabel 返回任务类型的中文简称。
func JobKindLabel(spec jobs.Spec) string {
	switch spec.Type {
	case jobs.VideoFrames:
		return "视频抽帧"
	case jobs.PhotoParams:
		return "图片补参"
	case jobs.Gaussian:
		if spec.GaussianEngine == jobs.GaussianSemantic {
			return "三维语义"
		}
		return "照片建模"
	default:
		return "格式转换"
	}
}

// JobDisplayName 提取面向通知展示的简洁任务名称。
func JobDisplayName(job jobs.Job) string {
	if name := strings.TrimSpace(job.Spec.Name); name != "" {
		return name
	}
	for _, candidate := range []string{job.Spec.Output, job.Spec.Input} {
		cleaned := strings.TrimSpace(candidate)
		if cleaned == "" {
			continue
		}
		base := filepath.Base(filepath.Clean(cleaned))
		if base != "" && base != "." && base != string(filepath.Separator) {
			return base
		}
	}
	return job.ID
}

// NotificationForJob 为进入终态（成功或失败）的任务生成系统通知标题与正文。
// 用户主动取消的任务不弹系统通知，避免打扰。
func NotificationForJob(job jobs.Job) (title, body string, ok bool) {
	kind := JobKindLabel(job.Spec)
	name := JobDisplayName(job)
	switch job.State {
	case jobs.StateSucceeded:
		return fmt.Sprintf("JingGou · %s已完成", kind), name, true
	case jobs.StateFailed:
		detail := strings.TrimSpace(job.Error)
		if detail == "" {
			detail = "请打开任务详情查看日志"
		}
		if len([]rune(detail)) > 120 {
			detail = string([]rune(detail)[:120]) + "…"
		}
		return fmt.Sprintf("JingGou · %s失败", kind), fmt.Sprintf("%s：%s", name, detail), true
	default:
		return "", "", false
	}
}

// PowerGuard 在存在活跃任务期间持有系统防休眠 / 防 App Nap 断言，空闲时自动释放。
type PowerGuard struct {
	mu      sync.Mutex
	acquire func(reason string) func()
	release func()
	active  bool
}

// NewPowerGuard 创建防休眠守卫；acquire 返回对应的释放函数。
func NewPowerGuard(acquire func(reason string) func()) *PowerGuard {
	return &PowerGuard{acquire: acquire}
}

// SetActive 根据是否存在活跃任务决定获取或释放防休眠断言。
func (g *PowerGuard) SetActive(active bool, reason string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if active == g.active {
		return
	}
	if active {
		if g.acquire != nil {
			g.release = g.acquire(reason)
		}
		g.active = true
		return
	}
	if g.release != nil {
		g.release()
		g.release = nil
	}
	g.active = false
}

// Close 强制释放可能持有的防休眠断言。
func (g *PowerGuard) Close() {
	g.SetActive(false, "")
}
