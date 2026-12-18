package api

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/muq9738/jinggou/app/internal/terra"
)

func localTerraRequest(r *http.Request) bool {
	peer, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || !net.ParseIP(peer).IsLoopback() {
		return false
	}
	origin, err := url.Parse(r.Header.Get("Origin"))
	if err != nil || (origin.Scheme != "http" && origin.Scheme != "https") || origin.Host != r.Host {
		return false
	}
	host := origin.Hostname()
	return host == "localhost" || net.ParseIP(host).IsLoopback()
}

func (s *Server) handleTerraReconstruction(w http.ResponseWriter, r *http.Request) {
	if !s.options.Desktop || runtime.GOOS != "windows" {
		writeError(w, 501, "Terra 对接需要 Windows 桌面版景构")
		return
	}
	if !localTerraRequest(r) {
		writeError(w, 403, "请在本机景构窗口中启动重建")
		return
	}
	var req struct {
		Name   string `json:"name"`
		Photos string `json:"photos"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil {
		writeError(w, 400, "任务参数无效")
		return
	}
	req.Name = strings.TrimSpace(req.Name)
	if req.Name == "" || strings.ContainsAny(req.Name, `<>:"/\|?*`) || strings.ContainsAny(req.Name, "\r\n\x00") || req.Name == "." || req.Name == ".." {
		writeError(w, 400, "请输入有效的任务名称")
		return
	}
	req.Photos = filepath.Clean(strings.TrimSpace(req.Photos))
	if !filepath.IsAbs(req.Photos) {
		writeError(w, 400, "请选择照片目录的绝对路径")
		return
	}
	if info, err := os.Stat(req.Photos); err != nil || !info.IsDir() {
		writeError(w, 400, "无法访问照片目录")
		return
	}
	if !s.terraMu.TryLock() {
		writeError(w, 409, "景构正在向 Terra 提交其他任务")
		return
	}
	defer s.terraMu.Unlock()
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Minute)
	defer cancel()
	if err := terra.Start(ctx, req.Name, req.Photos); err != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			writeError(w, 504, "Terra 操作超时，请检查 Terra 中的任务状态")
			return
		}
		writeError(w, 502, err.Error())
		return
	}
	writeJSON(w, 200, map[string]string{"state": "started", "name": req.Name})
}
