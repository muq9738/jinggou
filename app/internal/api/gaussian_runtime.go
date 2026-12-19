package api

import (
	"encoding/json"
	"net/http"
	"strings"

	"github.com/muq9738/jinggou/app/internal/gaussian"
)

func (s *Server) gaussianRuntimeRoutes(mux *http.ServeMux) {
	if s.options.GaussianRuntime == nil {
		return
	}
	const base = "/api/gaussian/runtime"
	mux.HandleFunc("GET "+base, func(w http.ResponseWriter, r *http.Request) {
		if !LocalSettingsRequest(r) {
			writeError(w, http.StatusForbidden, "请从本机界面查看照片建模引擎配置")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		writeJSON(w, http.StatusOK, s.options.GaussianRuntime.Inspect(r.Context()))
	})
	mux.HandleFunc("PUT "+base+"/settings", func(w http.ResponseWriter, r *http.Request) {
		if !LocalSettingsRequest(r) {
			writeError(w, http.StatusForbidden, "请从本机界面修改照片建模引擎配置")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		var req gaussian.RuntimeSettings
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "引擎配置参数无效")
			return
		}
		status, err := s.options.GaussianRuntime.SaveSettings(req)
		if err != nil {
			writeCodedError(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusOK, status)
	})
	mux.HandleFunc("POST "+base+"/install", func(w http.ResponseWriter, r *http.Request) {
		if !LocalSettingsRequest(r) {
			writeError(w, http.StatusForbidden, "请从本机界面安装或导入照片建模组件")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		var req gaussian.InstallRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "安装参数无效")
			return
		}
		task, err := s.options.GaussianRuntime.StartInstall(req)
		if err != nil {
			code := http.StatusBadRequest
			if key, _, ok := gaussian.ExtractCodedError(err); ok && key == "be.install.busy" {
				code = http.StatusConflict
			} else if strings.Contains(err.Error(), "正在安装") {
				code = http.StatusConflict
			}
			writeCodedError(w, code, err)
			return
		}
		writeJSON(w, http.StatusAccepted, task)
	})
	mux.HandleFunc("POST "+base+"/cancel", func(w http.ResponseWriter, r *http.Request) {
		if !LocalSettingsRequest(r) {
			writeError(w, http.StatusForbidden, "请从本机界面取消安装任务")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		writeJSON(w, http.StatusOK, map[string]any{"canceled": s.options.GaussianRuntime.Cancel()})
	})
	mux.HandleFunc("POST "+base+"/probe", func(w http.ResponseWriter, r *http.Request) {
		if !LocalSettingsRequest(r) {
			writeError(w, http.StatusForbidden, "请从本机界面检测引擎状态")
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		if reloader, ok := s.options.Runner.(interface{ ReloadGaussian() }); ok {
			reloader.ReloadGaussian()
		}
		writeJSON(w, http.StatusOK, s.options.GaussianRuntime.Inspect(r.Context()))
	})
}

func (s *Server) handlePickFile(w http.ResponseWriter, r *http.Request) {
	if s.options.PickFile == nil {
		writeError(w, http.StatusNotImplemented, "当前运行模式不支持系统文件选择器，请手动填写路径")
		return
	}
	var req struct {
		Title      string   `json:"title"`
		Extensions []string `json:"extensions"`
	}
	_ = json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<10)).Decode(&req)
	path, err := s.options.PickFile(r.Context(), req.Title, req.Extensions)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"path": path})
}
