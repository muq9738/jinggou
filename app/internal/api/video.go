package api

import (
	"encoding/base64"
	"encoding/json"
	"net/http"

	"github.com/muq9738/jinggou/app/internal/videoframes"
)

func (s *Server) handleVideoPick(w http.ResponseWriter, r *http.Request) {
	if s.options.PickVideo == nil {
		writeError(w, 501, "当前模式没有文件选择器")
		return
	}
	if !localTerraRequest(r) {
		writeError(w, 403, "请在本机窗口选择文件，或填写服务端路径")
		return
	}
	path, err := s.options.PickVideo(r.Context())
	if err != nil {
		writeError(w, 500, err.Error())
		return
	}
	writeJSON(w, 200, map[string]string{"path": path})
}

func (s *Server) handleVideoPreview(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Input string `json:"input"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil || !videoframes.ValidInput(req.Input) {
		writeError(w, 400, "请输入服务端可读取的 MP4 绝对路径")
		return
	}
	if s.options.FFmpeg == "" {
		writeError(w, 501, "视频抽帧需要随包 FFmpeg")
		return
	}
	preview, err := videoframes.Preview(r.Context(), s.options.FFmpeg, req.Input)
	if err != nil {
		writeError(w, 400, err.Error())
		return
	}
	writeJSON(w, 200, map[string]any{"image": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(preview.JPEG), "width": preview.Width, "height": preview.Height})
}
