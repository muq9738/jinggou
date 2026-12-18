package api

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/videoframes"
)

// compatCreateRequest 兼容外部切片任务 POST /task/create 的请求体结构。
// 未声明的扩展字段会被安全忽略，避免上游增加配置项时导致 400。
type compatCreateRequest struct {
	Options compatTaskOptions `json:"options"`
}

type compatTaskOptions struct {
	Name       string `json:"name"`
	Type       string `json:"type"`
	IsPublish  bool   `json:"isPublish"`
	InputPath  string `json:"inputPath"`
	OutputPath string `json:"outputPath"`
	// OrthophotoOutputPath 让正射影像直接导出到独立目录，不与 3D Tiles 放在一起。
	OrthophotoOutputPath string             `json:"orthophotoOutputPath"`
	Settings             compatTaskSettings `json:"settings"`
}

type compatTaskSettings struct {
	ForceGimbal            bool                `json:"forceGimbal"`
	SuperResolution        bool                `json:"superResolution"`
	Fit4K                  bool                `json:"fit4K"`
	Region                 *videoframes.Region `json:"region"`
	SRS                    string              `json:"srs"`
	SRSOrigin              string              `json:"srsOrigin"`
	Is3DTiles1_1           *bool               `json:"is3DTiles1_1"`
	NoLight                *bool               `json:"noLight"`
	TextureFormat          string              `json:"textureFormat"`
	VertexCompressionLevel int                 `json:"vertexCompressionLevel"`
	BackFaceCulling        *bool               `json:"backFaceCulling"`
	IsRebuildTop           bool                `json:"isRebuildTop"`
	MandatoryDoubleSide    *bool               `json:"mandatoryDoubleSide"`
	ComputedNormal         *bool               `json:"computedNormal"`
	VertexCompress         *bool               `json:"vertexCompress"`
	Preview                *bool               `json:"preview"`
	Overwrite              *bool               `json:"overwrite"`
	MaxConcurrency         int                 `json:"maxConcurrency"`
}

// handleCompatCreateTask 接收通用倾斜摄影切片任务请求，映射为内部 jobs.Spec 并返回 201。
func (s *Server) handleCompatCreateTask(w http.ResponseWriter, r *http.Request) {
	var request compatCreateRequest
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	if err := decoder.Decode(&request); err != nil {
		writeError(w, http.StatusBadRequest, "请求体不是有效的 JSON："+err.Error())
		return
	}
	s.createCompatJob(w, r, request.Options)
}

func (s *Server) createCompatJob(w http.ResponseWriter, r *http.Request, opts compatTaskOptions) {
	kind := strings.TrimSpace(opts.Type)
	if kind != "" && !strings.EqualFold(kind, "TiltModelSlicing") && !strings.EqualFold(kind, jobs.VideoFrames) && !strings.EqualFold(kind, jobs.PhotoParams) {
		writeError(w, http.StatusBadRequest, "不支持的任务类型："+opts.Type)
		return
	}
	spec := mapCompatToSpec(opts)
	if scope := r.PathValue("scope"); scope != "" && spec.QueueName() != scope {
		writeError(w, http.StatusBadRequest, "任务类型与工具接口不一致")
		return
	}
	job, err := s.submit(spec)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{
		"id":    job.ID,
		"name":  job.Spec.Name,
		"state": job.State,
		"job":   job,
	})
}

func mapCompatToSpec(opts compatTaskOptions) jobs.Spec {
	settings := opts.Settings
	kind := strings.ToLower(strings.TrimSpace(opts.Type))
	if kind == jobs.VideoFrames || kind == jobs.PhotoParams {
		return jobs.Spec{Type: kind, ForceGimbal: settings.ForceGimbal, Name: opts.Name, Input: strings.TrimSpace(opts.InputPath), Output: strings.TrimSpace(opts.OutputPath), Region: settings.Region, SuperResolution: settings.SuperResolution, Fit4K: settings.Fit4K, Overwrite: settings.Overwrite != nil && *settings.Overwrite}
	}

	// 默认采用 Draco 压缩 + GLB 内嵌原始贴图 + 同步生成轻量预览，并允许清空覆盖已有输出目录，
	// 兼容旧切片服务在上游重跑（复用原 out 目录）时的覆盖行为；
	// 仅在显式关闭 vertexCompress 时回退 raw，显式传 preview=false / overwrite=false 时关闭对应行为。
	geometry := "draco"
	if settings.VertexCompress != nil && !*settings.VertexCompress {
		geometry = "raw"
	}

	preview := true
	if settings.Preview != nil {
		preview = *settings.Preview
	}

	overwrite := true
	if settings.Overwrite != nil {
		overwrite = *settings.Overwrite
	}

	textureFormat := "original"
	switch strings.ToLower(strings.TrimSpace(settings.TextureFormat)) {
	case "uastc", "ktx2", "ktx2_uastc":
		textureFormat = "uastc"
	case "etc1s", "ktx2_etc1s":
		textureFormat = "etc1s"
	default:
		// "default"、"original" 或其他未知值统一走保真原始纹理。
		textureFormat = "original"
	}

	threads := settings.MaxConcurrency
	if threads < 0 {
		threads = 0
	} else if threads > 64 {
		threads = 64
	}

	return jobs.Spec{
		Name:             strings.TrimSpace(opts.Name),
		Input:            filepath.FromSlash(strings.TrimSpace(opts.InputPath)),
		Output:           filepath.FromSlash(strings.TrimSpace(opts.OutputPath)),
		OrthophotoOutput: filepath.FromSlash(strings.TrimSpace(opts.OrthophotoOutputPath)),
		Threads:          threads,
		SRS:              strings.TrimSpace(settings.SRS),
		Origin:           strings.TrimSpace(settings.SRSOrigin),
		Geometry:         geometry,
		EmbedTextures:    true,
		Preview:          preview,
		RebuildTop:       settings.IsRebuildTop,
		TextureFormat:    textureFormat,
		Overwrite:        overwrite,
	}
}
