package api

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"math"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/muq9738/jinggou/app/internal/gaussian"
	"github.com/muq9738/jinggou/app/internal/jobs"
)

var semanticFileContentTypes = map[string]string{
	".bin":     "application/octet-stream",
	".csv":     "text/csv; charset=utf-8",
	".dxf":     "application/dxf; charset=utf-8",
	".geojson": "application/geo+json; charset=utf-8",
	".glb":     "model/gltf-binary",
	".gltf":    "model/gltf+json",
	".json":    "application/json; charset=utf-8",
	".ktx2":    "image/ktx2",
	".mtl":     "text/plain; charset=utf-8",
	".npy":     "application/octet-stream",
	".obj":     "text/plain; charset=utf-8",
	".pcd":     "application/octet-stream",
	".ply":     "application/octet-stream",
	".spz":     "application/octet-stream",
	".jpg":     "image/jpeg",
	".jpeg":    "image/jpeg",
	".png":     "image/png",
}

func (s *Server) runnerBinDir() string {
	features := s.options.Runner.Features()
	if features.Path != "" {
		return filepath.Dir(features.Path)
	}
	return ""
}

func (s *Server) isSemanticReady(ctx context.Context) bool {
	features := s.options.Runner.Features()
	if features.SemanticAvailable {
		return true
	}
	if s.options.GaussianRuntime != nil {
		return s.options.GaussianRuntime.Inspect(ctx).Semantic.Ready
	}
	return false
}

type appendSemanticRequest struct {
	Backend string `json:"backend,omitempty"`
	Export  *bool  `json:"export,omitempty"`
	Name    string `json:"name,omitempty"`
}

func (s *Server) handleSemanticStatus(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	hasManifest := false
	if _, err := gaussian.ResolveJobSemanticDir(job); err == nil {
		hasManifest = true
	}
	runtimeReady := s.isSemanticReady(r.Context())
	runtimeDetail := ""
	runtimeDevice := ""
	if s.options.GaussianRuntime != nil {
		st := s.options.GaussianRuntime.Inspect(r.Context()).Semantic
		runtimeReady = st.Ready
		runtimeDetail = st.Detail
		runtimeDevice = st.Device
	} else {
		f := s.options.Runner.Features()
		if !runtimeReady {
			runtimeDetail = f.SemanticError
		} else {
			runtimeDetail = "原生三维智能解译引擎已就绪"
		}
	}
	var activeJob *jobs.Job
	for _, candidate := range s.options.Manager.List() {
		if candidate.Spec.GaussianEngine == jobs.GaussianSemantic && candidate.Spec.SourceJobID == job.ID {
			if candidate.State == jobs.StateQueued || candidate.State == jobs.StateRunning {
				cp := candidate
				activeJob = &cp
				break
			}
		}
	}
	resp := map[string]any{
		"jobId":         job.ID,
		"hasSemantic":   hasManifest,
		"runtimeReady":  runtimeReady,
		"runtimeDetail": runtimeDetail,
		"runtimeDevice": runtimeDevice,
		"canAnalyze":    job.State == jobs.StateSucceeded && (job.Spec.Type == "" || job.Spec.Type == jobs.Gaussian),
	}
	if activeJob != nil {
		resp["activeJobId"] = activeJob.ID
		resp["activeJobState"] = activeJob.State
		resp["activeStage"] = activeJob.Progress.Stage
		resp["activeDone"] = activeJob.Progress.Done
		resp["activeTotal"] = activeJob.Progress.Total
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleAppendSemantic(w http.ResponseWriter, r *http.Request) {
	origJob, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	if origJob.State != jobs.StateSucceeded {
		writeKeyedError(w, http.StatusConflict, "be.semantic.parentNotDone", "原任务尚未成功完成，不能追加语义分析")
		return
	}
	if origJob.Spec.Type != "" && origJob.Spec.Type != jobs.Gaussian {
		writeKeyedError(w, http.StatusBadRequest, "be.semantic.unsupportedType", "仅支持对实景网格、高斯泼溅或格式转换任务追加三维语义分析")
		return
	}
	var req appendSemanticRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, "请求参数无效："+err.Error())
		return
	}
	if !s.isSemanticReady(r.Context()) {
		msg := s.options.Runner.Features().SemanticError
		if msg == "" {
			msg = "三维语义分割环境未就绪，请在引擎管理中配置"
		}
		writeError(w, http.StatusBadRequest, "三维语义分割不可用："+msg)
		return
	}
	exportAssets := true
	if req.Export != nil {
		exportAssets = *req.Export
	}
	semOut := filepath.Join(origJob.Spec.Output, "semantic")
	if origJob.Spec.GaussianEngine == jobs.GaussianSemantic {
		semOut = origJob.Spec.Output
	}
	name := strings.TrimSpace(req.Name)
	if name == "" && origJob.Spec.Name != "" {
		if strings.HasSuffix(origJob.Spec.Name, "语义分析") {
			name = origJob.Spec.Name
		} else {
			name = origJob.Spec.Name + " · 语义分析"
		}
	}
	backend := strings.TrimSpace(req.Backend)
	if backend == "" {
		backend = "balanced"
	}
	spec := jobs.Spec{
		Type:             jobs.Gaussian,
		GaussianEngine:   jobs.GaussianSemantic,
		SourceJobID:      origJob.ID,
		Input:            origJob.Spec.Input,
		Output:           semOut,
		Name:             name,
		SemanticAnalysis: true,
		SemanticBackend:  backend,
		SemanticExport:   exportAssets,
	}
	created, err := s.options.Manager.Submit(spec)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, created)
}

func (s *Server) handleSemanticManifest(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	semDir, err := gaussian.ResolveJobSemanticDir(job)
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.noManifest", "该任务尚未生成三维语义清单")
		return
	}
	data, err := os.ReadFile(filepath.Join(semDir, "semantic_manifest.json"))
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.readManifestFailed", "无法读取 semantic_manifest.json")
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (s *Server) handleSemanticPoints(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	semDir, err := gaussian.ResolveJobSemanticDir(job)
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.noAssets", "该任务尚未生成三维语义资产")
		return
	}
	target := strings.TrimSpace(r.URL.Query().Get("target"))
	if target == "" {
		target = "auto"
	}
	if target != "auto" && target != "points" && target != "gaussian" {
		writeKeyedError(w, http.StatusBadRequest, "be.semantic.badTarget", "target 必须为 auto、points 或 gaussian")
		return
	}
	format := strings.TrimSpace(r.URL.Query().Get("format"))
	if format == "" {
		format = "bin"
	}
	if format != "bin" && format != "json" {
		writeKeyedError(w, http.StatusBadRequest, "be.semantic.badFormat", "format 必须为 bin 或 json")
		return
	}
	maxPoints := parseInt(r.URL.Query().Get("maxPoints"), 400000)
	if format == "json" && maxPoints > 50000 {
		maxPoints = 50000
	}
	if maxPoints < 1000 {
		maxPoints = 1000
	}
	if maxPoints > 2000000 {
		maxPoints = 2000000
	}

	var meta gaussian.SemanticPointsMeta
	resolvedTarget := target
	if resolvedTarget == "auto" {
		resolvedTarget = "points"
	}
	cacheBin := filepath.Join(semDir, "preview_points_"+resolvedTarget+"_"+strconv.Itoa(maxPoints)+".bin")
	cacheMeta := filepath.Join(semDir, "preview_points_"+resolvedTarget+"_"+strconv.Itoa(maxPoints)+".json")
	manifestInfo, mErr := os.Stat(filepath.Join(semDir, "semantic_manifest.json"))
	binInfo, bErr := os.Stat(cacheBin)
	metaBytes, metaErr := os.ReadFile(cacheMeta)
	if mErr == nil && bErr == nil && metaErr == nil && !binInfo.ModTime().Before(manifestInfo.ModTime()) && json.Unmarshal(metaBytes, &meta) == nil {
		meta.Path = cacheBin
	} else {
		meta, err = gaussian.BuildSemanticPointsStream(r.Context(), s.runnerBinDir(), s.options.DataDir, semDir, target, maxPoints)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
	}

	if format == "json" {
		raw, err := os.ReadFile(meta.Path)
		if err != nil {
			writeKeyedError(w, http.StatusInternalServerError, "be.semantic.readPointsFailed", "无法读取语义点流缓存")
			return
		}
		count := len(raw) / 24
		type semanticPointRow struct {
			X          float32 `json:"x"`
			Y          float32 `json:"y"`
			Z          float32 `json:"z"`
			ClassID    int     `json:"class_id"`
			InstanceID int     `json:"instance_id"`
			Confidence float32 `json:"confidence"`
		}
		rows := make([]semanticPointRow, 0, count)
		for i := 0; i < count; i++ {
			off := i * 24
			rows = append(rows, semanticPointRow{
				X:          math.Float32frombits(binary.LittleEndian.Uint32(raw[off : off+4])),
				Y:          math.Float32frombits(binary.LittleEndian.Uint32(raw[off+4 : off+8])),
				Z:          math.Float32frombits(binary.LittleEndian.Uint32(raw[off+8 : off+12])),
				ClassID:    int(math.Float32frombits(binary.LittleEndian.Uint32(raw[off+12 : off+16]))),
				InstanceID: int(math.Float32frombits(binary.LittleEndian.Uint32(raw[off+16 : off+20]))),
				Confidence: math.Float32frombits(binary.LittleEndian.Uint32(raw[off+20 : off+24])),
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"target":      meta.Target,
			"total_count": meta.TotalCount,
			"count":       len(rows),
			"stride":      6,
			"points":      rows,
		})
		return
	}

	f, err := os.Open(meta.Path)
	if err != nil {
		writeKeyedError(w, http.StatusInternalServerError, "be.semantic.openPointsFailed", "无法打开语义点流文件")
		return
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Target", meta.Target)
	w.Header().Set("X-Total-Count", strconv.Itoa(meta.TotalCount))
	w.Header().Set("X-Point-Count", strconv.Itoa(meta.Count))
	w.Header().Set("X-Stride", strconv.Itoa(meta.Stride))
	http.ServeContent(w, r, filepath.Base(meta.Path), info.ModTime(), f)
}

func (s *Server) handleSemanticOverrides(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	semDir, err := gaussian.ResolveJobSemanticDir(job)
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.noAssets", "该任务尚未生成三维语义资产")
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 2<<20))
	if err != nil {
		writeError(w, http.StatusBadRequest, "读取修订请求失败："+err.Error())
		return
	}
	var check map[string]any
	if err := json.Unmarshal(body, &check); err != nil {
		writeError(w, http.StatusBadRequest, "修订请求必须是有效 JSON："+err.Error())
		return
	}
	action, _ := check["action"].(string)
	switch strings.ToLower(strings.TrimSpace(action)) {
	case "reclassify", "merge", "split", "undo", "reset":
	default:
		writeKeyedError(w, http.StatusBadRequest, "be.semantic.badAction", "action 必须为 reclassify、merge、split、undo 或 reset")
		return
	}
	resultRaw, err := gaussian.ApplySemanticOverride(r.Context(), s.runnerBinDir(), s.options.DataDir, semDir, body)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	var payload map[string]any
	if err := json.Unmarshal(resultRaw, &payload); err != nil {
		writeKeyedError(w, http.StatusInternalServerError, "be.semantic.parseOverrideFailed", "解析修订结果失败")
		return
	}
	if manifestBytes, err := os.ReadFile(filepath.Join(semDir, "semantic_manifest.json")); err == nil {
		var manifestObj any
		if json.Unmarshal(manifestBytes, &manifestObj) == nil {
			payload["manifest"] = manifestObj
		}
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handleSemanticExport(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	semDir, err := gaussian.ResolveJobSemanticDir(job)
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.noAssets", "该任务尚未生成三维语义资产")
		return
	}
	var req gaussian.ExportSemanticRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 256<<10)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, "导出参数无效："+err.Error())
		return
	}
	scope := r.PathValue("scope")
	baseURL := "/api/jobs/" + job.ID + "/semantic/files/"
	if scope != "" {
		baseURL = "/api/" + scope + "/jobs/" + job.ID + "/semantic/files/"
	}

	needs3DExport := len(req.Classes) > 0 || len(req.Instances) > 0 || req.FullCloud || req.CleanScene || (req.Tiles3D != nil && *req.Tiles3D) || !req.Survey
	payload := map[string]any{}
	if needs3DExport {
		jobOutputDir := job.Spec.Output
		if job.Spec.GaussianEngine == jobs.GaussianSemantic {
			jobOutputDir = filepath.Dir(job.Spec.Output)
		}
		resultRaw, err := gaussian.ExportSemanticAssets(r.Context(), s.runnerBinDir(), s.options.DataDir, jobOutputDir, semDir, req)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if err := json.Unmarshal(resultRaw, &payload); err != nil {
			writeKeyedError(w, http.StatusInternalServerError, "be.semantic.parseExportFailed", "解析导出结果失败")
			return
		}
	}
	if req.Survey {
		surveyRes, err := gaussian.ExportSemanticSurvey(semDir)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		payload["survey"] = surveyRes
		if !needs3DExport {
			payload["export_runtime_seconds"] = surveyRes.ElapsedSeconds
		}
	}
	if manifestBytes, err := os.ReadFile(filepath.Join(semDir, "semantic_manifest.json")); err == nil {
		var manifestObj any
		if json.Unmarshal(manifestBytes, &manifestObj) == nil {
			payload["manifest"] = manifestObj
		}
	}
	payload["filesBaseUrl"] = baseURL
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handleSemanticFile(w http.ResponseWriter, r *http.Request) {
	job, err := s.options.Manager.Get(r.PathValue("id"))
	if err != nil {
		writeJobError(w, err)
		return
	}
	semDir, err := gaussian.ResolveJobSemanticDir(job)
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.noAssets", "该任务尚未生成三维语义资产")
		return
	}
	name := r.PathValue("path")
	if name == "" || !fs.ValidPath(name) || strings.Contains(name, `\`) {
		writeKeyedError(w, http.StatusBadRequest, "be.semantic.badFilePath", "语义文件路径无效")
		return
	}
	root, err := os.OpenRoot(semDir)
	if err != nil {
		writeKeyedError(w, http.StatusConflict, "be.semantic.dirUnreadable", "语义输出目录不可读取")
		return
	}
	defer root.Close()
	file, err := root.Open(name)
	if err != nil {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.fileUnreadable", "语义文件不存在或不可读取")
		return
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil || !info.Mode().IsRegular() {
		writeKeyedError(w, http.StatusNotFound, "be.semantic.fileMissing", "语义文件不存在")
		return
	}
	if ct := semanticFileContentTypes[strings.ToLower(path.Ext(name))]; ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	if r.URL.Query().Get("download") == "1" {
		w.Header().Set("Content-Disposition", `attachment; filename="`+path.Base(name)+`"`)
	}
	w.Header().Set("Cache-Control", "no-store")
	http.ServeContent(w, r, path.Base(name), info.ModTime(), file)
}
