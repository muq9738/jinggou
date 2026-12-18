package gaussian

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/process"
)

// SemanticRuntime holds the resolved native C++20 engine (preferred) and/or legacy Python
// environment for 2D/3D semantic segmentation, interactive overrides, and asset export.
type SemanticRuntime struct {
	NativeBin         string
	ModelsDir         string
	NativeReady2D     bool
	NativeAccelerator string
	Native2DEP        string
	IsNative          bool
	Python            string
	PackageDir        string
	Device            string
	Models            []string
	Detail            string
}

type nativeSemanticCaps struct {
	Engine            string   `json:"engine"`
	Accelerator       string   `json:"accelerator"`
	AcceleratorDevice string   `json:"accelerator_device"`
	ORTAvailable      bool     `json:"ort_available"`
	ORTVersion        string   `json:"ort_version"`
	Preferred2DEP     string   `json:"preferred_2d_ep"`
	ModelsDir         string   `json:"models_dir"`
	AvailableModels   []string `json:"available_models"`
	ReadyFor2D        bool     `json:"ready_for_2d"`
	ReadyFor3D        bool     `json:"ready_for_3d_export_overrides"`
}

func resolveWindowsSemanticOrtLib(binDir, dataDir, modelsDir string, cfg RuntimeSettings) string {
	for _, envKey := range []string{"JINGGOU_SEMANTIC_ORT_LIB", "UAV_SEMANTIC_ORT_LIB"} {
		if env := strings.TrimSpace(os.Getenv(envKey)); env != "" {
			return filepath.Clean(env)
		}
	}
	var candidates []string
	if modelsDir != "" {
		candidates = append(candidates,
			filepath.Join(modelsDir, "ort", "onnxruntime.dll"),
			filepath.Join(modelsDir, "onnxruntime.dll"),
		)
	}
	if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
		candidates = append(candidates,
			filepath.Join(dir, "semantic_ort", "onnxruntime.dll"),
			filepath.Join(dir, "ort", "onnxruntime.dll"),
			filepath.Join(dir, "venv-semantic", "Lib", "site-packages", "onnxruntime", "capi", "onnxruntime.dll"),
			filepath.Join(dir, "venv", "Lib", "site-packages", "onnxruntime", "capi", "onnxruntime.dll"),
			filepath.Join(dir, "colmap", "bin", "onnxruntime.dll"),
		)
	}
	if binDir != "" {
		candidates = append(candidates,
			filepath.Join(binDir, "ort", "onnxruntime.dll"),
			filepath.Join(binDir, "semantic_ort", "onnxruntime.dll"),
			filepath.Join(binDir, "onnxruntime.dll"),
		)
	}
	return firstExistingFile(candidates...)
}

func semanticNativeEnv(binDir, dataDir, modelsDir string, cfg RuntimeSettings) []string {
	if runtime.GOOS != "windows" {
		return nil
	}
	ortLib := resolveWindowsSemanticOrtLib(binDir, dataDir, modelsDir, cfg)
	var extraDirs []string
	seen := map[string]struct{}{}
	addDir := func(d string) {
		if d == "" {
			return
		}
		clean := filepath.Clean(d)
		key := strings.ToLower(clean)
		if _, ok := seen[key]; ok {
			return
		}
		if info, err := os.Stat(clean); err == nil && info.IsDir() {
			seen[key] = struct{}{}
			extraDirs = append(extraDirs, clean)
		}
	}
	if ortLib != "" {
		addDir(filepath.Dir(ortLib))
	}
	if modelsDir != "" {
		addDir(filepath.Join(modelsDir, "ort"))
	}
	if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
		addDir(filepath.Join(dir, "semantic_ort"))
		addDir(filepath.Join(dir, "ort"))
		for _, venv := range []string{"venv-semantic", "venv"} {
			sp := filepath.Join(dir, venv, "Lib", "site-packages")
			addDir(filepath.Join(sp, "nvidia", "cuda_runtime", "bin"))
			addDir(filepath.Join(sp, "nvidia", "cudnn", "bin"))
			addDir(filepath.Join(sp, "nvidia", "cublas", "bin"))
			addDir(filepath.Join(sp, "torch", "lib"))
		}
	}
	if ortLib == "" && len(extraDirs) == 0 {
		return nil
	}
	env := make([]string, 0, len(os.Environ())+2)
	pathKey := "PATH"
	existingPath := ""
	hasOrtEnv := false
	for _, entry := range os.Environ() {
		k, v, ok := strings.Cut(entry, "=")
		if !ok {
			env = append(env, entry)
			continue
		}
		if strings.EqualFold(k, "PATH") {
			pathKey = k
			existingPath = v
			continue
		}
		if (strings.EqualFold(k, "JINGGOU_SEMANTIC_ORT_LIB") || strings.EqualFold(k, "UAV_SEMANTIC_ORT_LIB")) && strings.TrimSpace(v) != "" {
			hasOrtEnv = true
		}
		env = append(env, entry)
	}
	if ortLib != "" && !hasOrtEnv {
		env = append(env, "UAV_SEMANTIC_ORT_LIB="+ortLib)
	}
	if len(extraDirs) > 0 {
		joined := strings.Join(extraDirs, string(os.PathListSeparator))
		if existingPath != "" {
			joined += string(os.PathListSeparator) + existingPath
		}
		env = append(env, pathKey+"="+joined)
	} else if existingPath != "" {
		env = append(env, pathKey+"="+existingPath)
	}
	return env
}

func resolveNativeSemanticDevice(cfgDevice string, caps nativeSemanticCaps) string {
	device := strings.TrimSpace(strings.ToLower(cfgDevice))
	if device != "" && device != "auto" {
		return device
	}
	switch strings.ToLower(strings.TrimSpace(caps.Preferred2DEP)) {
	case "tensorrt", "trt":
		return "tensorrt"
	case "cuda":
		return "cuda"
	default:
		// Never return "cpu_simd" when 2D runs on GPU; "auto" lets C++ pick best 2D EP + 3D accelerator.
		if strings.EqualFold(caps.Accelerator, "apple_metal") {
			return "apple_metal"
		}
		if strings.EqualFold(caps.Accelerator, "win_cuda") {
			return "cuda"
		}
		return "auto"
	}
}

func probeSemanticNative(ctx context.Context, nativeBin, binDir, dataDir, modelsDir string, cfg RuntimeSettings) (nativeSemanticCaps, error) {
	args := []string{"--capabilities"}
	if modelsDir != "" {
		args = append(args, "--models-dir", modelsDir)
	}
	cmd := process.CommandContext(ctx, nativeBin, args...)
	if env := semanticNativeEnv(binDir, dataDir, modelsDir, cfg); len(env) > 0 {
		cmd.Env = env
	}
	out, err := cmd.Output()
	if err != nil {
		return nativeSemanticCaps{}, err
	}
	var caps nativeSemanticCaps
	if err := json.Unmarshal(out, &caps); err != nil {
		return nativeSemanticCaps{}, err
	}
	return caps, nil
}

type semanticProbeResult struct {
	Python       string   `json:"python"`
	Torch        string   `json:"torch"`
	MPS          bool     `json:"mps"`
	CUDA         bool     `json:"cuda"`
	Transformers string   `json:"transformers"`
	CV2          bool     `json:"cv2"`
	Scipy        bool     `json:"scipy"`
	Plyfile      bool     `json:"plyfile"`
	PIL          bool     `json:"pil"`
	CachedModels []string `json:"cachedModels"`
}

func probeSemanticPython(ctx context.Context, pyPath string) (semanticProbeResult, error) {
	script := `import json, os, sys
from pathlib import Path
out = {
  "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
  "torch": "", "mps": False, "cuda": False, "transformers": "",
  "cv2": False, "scipy": False, "plyfile": False, "pil": False, "cachedModels": []
}
try:
  import torch
  out["torch"] = getattr(torch, "__version__", "")
  out["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
  out["cuda"] = bool(torch.cuda.is_available())
except Exception:
  pass
try:
  import transformers
  out["transformers"] = getattr(transformers, "__version__", "")
except Exception:
  pass
for mod, key in [("cv2", "cv2"), ("scipy", "scipy"), ("plyfile", "plyfile"), ("PIL.Image", "pil")]:
  try:
    __import__(mod)
    out[key] = True
  except Exception:
    pass
hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))
for name in ["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small", "facebook/mask2former-swin-base-ade-semantic"]:
  slug = "models--" + name.replace("/", "--")
  if (hub / slug).is_dir():
    out["cachedModels"].append(name)
print(json.dumps(out))`
	cmd := process.CommandContext(ctx, pyPath, "-B", "-c", script)
	out, err := cmd.Output()
	if err != nil {
		return semanticProbeResult{}, err
	}
	var parsed semanticProbeResult
	if err := json.Unmarshal(out, &parsed); err != nil {
		return semanticProbeResult{}, err
	}
	return parsed, nil
}

// DiscoverSemantic probes the native C++20 semantic engine first (zero Python runtime),
// falling back to the optional Python environment only when native static 2D models are absent.
func DiscoverSemantic(ctx context.Context, binDir, dataDir string, explicit *RuntimeSettings) (SemanticRuntime, error) {
	var cfg RuntimeSettings
	if explicit != nil {
		cfg = *explicit
		cfg.normalize()
	} else if dataDir != "" {
		if loaded, err := LoadRuntimeSettings(dataDir); err == nil {
			cfg = loaded
		}
	}
	if ctx == nil {
		ctx = context.Background()
	}

	nativeBin := ResolveSemanticNativeBin(binDir, dataDir, cfg)
	modelsDir := ResolveSemanticModelsDir(binDir, dataDir, cfg)
	var nativeCaps nativeSemanticCaps
	hasNative := false
	if nativeBin != "" {
		if caps, err := probeSemanticNative(ctx, nativeBin, binDir, dataDir, modelsDir, cfg); err == nil && caps.ReadyFor3D {
			nativeCaps = caps
			hasNative = true
			if caps.ModelsDir != "" {
				modelsDir = caps.ModelsDir
			}
			if caps.ReadyFor2D {
				device := resolveNativeSemanticDevice(cfg.SemanticDevice, caps)
				detail := fmt.Sprintf("C++20 原生引擎 · %s · 2D:%s · %d 个航拍模型",
					caps.AcceleratorDevice, caps.Preferred2DEP, len(caps.AvailableModels))
				if caps.ORTVersion != "" && !strings.Contains(caps.Preferred2DEP, "MPSGraph") {
					detail = fmt.Sprintf("C++20 原生引擎 · %s · 2D:%s (ORT %s) · %d 个航拍模型",
						caps.AcceleratorDevice, caps.Preferred2DEP, caps.ORTVersion, len(caps.AvailableModels))
				}
				return SemanticRuntime{
					NativeBin:         nativeBin,
					ModelsDir:         modelsDir,
					NativeReady2D:     true,
					NativeAccelerator: caps.Accelerator,
					Native2DEP:        caps.Preferred2DEP,
					IsNative:          true,
					Device:            device,
					Models:            caps.AvailableModels,
					Detail:            detail,
				}, nil
			}
		}
	}

	pkgDir := ResolveSemanticPackageDir(binDir)
	if pkgDir == "" {
		if hasNative {
			return SemanticRuntime{
				NativeBin:         nativeBin,
				ModelsDir:         modelsDir,
				NativeAccelerator: nativeCaps.Accelerator,
				Native2DEP:        nativeCaps.Preferred2DEP,
			}, errors.New("已就绪 C++20 原生三维语义核心，但尚未导出静态 2D 模型（运行 tools/semantic_model_export/export_models.py）")
		}
		return SemanticRuntime{}, errors.New("未找到 semantic 语义分割原生引擎或模块目录")
	}
	py := ResolveSemanticPython(binDir, dataDir, cfg)
	if py == "" {
		return SemanticRuntime{
			NativeBin:         nativeBin,
			ModelsDir:         modelsDir,
			NativeAccelerator: nativeCaps.Accelerator,
			PackageDir:        pkgDir,
		}, errors.New("未配置语义分割静态模型或 Python 环境（推荐导出原生静态模型，或指定 .agent/venv-semantic）")
	}
	probe, err := probeSemanticPython(ctx, py)
	if err != nil {
		return SemanticRuntime{NativeBin: nativeBin, Python: py, PackageDir: pkgDir}, fmt.Errorf("探测语义 Python 环境失败：%w", err)
	}
	if probe.Torch == "" || probe.Transformers == "" || !probe.CV2 || !probe.Scipy || !probe.Plyfile || !probe.PIL {
		var missing []string
		if probe.Torch == "" {
			missing = append(missing, "torch")
		}
		if probe.Transformers == "" {
			missing = append(missing, "transformers")
		}
		if !probe.CV2 {
			missing = append(missing, "opencv")
		}
		if !probe.Scipy {
			missing = append(missing, "scipy")
		}
		if !probe.Plyfile {
			missing = append(missing, "plyfile")
		}
		if !probe.PIL {
			missing = append(missing, "Pillow")
		}
		return SemanticRuntime{NativeBin: nativeBin, Python: py, PackageDir: pkgDir}, fmt.Errorf("语义环境缺少依赖：%s", strings.Join(missing, ", "))
	}
	device := cfg.SemanticDevice
	if device == "" || device == "auto" {
		switch {
		case probe.MPS:
			device = "mps"
		case probe.CUDA:
			device = "cuda"
		default:
			device = "cpu"
		}
	}
	detail := fmt.Sprintf("Python %s · PyTorch %s (%s) · 模型缓存 %d/3",
		probe.Python, probe.Torch, strings.ToUpper(device), len(probe.CachedModels))
	if hasNative {
		detail = fmt.Sprintf("C++20 3D/导出核心 (%s) + %s", nativeCaps.Accelerator, detail)
	}
	return SemanticRuntime{
		NativeBin:         nativeBin,
		ModelsDir:         modelsDir,
		NativeAccelerator: nativeCaps.Accelerator,
		Native2DEP:        nativeCaps.Preferred2DEP,
		Python:            py,
		PackageDir:        pkgDir,
		Device:            device,
		Models:            probe.CachedModels,
		Detail:            detail,
	}, nil
}

func semanticNativeCommand(ctx context.Context, nativeBin string, args ...string) *exec.Cmd {
	return process.CommandContext(ctx, nativeBin, args...)
}

func semanticCommand(ctx context.Context, pyExe, pkgDir string, args ...string) *exec.Cmd {
	fullArgs := append([]string{"-B", "-X", "utf8", "-u", "-m", "semantic.cli"}, args...)
	cmd := process.CommandContext(ctx, pyExe, fullArgs...)
	pkgParent := filepath.Dir(pkgDir)
	env := make([]string, 0, len(os.Environ())+2)
	existingPP := ""
	for _, entry := range os.Environ() {
		if k, v, ok := strings.Cut(entry, "="); ok && strings.EqualFold(k, "PYTHONPATH") {
			existingPP = v
			continue
		}
		env = append(env, entry)
	}
	pp := pkgParent
	if existingPP != "" {
		pp = pkgParent + string(os.PathListSeparator) + existingPP
	}
	env = append(env, "PYTHONPATH="+pp)
	cmd.Env = env
	return cmd
}

func firstExistingFile(paths ...string) string {
	for _, p := range paths {
		if p == "" {
			continue
		}
		if info, err := os.Stat(p); err == nil && info.Mode().IsRegular() {
			return p
		}
	}
	return ""
}

func hasColmapSparse(dir string) bool {
	if dir == "" {
		return false
	}
	sparseDir := filepath.Join(dir, "dataset", "sparse")
	imagesDir := filepath.Join(dir, "dataset", "images")
	sInfo, err1 := os.Stat(sparseDir)
	iInfo, err2 := os.Stat(imagesDir)
	return err1 == nil && sInfo.IsDir() && err2 == nil && iInfo.IsDir()
}

// RunSemanticForWorkDir executes semantic segmentation (and optional export) for a reconstruction workspace.
func (r Runtime) RunSemanticForWorkDir(ctx context.Context, spec jobs.Spec, workDir, outDir string, sink jobs.Sink) error {
	semRT, err := DiscoverSemantic(ctx, r.BinDir, r.DataDir, nil)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}

	sink.Progress(jobs.Progress{Stage: "semantic_2d", Source: jobs.Gaussian})
	sink.Log("info", fmt.Sprintf("开始三维语义分割（%s）", semRT.Detail))

	effectiveWorkDir := workDir
	if !hasColmapSparse(effectiveWorkDir) {
		sfmCache := filepath.Join(outDir, "_sfm_cache")
		if hasColmapSparse(sfmCache) {
			effectiveWorkDir = sfmCache
			sink.Log("info", "复用已有空三缓存进行增量语义分析")
		} else if info, statErr := os.Stat(spec.Input); statErr == nil && info.IsDir() {
			py := r.python
			if py == "" {
				py = semRT.Python
			}
			if err := os.MkdirAll(sfmCache, 0o755); err != nil {
				return err
			}
			preparePath := filepath.Join(sfmCache, "prepare.py")
			if err := os.WriteFile(preparePath, []byte(prepareScript), 0o600); err != nil {
				return err
			}
			sink.Progress(jobs.Progress{Stage: "prepare", Source: jobs.Gaussian})
			sink.Log("info", "历史任务未保留空三目录，增量恢复相机位姿与去畸变视图…")
			prepCmd := process.CommandContext(ctx, py, "-B", "-X", "utf8", "-u", preparePath,
				spec.Input, sfmCache, "2048", "8192", "--patch-match")
			if err := run(ctx, prepCmd, func(line string) {
				if line != "" {
					sink.Log("info", line)
				}
			}); err != nil {
				return fmt.Errorf("增量恢复相机位姿失败：%w", err)
			}
			effectiveWorkDir = sfmCache
		} else {
			return errors.New("未找到空三目录 (dataset/sparse) 且原始照片目录不可用，无法执行语义回投")
		}
	}

	pointsPath := firstExistingFile(
		filepath.Join(workDir, "output", "pcd", "cloud_merged.pcd"),
		filepath.Join(workDir, "pcd", "cloud_merged.pcd"),
		filepath.Join(workDir, "mvs", "scene_dense.ply"),
		filepath.Join(workDir, "output", "model.ply"),
		filepath.Join(workDir, "model.ply"),
	)
	gsPly := firstExistingFile(
		filepath.Join(workDir, "output", "model.ply"),
		filepath.Join(workDir, "model.ply"),
	)
	meshPath := firstExistingFile(
		filepath.Join(workDir, "mvs", "textured", "model.obj"),
		filepath.Join(workDir, "mvs", "scene_mesh.ply"),
	)
	tilesetJSON := firstExistingFile(
		filepath.Join(workDir, "output", "3dtiles", "tileset.json"),
		filepath.Join(workDir, "3dtiles", "tileset.json"),
	)

	backend := strings.ToLower(strings.TrimSpace(spec.SemanticBackend))
	keyframeRatio := ""
	switch backend {
	case "quick":
		keyframeRatio = "0.25"
	case "balanced":
		keyframeRatio = "0.40"
	}
	if backend == "" {
		if semRT.IsNative {
			backend = "native_aerial"
		} else {
			backend = "hybrid"
		}
	}
	args := []string{
		"--work-dir", effectiveWorkDir,
		"--out-dir", outDir,
	}
	if semRT.IsNative {
		args = append(args, "--backend", "native_aerial")
		if keyframeRatio != "" {
			args = append(args, "--keyframe-ratio", keyframeRatio)
		}
		if semRT.ModelsDir != "" {
			args = append(args, "--models-dir", semRT.ModelsDir)
		}
	} else {
		pyBackend := backend
		if pyBackend == "balanced" || pyBackend == "detailed" || pyBackend == "quick" || pyBackend == "native_aerial" {
			pyBackend = "hybrid"
		}
		args = append(args, "--backend", pyBackend)
	}
	if semRT.Device != "" {
		args = append(args, "--device", semRT.Device)
	}
	if pointsPath != "" {
		args = append(args, "--points", pointsPath)
	}
	if gsPly != "" {
		args = append(args, "--gs-ply", gsPly)
	}
	if meshPath != "" {
		args = append(args, "--mesh", meshPath)
	}
	if tilesetJSON != "" {
		args = append(args, "--tileset-json", tilesetJSON)
	}
	if spec.SemanticExport {
		args = append(args, "--export")
	}

	var cmd *exec.Cmd
	if semRT.IsNative {
		cmd = semanticNativeCommand(ctx, semRT.NativeBin, args...)
		cfg, _ := LoadRuntimeSettings(r.DataDir)
		if env := semanticNativeEnv(r.BinDir, r.DataDir, semRT.ModelsDir, cfg); len(env) > 0 {
			cmd.Env = env
		}
	} else {
		cmd = semanticCommand(ctx, semRT.Python, semRT.PackageDir, args...)
	}
	var tail []string
	var lastJSON string
	if err := run(ctx, cmd, func(line string) {
		tail = append(tail[max(0, len(tail)-19):], line)
		if strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
			lastJSON = line
		}
		switch {
		case strings.Contains(line, "2D") || strings.Contains(line, "cache_2d"):
			sink.Progress(jobs.Progress{Stage: "semantic_2d", Source: jobs.Gaussian})
		case strings.Contains(line, "3D") || strings.Contains(line, "backproject"):
			sink.Progress(jobs.Progress{Stage: "semantic_3d", Source: jobs.Gaussian})
		case strings.Contains(line, "instance"):
			sink.Progress(jobs.Progress{Stage: "semantic_instances", Source: jobs.Gaussian})
		case strings.Contains(line, "export"):
			sink.Progress(jobs.Progress{Stage: "semantic_export", Source: jobs.Gaussian})
		}
		sink.Log("info", line)
	}); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("三维语义分割失败：%w\n%s", err, strings.Join(tail, "\n"))
	}

	manifestPath := filepath.Join(outDir, "semantic_manifest.json")
	if _, err := os.Stat(manifestPath); err != nil {
		return fmt.Errorf("语义分析未产出 semantic_manifest.json（%s）", lastJSON)
	}
	if spec.SemanticExport {
		if _, sErr := ExportSemanticSurvey(outDir); sErr != nil {
			sink.Log("warn", "生成勘测台账与矢量轮廓失败："+sErr.Error())
		}
	}
	sink.Progress(jobs.Progress{Stage: "semantic_done", Done: 1, Total: 1, Unit: "scenes", Source: jobs.Gaussian})
	sink.Log("info", "三维语义分割与资产清单生成完成")
	return nil
}

// RunSemanticJob executes an incremental semantic analysis job appended to a historical job.
func (r Runtime) RunSemanticJob(ctx context.Context, spec jobs.Spec, sink jobs.Sink) (jobs.Result, error) {
	failed := jobs.Result{ExitCode: 1}
	outDir := spec.Output
	origOutput := filepath.Dir(outDir)
	if err := r.RunSemanticForWorkDir(ctx, spec, origOutput, outDir, sink); err != nil {
		return failed, err
	}
	manifestBytes, err := os.ReadFile(filepath.Join(outDir, "semantic_manifest.json"))
	if err != nil {
		return failed, err
	}
	var manifest map[string]any
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		return failed, err
	}
	summary := map[string]any{
		"engine":          jobs.GaussianSemantic,
		"sourceJobId":     spec.SourceJobID,
		"semanticDir":     outDir,
		"manifestPath":    filepath.Join(outDir, "semantic_manifest.json"),
		"sceneId":         manifest["scene_id"],
		"coverageSummary": manifest["coverage_summary"],
		"instancesTotal":  len(asSlice(manifest["instances"])),
		"exportSummary":   manifest["export_summary"],
	}
	report, _ := json.MarshalIndent(summary, "", "  ")
	return jobs.Result{Report: report}, nil
}

func asSlice(v any) []any {
	s, _ := v.([]any)
	return s
}

// ResolveJobSemanticDir locates the directory containing semantic_manifest.json for a job.
func ResolveJobSemanticDir(job jobs.Job) (string, error) {
	candidates := []string{
		filepath.Join(job.Spec.Output, "semantic"),
		job.Spec.Output,
	}
	if job.Spec.GaussianEngine == jobs.GaussianSemantic {
		candidates = []string{
			job.Spec.Output,
			filepath.Join(job.Spec.Output, "semantic"),
		}
	}
	for _, dir := range candidates {
		manifest := filepath.Join(dir, "semantic_manifest.json")
		if info, err := os.Stat(manifest); err == nil && info.Mode().IsRegular() {
			return dir, nil
		}
	}
	return "", os.ErrNotExist
}

// SemanticPointsMeta describes the Float32 stride-6 point stream metadata.
type SemanticPointsMeta struct {
	Path       string `json:"path"`
	Target     string `json:"target"`
	TotalCount int    `json:"total_count"`
	Count      int    `json:"count"`
	Stride     int    `json:"stride"`
}

// BuildSemanticPointsStream builds or returns the cached Float32 stride-6 binary stream file.
// Always prefers the zero-Python C++20 native binary when available.
func BuildSemanticPointsStream(ctx context.Context, binDir, dataDir, semanticDir, target string, maxPoints int) (SemanticPointsMeta, error) {
	if target == "" {
		target = "auto"
	}
	if maxPoints <= 0 {
		maxPoints = 400000
	}
	args := []string{
		"--out-dir", semanticDir,
		"--points-stream",
		"--stream-target", target,
		"--max-stream-points", strconv.Itoa(maxPoints),
	}
	var cmd *exec.Cmd
	if cfg, err := LoadRuntimeSettings(dataDir); err == nil {
		if nativeBin := ResolveSemanticNativeBin(binDir, dataDir, cfg); nativeBin != "" {
			cmd = semanticNativeCommand(ctx, nativeBin, args...)
		}
	}
	if cmd == nil {
		semRT, err := DiscoverSemantic(ctx, binDir, dataDir, nil)
		if err != nil {
			return SemanticPointsMeta{}, err
		}
		if semRT.NativeBin != "" {
			cmd = semanticNativeCommand(ctx, semRT.NativeBin, args...)
		} else {
			cmd = semanticCommand(ctx, semRT.Python, semRT.PackageDir, args...)
		}
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		return SemanticPointsMeta{}, fmt.Errorf("生成语义点流失败：%w %s", err, strings.TrimSpace(string(out)))
	}
	var meta SemanticPointsMeta
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(lines) == 0 || json.Unmarshal([]byte(lines[len(lines)-1]), &meta) != nil || meta.Path == "" {
		return SemanticPointsMeta{}, fmt.Errorf("解析语义点流输出失败：%s", strings.TrimSpace(string(out)))
	}
	return meta, nil
}

// ApplySemanticOverride applies a reclassify/merge/split operation to semanticDir.
// Always prefers the zero-Python C++20 native binary when available.
func ApplySemanticOverride(ctx context.Context, binDir, dataDir, semanticDir string, opJSON []byte) ([]byte, error) {
	tmp, err := os.CreateTemp(semanticDir, ".override-req-*.json")
	if err != nil {
		return nil, err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if _, err := tmp.Write(opJSON); err != nil {
		tmp.Close()
		return nil, err
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}
	args := []string{
		"--out-dir", semanticDir,
		"--override-file", tmpPath,
	}
	var cmd *exec.Cmd
	if cfg, err := LoadRuntimeSettings(dataDir); err == nil {
		if nativeBin := ResolveSemanticNativeBin(binDir, dataDir, cfg); nativeBin != "" {
			cmd = semanticNativeCommand(ctx, nativeBin, args...)
		}
	}
	if cmd == nil {
		semRT, err := DiscoverSemantic(ctx, binDir, dataDir, nil)
		if err != nil {
			return nil, err
		}
		if semRT.NativeBin != "" {
			cmd = semanticNativeCommand(ctx, semRT.NativeBin, args...)
		} else {
			cmd = semanticCommand(ctx, semRT.Python, semRT.PackageDir, args...)
		}
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("应用语义修订失败：%w %s", err, strings.TrimSpace(string(out)))
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	last := lines[len(lines)-1]
	if !json.Valid([]byte(last)) {
		return nil, fmt.Errorf("语义修订输出无效：%s", strings.TrimSpace(string(out)))
	}
	return []byte(last), nil
}

// ExportSemanticRequest configures non-destructive asset export.
type ExportSemanticRequest struct {
	Classes        []string `json:"classes,omitempty"`
	Instances      []string `json:"instances,omitempty"`
	FullCloud      bool     `json:"fullCloud,omitempty"`
	CleanScene     bool     `json:"cleanScene,omitempty"`
	ExcludeClasses []string `json:"excludeClasses,omitempty"`
	Survey         bool     `json:"survey,omitempty"`
	Tiles3D        *bool    `json:"tiles3d,omitempty"`
}

// ExportSemanticAssets invokes the native C++20 exporter (or legacy exporter.py fallback) on semantic_manifest.json.
func ExportSemanticAssets(ctx context.Context, binDir, dataDir, jobOutputDir, semanticDir string, req ExportSemanticRequest) ([]byte, error) {
	args := []string{"--out-dir", semanticDir, "--export-only"}
	hasManifestGS, hasManifestMesh := false, false
	if rawMan, err := os.ReadFile(filepath.Join(semanticDir, "semantic_manifest.json")); err == nil {
		var m struct {
			Bindings struct {
				Gaussian struct {
					SourcePath string `json:"source_path"`
				} `json:"gaussian"`
				Mesh struct {
					SourcePath string `json:"source_path"`
				} `json:"mesh"`
			} `json:"bindings"`
		}
		if json.Unmarshal(rawMan, &m) == nil {
			if firstExistingFile(m.Bindings.Gaussian.SourcePath) != "" {
				hasManifestGS = true
			}
			if firstExistingFile(m.Bindings.Mesh.SourcePath) != "" {
				hasManifestMesh = true
			}
		}
	}
	if jobOutputDir != "" {
		if !hasManifestMesh {
			if meshPath := firstExistingFile(
				filepath.Join(jobOutputDir, "mvs", "textured", "model.obj"),
				filepath.Join(jobOutputDir, "mvs", "scene_mesh.ply"),
			); meshPath != "" {
				args = append(args, "--mesh", meshPath)
			}
		}
		if !hasManifestGS {
			if gsPly := firstExistingFile(filepath.Join(jobOutputDir, "model.ply")); gsPly != "" {
				args = append(args, "--gs-ply", gsPly)
			}
		}
	}
	if req.FullCloud {
		args = append(args, "--export-full-cloud")
	}
	if req.CleanScene {
		args = append(args, "--export-clean-scene")
		if len(req.ExcludeClasses) > 0 {
			args = append(args, "--exclude-classes")
			args = append(args, req.ExcludeClasses...)
		}
	}
	if req.Tiles3D != nil && !*req.Tiles3D {
		args = append(args, "--no-export-3dtiles")
	}
	if len(req.Classes) > 0 {
		args = append(args, "--export-classes")
		args = append(args, req.Classes...)
	} else if len(req.Instances) > 0 || req.CleanScene {
		// When exporting specific instances or clean scene only, avoid regenerating default classes unless requested.
		args = append(args, "--export-classes", "__none__")
	}
	if len(req.Instances) > 0 {
		args = append(args, "--export-instances")
		args = append(args, req.Instances...)
	} else if len(req.Classes) > 0 || req.CleanScene {
		// When exporting specific classes or clean scene only, skip default top instances unless requested.
		args = append(args, "--export-instances", "__none__")
	}
	var cmd *exec.Cmd
	if cfg, err := LoadRuntimeSettings(dataDir); err == nil {
		if nativeBin := ResolveSemanticNativeBin(binDir, dataDir, cfg); nativeBin != "" {
			cmd = semanticNativeCommand(ctx, nativeBin, args...)
		}
	}
	if cmd == nil {
		semRT, err := DiscoverSemantic(ctx, binDir, dataDir, nil)
		if err != nil {
			return nil, err
		}
		if semRT.NativeBin != "" {
			cmd = semanticNativeCommand(ctx, semRT.NativeBin, args...)
		} else {
			cmd = semanticCommand(ctx, semRT.Python, semRT.PackageDir, args...)
		}
	}
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("导出语义资产失败：%w %s", err, strings.TrimSpace(string(out)))
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	last := lines[len(lines)-1]
	if !json.Valid([]byte(last)) {
		return nil, fmt.Errorf("语义导出输出无效：%s", strings.TrimSpace(string(out)))
	}
	return []byte(last), nil
}

func (m *RuntimeManager) installSemantic(ctx context.Context, req InstallRequest) error {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0o700); err != nil {
		return err
	}
	pkgDir := ResolveSemanticPackageDir(m.binDir)
	reqFile := ""
	if pkgDir != "" {
		cand := filepath.Join(pkgDir, "requirements-semantic.txt")
		if info, err := os.Stat(cand); err == nil && info.Mode().IsRegular() {
			reqFile = cand
		}
	}
	pipIndex := req.PipIndexURL
	if pipIndex == "" {
		pipIndex = cfg.PipIndexURL
	}
	if pipIndex == "" {
		pipIndex = DefaultPipIndexURL
	}
	toolEnv := runtimeToolEnv(runtimeRoot)

	switch req.Mode {
	case "import-models-archive":
		if req.Path == "" {
			return errors.New("请选择三维智能解译静态模型压缩包（.zip / .tar.gz）")
		}
		info, err := os.Stat(req.Path)
		if err != nil || !info.Mode().IsRegular() {
			return errors.New("模型压缩包不存在：" + req.Path)
		}
		destDir := filepath.Join(runtimeRoot, "semantic_models")
		tmpDir := destDir + ".staging"
		_ = os.RemoveAll(tmpDir)
		if err := os.MkdirAll(tmpDir, 0o755); err != nil {
			return err
		}
		defer os.RemoveAll(tmpDir)
		m.setStage("extract", "正在解压静态航拍语义模型包…", 35)
		if err := extractArchive(ctx, req.Path, tmpDir); err != nil {
			return fmt.Errorf("解压语义模型包失败：%w", err)
		}
		foundDir := findSemanticModelsManifestDir(tmpDir)
		if foundDir == "" {
			return errors.New("压缩包内未找到 models_manifest.json，请确认是否为标准静态航拍模型包")
		}
		m.setStage("install", "正在部署静态航拍模型目录…", 75)
		_ = os.RemoveAll(destDir)
		if err := os.Rename(foundDir, destDir); err != nil {
			return fmt.Errorf("移动模型目录失败：%w", err)
		}
		cfg.SemanticModelsDir = destDir

	case "use-models-dir":
		if req.Path == "" {
			return errors.New("请选择包含 models_manifest.json 的静态模型目录")
		}
		cand := filepath.Clean(req.Path)
		if info, err := os.Stat(cand); err == nil && info.Mode().IsRegular() && filepath.Base(cand) == "models_manifest.json" {
			cand = filepath.Dir(cand)
		}
		foundDir := findSemanticModelsManifestDir(cand)
		if foundDir == "" {
			return errors.New("目录中未找到 models_manifest.json：" + cand)
		}
		cfg.SemanticModelsDir = foundDir

	case "use-existing":
		if req.Path == "" {
			return errors.New("请指定已有的语义 Python 解释器路径")
		}
		info, err := os.Stat(req.Path)
		if err != nil || !info.Mode().IsRegular() {
			return errors.New("指定的 Python 文件不存在：" + req.Path)
		}
		if req.InstallDeps {
			if reqFile == "" {
				return errors.New("未找到 requirements-semantic.txt")
			}
			m.setStage("pip", "正在安装三维语义分割依赖（PyTorch / transformers）…", 35)
			args := []string{"-m", "pip", "install", "--disable-pip-version-check", "-r", reqFile}
			if pipIndex != "" {
				args = append(args, "-i", pipIndex)
			}
			if err := m.runLoggedWithEnv(ctx, toolEnv, req.Path, args...); err != nil {
				return fmt.Errorf("安装语义依赖失败：%w", err)
			}
		}
		cfg.SemanticPython = req.Path

	case "system-python":
		if reqFile == "" {
			return errors.New("未找到 requirements-semantic.txt")
		}
		hostPy := req.SystemPython
		if hostPy == "" {
			found := detectSystemPythons(ctx)
			if len(found) == 0 {
				return errors.New("未检测到本机 Python，请改用「选择已有 Python」")
			}
			hostPy = found[0].Path
		}
		venvDir := filepath.Join(runtimeRoot, "venv-semantic")
		venvPy := managedSemanticPythonPathIn(runtimeRoot)
		m.setStage("venv", "正在创建独立的语义分割 Python 虚拟环境…", 15)
		if _, err := os.Stat(venvPy); err != nil {
			if err := m.runLoggedWithEnv(ctx, toolEnv, hostPy, "-m", "venv", venvDir); err != nil {
				return fmt.Errorf("创建语义虚拟环境失败：%w", err)
			}
		}
		m.setStage("pip", "正在安装三维语义分割依赖（PyTorch / transformers / OpenCV）…", 45)
		args := []string{"-m", "pip", "install", "--disable-pip-version-check", "-r", reqFile}
		if pipIndex != "" {
			args = append(args, "-i", pipIndex)
		}
		if err := m.runLoggedWithEnv(ctx, toolEnv, venvPy, args...); err != nil {
			return fmt.Errorf("安装语义依赖失败：%w", err)
		}
		cfg.SemanticPython = venvPy
		cfg.PipIndexURL = pipIndex

	default:
		return errors.New("不支持的语义环境安装方式：" + req.Mode)
	}

	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return err
	}
	m.setStage("verify", "正在校验三维语义分割运行环境…", 95)
	if st := m.inspectSemantic(ctx, cfg); !st.Ready {
		return errors.New("语义环境校验未通过：" + st.Detail)
	}
	m.setStage("done", "三维语义分割运行环境已就绪", 100)
	return nil
}

func findSemanticModelsManifestDir(root string) string {
	if root == "" {
		return ""
	}
	if info, err := os.Stat(filepath.Join(root, "models_manifest.json")); err == nil && info.Mode().IsRegular() {
		return filepath.Clean(root)
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		return ""
	}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		sub := filepath.Join(root, e.Name())
		if info, err := os.Stat(filepath.Join(sub, "models_manifest.json")); err == nil && info.Mode().IsRegular() {
			return filepath.Clean(sub)
		}
		subEntries, err := os.ReadDir(sub)
		if err != nil {
			continue
		}
		for _, se := range subEntries {
			if !se.IsDir() {
				continue
			}
			sub2 := filepath.Join(sub, se.Name())
			if info, err := os.Stat(filepath.Join(sub2, "models_manifest.json")); err == nil && info.Mode().IsRegular() {
				return filepath.Clean(sub2)
			}
		}
	}
	return ""
}
