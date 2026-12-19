package gaussian

import (
	"context"
	_ "embed"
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

//go:embed mvs_geometry.py
var geometryScript string

//go:embed cuda_train.py
var cudaTrainScript string

//go:embed mvs_pipeline.py
var mvsPipelineScript string

//go:embed cuda_pipeline.py
var cudaPipelineScript string

func (r Runtime) CUDAError() string { return r.cudaError }

// Mirror the Windows archive's COLMAP launcher for this process alone.
// Do not load COLMAP's bundled DLLs into PyTorch or pycolmap.
func colmapCommand(ctx context.Context, exe string, args ...string) *exec.Cmd {
	cmd := process.CommandContext(ctx, exe, args...)
	if runtime.GOOS == "windows" {
		bin := filepath.Dir(exe)
		plugins := filepath.Join(filepath.Dir(bin), "plugins")
		cmd.Env = append(os.Environ(), "PATH="+bin+";"+os.Getenv("PATH"),
			"QT_PLUGIN_PATH="+plugins)
	}
	return cmd
}

// colmapHasCUDA reports whether the COLMAP executable supports CUDA PatchMatch stereo.
func colmapHasCUDA(ctx context.Context, exe string) bool {
	if exe == "" {
		return false
	}
	help, err := colmapCommand(ctx, exe, "patch_match_stereo", "-h").CombinedOutput()
	if err != nil {
		return false
	}
	out := string(help)
	lower := strings.ToLower(out)
	return strings.Contains(out, "PatchMatchStereo.geom_consistency") &&
		!strings.Contains(lower, "without cuda") &&
		!strings.Contains(lower, "without gpu")
}

// Probe the runtime without compiling kernels or allocating GPU memory during
// application startup. The job itself runs a real forward/backward test.
func discoverCUDA(ctx context.Context, bin, dataDir string, cfg RuntimeSettings, python string) (string, string) {
	exe := resolveColmapPath(bin, dataDir, cfg)
	if exe == "" {
		if runtime.GOOS != "windows" {
			return "", ""
		}
		exe = filepath.Join(bin, "gaussian", "colmap", "bin", "colmap.exe")
	}
	if runtime.GOOS == "windows" && !strings.EqualFold(filepath.Ext(exe), ".exe") {
		return "", "JINGGOU_COLMAP 应指向带 CUDA 的 colmap.exe。"
	}
	exe, err := filepath.Abs(exe)
	if err != nil {
		return "", "COLMAP 路径无效。"
	}
	if !colmapHasCUDA(ctx, exe) {
		return "", "请通过 JINGGOU_COLMAP 指定支持 CUDA PatchMatch 的 COLMAP 可执行文件。"
	}
	check := "from importlib.util import find_spec; from pycolmap import stereo_fusion, StereoFusionOptions, create_pose_prior_bundle_adjuster; import sys; sys.exit(0 if all(find_spec(n) for n in ['torch','gsplat']) else 1)"
	if process.CommandContext(ctx, python, "-I", "-c", check).Run() != nil {
		return "", "请在照片建模的 Python 环境中安装 PyTorch、gsplat 和支持立体融合的 pycolmap。"
	}
	return exe, ""
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func cudaPlan(quality string, p preset, photos int) (steps, maxSplats, mvsRes int) {
	switch quality {
	case "quick":
		mvsRes = min(p.resolution, 1024)
	case "balanced":
		mvsRes = min(p.resolution, 1280)
	case "high":
		mvsRes = min(p.resolution, 1600)
	default:
		mvsRes = min(p.resolution, 1440)
	}
	if photos <= 0 {
		return p.steps, p.maxSplats, mvsRes
	}
	switch quality {
	case "quick":
		return clampInt(photos*60, 2500, p.steps), p.maxSplats, mvsRes
	case "balanced":
		return clampInt(photos*90, 4200, p.steps), clampInt(photos*12000, 400000, p.maxSplats), mvsRes
	case "standard":
		return clampInt(photos*120, 6000, p.steps), clampInt(photos*20000, 800000, p.maxSplats), mvsRes
	case "high":
		return clampInt(photos*160, 8000, p.steps), clampInt(photos*30000, 1200000, p.maxSplats), mvsRes
	default:
		return p.steps, p.maxSplats, mvsRes
	}
}

func readScenePhotoCount(work string) int {
	data, err := os.ReadFile(filepath.Join(work, "scene.json"))
	if err != nil {
		return 0
	}
	var scene struct {
		Photos     int `json:"photos"`
		Registered int `json:"registered"`
	}
	if json.Unmarshal(data, &scene) != nil {
		return 0
	}
	if scene.Registered > 0 {
		return scene.Registered
	}
	return scene.Photos
}

func (r Runtime) reconstructCUDA(ctx context.Context, spec jobs.Spec, sink jobs.Sink, work string, p preset, stage func(string)) error {
	for file, script := range map[string]string{
		"mvs_pipeline.py": mvsPipelineScript, "prepare.py": prepareScript, "cuda_pipeline.py": cudaPipelineScript,
		"mvs_geometry.py": geometryScript, "cuda_train.py": cudaTrainScript, "export.py": exportScript,
	} {
		if err := os.WriteFile(filepath.Join(work, file), []byte(script), 0600); err != nil {
			return err
		}
	}
	// Execute native programs directly. Keep temporary paths relative to the
	// working directory so that Windows does not need to quote a shell script.
	python := func(script string, consume func(string), args ...string) error {
		cmd := process.CommandContext(ctx, r.python, append([]string{"-I", "-B", "-X", "utf8", "-u", script}, args...)...)
		cmd.Dir = work
		return run(ctx, cmd, consume)
	}
	stage("gpu")
	if err := python("cuda_train.py", stage, "--check"); err != nil {
		return fmt.Errorf("CUDA 训练自检失败：%w", err)
	}
	stage("prepare")
	res, degree := strconv.Itoa(p.resolution), strconv.Itoa(p.degree)
	if err := python("prepare.py", stage, spec.Input, ".", res, strconv.Itoa(p.features), "--patch-match", "--colmap", r.colmap); err != nil {
		return fmt.Errorf("照片空三失败：%w", err)
	}
	actualSteps, actualMaxSplats, mvsRes := cudaPlan(spec.Quality, p, readScenePhotoCount(work))
	steps := strconv.Itoa(actualSteps)
	stage("patchmatch")
	cmd := colmapCommand(ctx, r.colmap, "patch_match_stereo",
		"--workspace_path", "dataset", "--workspace_format", "COLMAP",
		"--PatchMatchStereo.max_image_size", strconv.Itoa(mvsRes),
		"--PatchMatchStereo.geom_consistency", "1",
		"--PatchMatchStereo.filter", "1",
		"--PatchMatchStereo.window_radius", "7",
		"--PatchMatchStereo.window_step", "2",
		"--PatchMatchStereo.num_iterations", "4",
		"--PatchMatchStereo.num_samples", "11",
		"--PatchMatchStereo.filter_min_ncc", "0.12",
		"--PatchMatchStereo.filter_min_triangulation_angle", "3.0",
		"--PatchMatchStereo.filter_min_num_consistent", "3",
		"--PatchMatchStereo.filter_geom_consistency_max_cost", "1.0",
		"--PatchMatchStereo.gpu_index", "0")
	cmd.Dir = work
	if err := run(ctx, cmd, func(string) {}); err != nil {
		return fmt.Errorf("COLMAP CUDA 立体匹配失败：%w", err)
	}
	if err := python("cuda_pipeline.py", stage, "fuse", strconv.Itoa(actualMaxSplats)); err != nil {
		return fmt.Errorf("多视测量表面生成失败：%w", err)
	}
	sink.Log("info", fmt.Sprintf("gsplat 训练 %d 步（上限 %d 万高斯，MVS %d px / RGB %d px），使用照片颜色、多视深度和法向约束", actualSteps, actualMaxSplats/10000, mvsRes, p.resolution))
	progress := jobs.Progress{Stage: "train", Total: actualSteps, Unit: "steps", Source: "gsplat"}
	sink.Progress(progress)
	if err := python("cuda_train.py", func(line string) {
		if !strings.HasPrefix(line, "train ") {
			return
		}
		done, err := strconv.Atoi(strings.TrimPrefix(line, "train "))
		if err == nil && done > progress.Done && done <= actualSteps {
			progress.Done = done
			sink.Progress(progress)
		}
	}, ".", steps, res, degree, "--max-splats", strconv.Itoa(actualMaxSplats)); err != nil {
		return fmt.Errorf("CUDA 几何监督训练失败：%w", err)
	}
	stage("export")
	if err := python("cuda_pipeline.py", stage, "export", spec.Quality, steps, degree); err != nil {
		return fmt.Errorf("高斯与测量表面导出失败：%w", err)
	}
	return checkCUDAOutputWithBudget(filepath.Join(work, "output"), p, actualSteps, actualMaxSplats)
}

func checkCUDAOutput(output string, p preset) error {
	return checkCUDAOutputWithBudget(output, p, p.steps, p.maxSplats)
}

func checkCUDAOutputWithBudget(output string, p preset, expectedSteps, expectedMaxSplats int) error {
	read := func(name string, out any) error {
		data, err := os.ReadFile(filepath.Join(output, name))
		if err != nil {
			return err
		}
		return json.Unmarshal(data, out)
	}
	var report struct {
		Engine, Quality                        string
		Steps, SHDegree, Splats, MeasurePoints int
		Georeference                           *mvsReference
		MVS                                    struct{ Count, Seeds, InputPoints, FusionViews int }
		Training                               struct {
			Device                                                                string
			Steps, SHDegree, Splats, DepthUpdates, NormalUpdates, SupervisedViews int
		}
	}
	if err := read("conversion-report.json", &report); err != nil {
		return err
	}
	m, t := report.MVS, report.Training
	if report.Engine != jobs.GaussianCUDA || presets[report.Quality] != p ||
		report.Steps != expectedSteps || report.SHDegree != p.degree || report.Splats != t.Splats ||
		m.Count < 1 || m.Count > 1500000 || m.InputPoints < m.Count || m.Seeds < 1 || m.Seeds > expectedMaxSplats ||
		t.Device == "" || t.Device == "cpu" || t.Steps != expectedSteps || t.SHDegree != p.degree || t.Splats < 1 || t.Splats > expectedMaxSplats ||
		t.DepthUpdates < 1 || t.DepthUpdates > t.Steps || t.NormalUpdates < 1 || t.NormalUpdates > t.Steps ||
		t.SupervisedViews < 3 || t.SupervisedViews > m.FusionViews {
		return errors.New("CUDA 重建报告与多视几何或训练参数不符")
	}
	return checkMVSSurface(output, "tileset.json", report.Georeference, m.Count, report.MeasurePoints, nil)
}
