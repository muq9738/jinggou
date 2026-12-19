// Package gaussian builds a self-contained Gaussian 3D Tiles model from photos.
package gaussian

import (
	"bufio"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/process"
)

//go:embed prepare.py
var prepareScript string

//go:embed export.py
var exportScript string

//go:embed detail.py
var detailScript string

//go:embed seed_prior.py
var seedPriorScript string

//go:embed stereo.py
var stereoScript string

//go:embed tex_enhance.py
var texEnhanceScript string

type Runtime struct {
	Converter             string
	AppVersion            string
	FFmpeg                string
	BinDir                string
	DataDir               string
	python, brush, colmap string
	mesh                  *meshRuntime
	meshError             string
	meshErrorKey          string
	meshErrorArgs         MsgArgs
	cudaError             string
	cudaErrorKey          string
	cudaErrorArgs         MsgArgs
	openMVS               *openMVSRuntime
	openMVSError          string
	openMVSErrorKey       string
	openMVSErrorArgs      MsgArgs
}

// Keep experimental targets, view replays and sampling overrides out of all
// production passes. Windows environment keys are case-insensitive.
func brushEnv(parent []string) []string {
	env := make([]string, 0, len(parent)+2)
	for _, entry := range parent {
		key, _, _ := strings.Cut(entry, "=")
		key = strings.ToUpper(key)
		if strings.HasPrefix(key, "BRUSH_PHOTO_") || strings.HasPrefix(key, "BRUSH_VIEW_") {
			continue
		}
		switch key {
		case "BRUSH_CUBE_SEED", "BRUSH_CUBE_STEP", "BRUSH_GROWTH_SEED", "BRUSH_SORT_PARENTS",
			"RUST_LOG", "RAYON_NUM_THREADS":
			continue
		}
		env = append(env, entry)
	}
	return append(env, "RUST_LOG=brush_cli=info,brush_dataset=warn", "RAYON_NUM_THREADS=2")
}

// Discover checks the optional runtime once, before accepting any GPU work.
func Discover(bin string) (Runtime, error) {
	return DiscoverWithOptions(bin, "", nil)
}

// DiscoverWithOptions probes external Gaussian runtimes using environment
// variables first, then saved settings under dataDir, then managed defaults.
func DiscoverWithOptions(bin, dataDir string, explicit *RuntimeSettings) (Runtime, error) {
	var cfg RuntimeSettings
	if explicit != nil {
		cfg = *explicit
		cfg.normalize()
	} else if dataDir != "" {
		if loaded, err := LoadRuntimeSettings(dataDir); err == nil {
			cfg = loaded
		}
	}
	r := Runtime{
		Converter: filepath.Join(bin, exeName("osgb-tiles")),
		BinDir:    bin,
		DataDir:   dataDir,
		python:    resolvePythonPath(bin, dataDir, cfg),
		brush:     resolveBrushPath(bin, dataDir, cfg),
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	check := "import numpy, plyfile, pyproj, scipy.spatial, PIL.Image, pycolmap; from pycolmap import FeatureExtractionOptions, UndistortCameraOptions"
	if err := process.CommandContext(ctx, r.python, "-I", "-c", check).Run(); err != nil {
		return Runtime{}, codedErr("be.discover.needPython", "请配置照片建模 Python 环境，可在下方使用本机 Python 安装依赖、下载便携版或导入离线包", nil, nil)
	}
	help, err := process.CommandContext(ctx, r.brush, "--help").Output()
	if err != nil || !strings.Contains(string(help), "--growth-stop-iter") {
		r.brush = ""
	} else {
		r.openMVS, r.openMVSError = discoverOpenMVS(ctx, bin, dataDir, cfg, r.python, string(help))
		if r.openMVSError != "" {
			r.openMVSErrorKey = "be.mvs.detail"
			r.openMVSErrorArgs = MsgArgs{"detail": r.openMVSError}
		}
	}
	r.mesh, r.meshError = discoverMesh(ctx, bin, dataDir, cfg)
	if r.meshError != "" {
		r.meshErrorKey, r.meshErrorArgs = meshErrorKeyFor(r.meshError)
	}
	r.colmap, r.cudaError = discoverCUDA(ctx, bin, dataDir, cfg, r.python)
	if r.cudaError != "" {
		r.cudaErrorKey, r.cudaErrorArgs = cudaErrorKeyFor(r.cudaError)
	}
	if r.mesh == nil && r.brush == "" && r.colmap == "" {
		return r, codedErr("be.discover.noEngine", "{detail}", MsgArgs{"detail": strings.TrimSpace(r.meshError + " " + r.cudaError)}, nil)
	}
	return r, nil
}

func (r Runtime) MeshErrorKey() string      { return r.meshErrorKey }
func (r Runtime) MeshErrorArgs() MsgArgs    { return r.meshErrorArgs }
func (r Runtime) CUDAErrorKey() string      { return r.cudaErrorKey }
func (r Runtime) CUDAErrorArgs() MsgArgs    { return r.cudaErrorArgs }
func (r Runtime) OpenMVSErrorKey() string   { return r.openMVSErrorKey }
func (r Runtime) OpenMVSErrorArgs() MsgArgs { return r.openMVSErrorArgs }

func (r Runtime) Engines() []string {
	var names []string
	if r.mesh != nil {
		names = append(names, jobs.GaussianMesh)
	}
	if r.openMVS != nil {
		names = append(names, jobs.GaussianOpenMVS)
	}
	if r.brush != "" {
		names = append(names, jobs.GaussianBrush)
	}
	if r.colmap != "" {
		names = append(names, jobs.GaussianCUDA)
	}
	return names
}

type preset struct {
	steps, resolution, maxSplats, degree, features, refineEvery, refineSteps int
}

var presets = map[string]preset{
	"quick":    {3000, 1280, 250000, 0, 4096, 50, 0},
	"balanced": {4200, 1600, 510000, 1, 7168, 75, 700},
	"standard": {10000, 1920, 1000000, 2, 8192, 100, 900},
	"high":     {20000, 2400, 2000000, 3, 16384, 100, 1200},
}

func (p preset) brushArgs(work string) []string {
	args := []string{
		filepath.Join(work, "dataset"),
		"--total-steps", strconv.Itoa(p.steps), "--max-resolution", strconv.Itoa(p.resolution),
		"--max-splats", strconv.Itoa(p.maxSplats), "--sh-degree", strconv.Itoa(p.degree),
		"--refine-every", strconv.Itoa(p.refineEvery), "--growth-stop-iter", strconv.Itoa(p.steps * 3 / 5),
		"--export-path", work, "--export-every", strconv.Itoa(p.steps), "--export-name", "model.ply",
	}
	if p == presets["balanced"] {
		return append(args, "--scale-loss-weight", "7e-7", "--opac-loss-weight", "1e-9",
			"--mean-noise-weight", "8", "--lr-scale", "0.006", "--lr-scale-end", "0.0018", "--aux-loss-time", "1.0")
	}
	return append(args, "--scale-loss-weight", "3e-8", "--opac-loss-weight", "2e-9")
}

// Keep the fused geometry stable. No densification, relocation, or noise
// during this pass. Brush loads dataset/init.ply instead of the SfM seed.
func (p preset) refineArgs(work string) []string {
	steps := strconv.Itoa(p.refineSteps)
	return []string{filepath.Join(work, "dataset"),
		"--total-steps", steps, "--max-resolution", strconv.Itoa(min(1600, p.resolution)),
		"--sh-degree", strconv.Itoa(p.degree), "--growth-stop-iter", "1",
		"--refine-every", strconv.Itoa(p.refineSteps + 1), "--mean-noise-weight", "0",
		"--lr-mean", "1e-6", "--lr-mean-end", "1e-7", "--lr-coeffs-dc", "0.005",
		"--lr-opac", "0.012", "--lr-scale", "0.003", "--lr-scale-end", "0.0003", "--lr-rotation", "0.0002",
		"--export-path", work, "--export-every", steps, "--export-name", "refined.ply",
	}
}

const appearanceSteps = 600

func (p preset) appearanceArgs(work string) []string {
	// Brush's exponential decay divides by the initial learning rate. Use
	// positive constants for those two schedules. The exporter transfers
	// only SH coefficients and keeps the exact original splat geometry.
	steps := strconv.Itoa(appearanceSteps)
	return []string{filepath.Join(work, "appearance"),
		"--total-steps", steps, "--max-resolution", "4000", "--sh-degree", strconv.Itoa(p.degree),
		"--growth-stop-iter", "1", "--refine-every", strconv.Itoa(appearanceSteps + 1),
		"--mean-noise-weight", "0", "--lr-mean", "1e-12", "--lr-mean-end", "1e-12",
		"--lr-scale", "1e-10", "--lr-scale-end", "1e-10", "--lr-rotation", "0",
		"--lr-coeffs-dc", "0.004", "--lr-opac", "0", "--scale-loss-weight", "0", "--opac-loss-weight", "0",
		"--export-path", work, "--export-every", steps, "--export-name", "radiance.ply",
	}
}

var refinement = regexp.MustCompile(`Refine iter ([0-9]+), ([0-9]+) splats`)
var stages = map[string]string{
	"extract": "从 MP4 视频抽取原始建模帧",
	"multiview": "OpenMVS 多视立体匹配", "structure": "优化实拍几何并分层导出建筑结构",
	"densify": "OpenMVS GPU 稠密点云重建", "reconstruct": "三维图割显式构网",
	"polish": "双边法向墙面平直滤波", "enhance": "贴图视图清晰度增强", "texture": "全分辨率原片多图集贴图",
	"gpu": "检查 NVIDIA 显卡与 gsplat 光栅化", "patchmatch": "CUDA 多视立体匹配",
	"fusion": "融合深度与法向", "surface": "复核独立视角并生成测量表面",
	"adjust":  "联合优化照片定位和相机位姿",
	"prepare": "读取照片和定位信息", "features": "提取特征", "matching": "匹配照片",
	"mapping": "解算相机位姿", "undistort": "从原图去畸变", "export": "打包 3D Tiles 产物",
	"stereo": "融合多视角深度并初始化高斯表面",
	"clean":  "检查多视角覆盖并清理高斯", "refine": "精修融合后的纹理和轮廓",
	"appearance": "固定几何并用高分辨率原片优化颜色",
}

// Run each executable directly so cancellation also reaps the active worker.
func run(ctx context.Context, cmd *exec.Cmd, onLine func(string)) error {
	return runWithStart(ctx, cmd, onLine, (*exec.Cmd).Start)
}

func runWithStart(ctx context.Context, cmd *exec.Cmd, onLine func(string), start func(*exec.Cmd) error) error {
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := start(cmd); err != nil {
		return err
	}
	var last string
	scanner := bufio.NewScanner(pipe)
	scanner.Buffer(nil, 1<<20)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line != "" {
			last = line
			onLine(line)
		}
	}
	if scanner.Err() != nil {
		_ = cmd.Cancel()
	}
	err = cmd.Wait()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if scanner.Err() != nil {
		return scanner.Err()
	}
	if err != nil {
		return fmt.Errorf("%w %s", err, last)
	}
	return nil
}

func (r Runtime) Reconstruct(ctx context.Context, spec jobs.Spec, sink jobs.Sink) (jobs.Result, error) {
	failed := jobs.Result{ExitCode: 1}
	if spec.GaussianEngine == jobs.GaussianSemantic {
		return r.RunSemanticJob(ctx, spec, sink)
	}
	p, ok := presets[spec.Quality]
	if !ok && spec.GaussianEngine != jobs.GaussianOpenMVS {
		return failed, errors.New("未知高斯质量档位")
	}
	parent := filepath.Dir(spec.Output)
	if err := os.MkdirAll(parent, 0755); err != nil {
		return failed, err
	}
	work, err := os.MkdirTemp(parent, ".gaussian-")
	if err != nil {
		return failed, err
	}
	defer os.RemoveAll(work)
	stage := func(line string) {
		name, count, _ := strings.Cut(line, " ")
		if message, ok := stages[name]; ok {
			if _, err := strconv.Atoi(count); err == nil {
				message += "（" + count + " 张）"
			}
			sink.Log("info", message)
			sink.Progress(jobs.Progress{Stage: name, Source: jobs.Gaussian})
		}
	}
	if spec.Input, err = flightPhotos(spec.Input, work, sink); err != nil {
		return failed, err
	}
	if spec.GaussianEngine == jobs.GaussianMesh {
		if r.mesh == nil || spec.DisableTerrain {
			return failed, errors.New("实景网格（Mesh 3D Tiles）运行环境不可用或参数不兼容")
		}
		if err := r.reconstructMesh(ctx, spec, sink, work, stage); err != nil {
			return failed, err
		}
		if spec.SemanticAnalysis {
			if err := r.RunSemanticForWorkDir(ctx, spec, work, filepath.Join(work, "output", "semantic"), sink); err != nil {
				return failed, err
			}
		}
		return publishMesh(ctx, spec, sink, work)
	}
	if spec.GaussianEngine == jobs.GaussianOpenMVS {
		if r.openMVS == nil || spec.DisableTerrain || spec.Quality != "full" {
			return failed, errors.New("OpenMVS 重建环境不可用或参数不兼容")
		}
		if err := r.reconstructOpenMVS(ctx, spec, sink, work, stage); err != nil {
			return failed, err
		}
		if spec.SemanticAnalysis {
			if err := r.RunSemanticForWorkDir(ctx, spec, work, filepath.Join(work, "output", "semantic"), sink); err != nil {
				return failed, err
			}
		}
		return publish(ctx, spec, sink, work)
	}
	if spec.GaussianEngine == jobs.GaussianCUDA {
		if r.colmap == "" || spec.DisableTerrain {
			return failed, errors.New("CUDA 重建环境不可用或参数不兼容")
		}
		if err := r.reconstructCUDA(ctx, spec, sink, work, p, stage); err != nil {
			return failed, err
		}
		if spec.SemanticAnalysis {
			if err := r.RunSemanticForWorkDir(ctx, spec, work, filepath.Join(work, "output", "semantic"), sink); err != nil {
				return failed, err
			}
		}
		return publish(ctx, spec, sink, work)
	}
	if r.brush == "" || (spec.GaussianEngine != "" && spec.GaussianEngine != jobs.GaussianBrush) {
		return failed, errors.New("任务指定的高斯重建引擎不可用")
	}
	stage("prepare")
	if err := os.WriteFile(filepath.Join(work, "stereo.py"), []byte(stereoScript), 0600); err != nil {
		return failed, err
	}
	preparePath := filepath.Join(work, "prepare.py")
	if err := os.WriteFile(preparePath, []byte(prepareScript), 0600); err != nil {
		return failed, err
	}
	prepare := process.CommandContext(ctx, r.python, "-I", "-X", "utf8", "-u", preparePath,
		spec.Input, work, strconv.Itoa(p.resolution), strconv.Itoa(p.features))
	if spec.Quality == "balanced" && !spec.DisableTerrain {
		if err := os.WriteFile(filepath.Join(work, "seed_prior.py"), []byte(seedPriorScript), 0600); err != nil {
			return failed, err
		}
		prepare.Args = append(prepare.Args, "--surface-prior")
	}
	if err := run(ctx, prepare, stage); err != nil {
		return failed, fmt.Errorf("照片空三失败：%w", err)
	}
	sink.Log("info", fmt.Sprintf("Brush 训练 %d 步，第 %d 步停止增密，最多 %d 个高斯", p.steps, p.steps*3/5, p.maxSplats))
	progress := jobs.Progress{Stage: "train", Total: p.steps, Unit: "steps", Source: "brush"}
	sink.Progress(progress)
	train := process.CommandContext(ctx, r.brush, p.brushArgs(work)...)
	train.Env = brushEnv(os.Environ())
	err = run(ctx, train, func(line string) {
		if fields := refinement.FindStringSubmatch(line); fields != nil {
			progress.Done, _ = strconv.Atoi(fields[1])
			sink.Progress(progress)
			sink.Log("info", fmt.Sprintf("训练 %d / %d 步，当前 %s 个高斯", progress.Done, p.steps, fields[2]))
		}
	})
	if err != nil {
		return failed, fmt.Errorf("Brush 训练失败：%w", err)
	}
	progress.Done = progress.Total
	sink.Progress(progress)
	stage("clean")
	// Keep the Windows command line independent of the growing Python source.
	exportPath := filepath.Join(work, "export.py")
	if err := os.WriteFile(exportPath, []byte(exportScript), 0600); err != nil {
		return failed, err
	}
	export := process.CommandContext(ctx, r.python, "-I", "-u", exportPath,
		work, spec.Quality, strconv.Itoa(p.steps), strconv.Itoa(p.degree), strconv.Itoa(p.refineSteps))
	if spec.DisableTerrain {
		export.Args = append(export.Args, "--no-terrain")
	} else if spec.Quality == "balanced" {
		export.Args = append(export.Args, "--source", spec.Input)
	}
	if err := run(ctx, export, stage); err != nil {
		return failed, fmt.Errorf("高斯导出失败：%w", err)
	}
	if _, err := os.Stat(filepath.Join(work, "fusion.json")); err == nil {
		stage("refine")
		sink.Log("info", fmt.Sprintf("地表已融合，保持高斯数量精修 %d 步", p.refineSteps))
		refine := process.CommandContext(ctx, r.brush, p.refineArgs(work)...)
		refine.Env = train.Env
		if err := run(ctx, refine, stage); err != nil {
			return failed, fmt.Errorf("地表精修失败：%w", err)
		}
		stage("export")
		if err := os.WriteFile(filepath.Join(work, "detail.py"), []byte(detailScript), 0600); err != nil {
			return failed, err
		}
		finish := process.CommandContext(ctx, r.python, "-I", "-u", exportPath, work, "--finish", spec.Input)
		if err := run(ctx, finish, stage); err != nil {
			return failed, fmt.Errorf("精修模型导出失败：%w", err)
		}
	} else if !os.IsNotExist(err) {
		return failed, err
	}
	if _, err := os.Stat(filepath.Join(work, "appearance.json")); err == nil {
		stage("appearance")
		fit := process.CommandContext(ctx, r.brush, p.appearanceArgs(work)...)
		fit.Env = train.Env
		if err := run(ctx, fit, stage); err != nil {
			return failed, fmt.Errorf("固定几何原片色彩精修失败：%w", err)
		}
		stage("export")
		pack := process.CommandContext(ctx, r.python, "-I", "-u", exportPath, work, "--radiance", strconv.Itoa(appearanceSteps))
		if err := run(ctx, pack, stage); err != nil {
			return failed, fmt.Errorf("原片色彩模型导出失败：%w", err)
		}
	} else if !os.IsNotExist(err) {
		return failed, err
	}
	if spec.SemanticAnalysis {
		if err := r.RunSemanticForWorkDir(ctx, spec, work, filepath.Join(work, "output", "semantic"), sink); err != nil {
			return failed, err
		}
	}
	return publish(ctx, spec, sink, work)
}

func publish(ctx context.Context, spec jobs.Spec, sink jobs.Sink, work string) (jobs.Result, error) {
	failed := jobs.Result{ExitCode: 1}
	output := filepath.Join(work, "output")
	report, err := os.ReadFile(filepath.Join(output, "conversion-report.json"))
	if err != nil || !json.Valid(report) {
		return failed, errors.New("高斯导出报告缺失或无效")
	}
	for _, name := range []string{"model.ply", "model.spz", "model.glb", "tileset.json"} {
		info, err := os.Stat(filepath.Join(output, name))
		if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			return failed, fmt.Errorf("高斯产物缺失或为空：%s", name)
		}
	}
	if ctx.Err() != nil {
		return failed, ctx.Err()
	}
	if err := jobs.PublishDirectory(output, spec.Output); err != nil {
		return failed, err
	}
	sink.Log("info", "已导出高斯模型和转换报告")
	return jobs.Result{Report: report}, nil
}
