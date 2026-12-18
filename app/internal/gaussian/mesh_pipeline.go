package gaussian

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/process"
)

type meshPreset struct {
	sfm, features, level, resolution            int
	distance                                    string
	perPhoto, minFaces, maxFaces, texture, jpeg int
}

var meshPresets = map[string]meshPreset{
	"quick":    {1600, 6144, 1, 1600, "4.0", 8000, 350000, 900000, 2048, 88},
	"balanced": {2000, 8192, 0, 2048, "3.5", 13000, 650000, 1500000, 4096, 92},
	"standard": {4000, 8192, 0, 3200, "3.5", 13000, 650000, 2000000, 4096, 92},
	"high":     {4000, 12288, 0, 3200, "3.0", 20000, 1200000, 3000000, 4096, 94},
}

func (p meshPreset) budget(n int) (int, int) {
	return p.budgetFor(n, false)
}

func (p meshPreset) budgetFor(n int, video bool) (int, int) {
	res := p.resolution
	if video {
		// 16:9 video sequences routinely extract 150-350 frames; keep >=2560 px depth
		// resolution up to 399 frames so 4K oblique video is not prematurely capped
		// to 2048x1152 while sub-scene splitting keeps VRAM bounded.
		if n >= 400 {
			res = min(res, 2048)
		} else if n >= 250 {
			res = min(res, 2560)
		}
	} else if n >= 150 {
		res = min(res, 2560)
	}
	return res, min(p.maxFaces, max(p.minFaces, n*p.perPhoto))
}

func resolveTextureEnhanceMode(requested string, isVideo bool) string {
	switch strings.ToLower(strings.TrimSpace(requested)) {
	case jobs.TextureEnhanceOff:
		return jobs.TextureEnhanceOff
	case jobs.TextureEnhanceStandard:
		return jobs.TextureEnhanceStandard
	case jobs.TextureEnhanceUpscale:
		return jobs.TextureEnhanceUpscale
	default:
		if isVideo {
			// Video sequences default to standard screening + sharpness-gated
			// deblurring (no blind 2x upscale that bloats atlases and adds halos).
			return jobs.TextureEnhanceStandard
		}
		return jobs.TextureEnhanceOff
	}
}

// densifyViews selects OpenMVS PatchMatch neighborhood and fusion view counts.
// High-overlap video sequences (~95% frame overlap, 0.5s spacing) need a wider
// 12-view stereo baseline and 3-view fusion to suppress moving vehicles and
// grazing perimeter noise, while sparse photo surveys keep 8/2 to avoid holes.
func densifyViews(registered int, isVideo bool) (numberViews, fuseViews int) {
	if isVideo && registered >= 30 {
		return 12, 3
	}
	return 8, 2
}

type meshScene struct {
	Photos, SparsePoints *int
	Registered           int
	ReprojectionError    *float64
	GPUFeatures          *bool
	CPUMatchingRetry     bool
	VideoFrames          bool
	CoarseGps            bool
	MatchingStrategy     string
	CameraModel          string
	MaxPhotoWidth        int
	GsdMeters            *float64
	Georeference         json.RawMessage
}

func targetPcdSpacing(scene meshScene, densifyRes int) float64 {
	if scene.GsdMeters == nil || *scene.GsdMeters <= 0 || math.IsNaN(*scene.GsdMeters) || math.IsInf(*scene.GsdMeters, 0) {
		return 0
	}
	scale := 1.0
	if scene.MaxPhotoWidth > 0 && densifyRes > 0 && scene.MaxPhotoWidth > densifyRes {
		scale = float64(scene.MaxPhotoWidth) / float64(densifyRes)
	}
	return min(0.15, max(0.018, *scene.GsdMeters*scale))
}

func (s meshScene) backend() any {
	switch {
	case s.GPUFeatures == nil:
		return nil
	case !*s.GPUFeatures:
		return "pycolmap CPU"
	case s.CPUMatchingRetry:
		return "COLMAP GPU + CPU 补充匹配"
	default:
		return "COLMAP GPU"
	}
}
func meshSeconds(d time.Duration) float64 { return math.Round(d.Seconds()*100) / 100 }

// Worker threads and tool search path shared by prepare.py and every native stage,
// keeping CPU load polite on multi-core workstations (cap at 12, ~25-50% cores).
func (m *meshRuntime) env() ([]string, string) {
	cpu := runtime.NumCPU()
	threads := cpu - 2
	if cpu >= 16 {
		threads = cpu / 2
	}
	nt := strconv.Itoa(max(2, min(12, threads)))
	paths := []string{m.openMVSBin, os.Getenv("PATH")}
	for _, exe := range []string{m.texrecon, m.meshPolish} {
		if exe != "" {
			paths = append([]string{filepath.Dir(exe)}, paths...)
		}
	}
	return append(os.Environ(), "PATH="+strings.Join(paths, string(os.PathListSeparator)), "OMP_NUM_THREADS="+nt), nt
}

// meshBuild carries the state shared by the native stages of one mesh job.
// Each stage runs directly under the job context. Keep tool stdout out of the
// application event stream (the converter emits machine-readable JSON).
type meshBuild struct {
	ctx       context.Context
	converter string
	env       []string
	threads   string
	workers   int
	timings   map[string]float64
	sink      jobs.Sink
}

// step runs one native tool; a failure reports its exit code and last 20 lines.
// Timings accumulate so a retried stage reports its full cost.
func (b *meshBuild) step(key, cwd, exe string, args ...string) error {
	start := time.Now()
	cmd := process.CommandContext(b.ctx, exe, args...)
	cmd.Dir = cwd
	cmd.Env = b.env
	lowerMeshPriority(cmd)
	var tail []string
	if err := run(b.ctx, cmd, func(line string) { tail = append(tail[max(0, len(tail)-19):], line) }); err != nil {
		if b.ctx.Err() != nil {
			return b.ctx.Err()
		}
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return fmt.Errorf("%s 执行失败（退出码 %d）：\n%s", filepath.Base(exe), exit.ExitCode(), strings.Join(tail, "\n"))
		}
		return fmt.Errorf("%s: %w", filepath.Base(exe), err)
	}
	b.timings[key] += meshSeconds(time.Since(start))
	return nil
}

// convert runs osgb-tiles and decodes its JSON report into result when non-nil.
func (b *meshBuild) convert(result any, args ...string) error {
	cmd := process.CommandContext(b.ctx, b.converter, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stderr = &stderr
	if result != nil {
		cmd.Stdout = &stdout
	}
	if err := cmd.Run(); err != nil {
		if b.ctx.Err() != nil {
			return b.ctx.Err()
		}
		return fmt.Errorf("转换失败: %w %s", err, strings.TrimSpace(stderr.String()))
	}
	if result != nil {
		return json.Unmarshal(stdout.Bytes(), result)
	}
	return nil
}

// meshTexturing describes the selected texturer and how to (re)run it.
type meshTexturing struct {
	name, dir, obj string
	run            func() error
}

// texture runs the texturer and validates its atlases. A damaged atlas is kept
// for diagnosis and the texturer reruns once before the job fails.
func (b *meshBuild) texture(tx meshTexturing, work string) error {
	for attempt := 1; ; attempt++ {
		if err := tx.run(); err != nil {
			return err
		}
		if _, err := os.Stat(tx.obj); err != nil {
			return err
		}
		start := time.Now()
		faults, err := checkTextureAtlases(tx.dir, b.workers)
		b.timings["textureCheck"] += meshSeconds(time.Since(start))
		if err != nil {
			return err
		}
		if len(faults) == 0 {
			return nil
		}
		kept := b.keepTextureFaults(work, tx.dir, faults)
		if attempt > 1 {
			return fmt.Errorf("贴图图集连续两次校验失败：%s%s", describeTextureFaults(faults), kept)
		}
		b.sink.Log("warn", "贴图图集校验失败，重新生成贴图："+describeTextureFaults(faults))
	}
}

func (b *meshBuild) keepTextureFaults(work, dir string, faults []textureFault) string {
	dest, err := preserveTextureFaults(work, dir, faults)
	if err != nil {
		b.sink.Log("warn", "保留损坏贴图失败："+err.Error())
		return ""
	}
	b.sink.Log("warn", "已保留损坏贴图用于排查："+dest)
	return "（已保留至 " + dest + "）"
}

// export retries once when osgb-tiles cannot decode an atlas: damaged files
// are regenerated first, intact ones are treated as a transient read error.
func (b *meshBuild) export(tx meshTexturing, work string, export func() (map[string]any, error)) (map[string]any, error) {
	report, err := export()
	if err == nil || b.ctx.Err() != nil || !isTextureReadError(err) {
		return report, err
	}
	faults, checkErr := checkTextureAtlases(tx.dir, b.workers)
	if checkErr != nil {
		return nil, errors.Join(err, checkErr)
	}
	if len(faults) > 0 {
		b.keepTextureFaults(work, tx.dir, faults)
		b.sink.Log("warn", "导出时发现贴图图集损坏，重新生成贴图："+describeTextureFaults(faults))
		if err := b.texture(tx, work); err != nil {
			return nil, err
		}
	} else {
		b.sink.Log("warn", "贴图读取失败但文件校验完好，按瞬时读取错误重试导出")
	}
	if err := resetMeshExport(work); err != nil {
		return nil, err
	}
	return export()
}

func isTextureReadError(err error) bool {
	msg := err.Error()
	return strings.Contains(msg, "无法读取贴图文件") || strings.Contains(msg, "PNG lib error")
}

// resetMeshExport removes partial export products so the converter starts clean.
func resetMeshExport(work string) error {
	for _, name := range []string{"osgb", "pcd", "output"} {
		if err := os.RemoveAll(filepath.Join(work, name)); err != nil {
			return err
		}
	}
	return nil
}

func (r Runtime) buildMesh(ctx context.Context, work, quality, textureEnhance string, p meshPreset, stage func(string), extract, prepare time.Duration, videoSource *meshVideoSource, sink jobs.Sink) error {
	m := r.mesh
	data, err := os.ReadFile(filepath.Join(work, "scene.json"))
	if err != nil {
		return err
	}
	var scene meshScene
	if err = json.Unmarshal(data, &scene); err != nil {
		return err
	}
	isVideo := scene.VideoFrames || videoSource != nil
	res, faces := p.budgetFor(scene.Registered, isVideo)
	dataset := filepath.Join(work, "dataset")
	dir := filepath.Join(work, "mvs")
	tex := filepath.Join(dir, "textured")
	if err = os.MkdirAll(tex, 0700); err != nil {
		return err
	}
	num := strconv.Itoa
	env, nt := m.env()
	workers, _ := strconv.Atoi(nt)
	b := &meshBuild{ctx: ctx, converter: r.Converter, env: env, threads: nt, workers: workers,
		timings: map[string]float64{"prepare": meshSeconds(prepare)}, sink: sink}
	if extract > 0 {
		b.timings["extract"] = meshSeconds(extract)
	}
	tool := func(name string) string { return filepath.Join(m.openMVSBin, exeName(name)) }
	scenePath := filepath.Join(dir, "scene.mvs")
	dense := filepath.Join(dir, "scene_dense.mvs")
	stage("densify")
	if err = b.step("interfaceColmap", dir, tool("InterfaceCOLMAP"),
		"-i", dataset, "-o", scenePath, "--image-folder", filepath.Join(dataset, "images")); err != nil {
		return err
	}
	numViews, fuseViews := densifyViews(scene.Registered, isVideo)
	args := []string{"-i", scenePath, "-o", dense, "-w", dataset,
		"--resolution-level", num(p.level),
		"--max-resolution", num(res), "--min-resolution", "640",
		"--number-views", num(numViews), "--number-views-fuse", num(fuseViews),
		"--iters", "4", "--geometric-iters", "2", "--postprocess-dmaps", "1",
		"--filter-point-cloud", "1", "--estimate-roi", "2", "--crop-to-roi", "0",
		"--up-axis", "2", "--tower-mode", "0", "--roi-border", "10",
		"--max-threads", nt, "--process-priority", "-1"}
	if scene.Registered >= 150 {
		args = append(args, "--sub-scene-area", "10000")
	}
	if err = b.step("densify", dir, tool("DensifyPointCloud"), args...); err != nil {
		return err
	}
	stage("reconstruct")
	if err = b.step("reconstruct", dir, tool("ReconstructMesh"), "-i", dense, "-o", filepath.Join(dir, "scene_mesh.mvs"), "-w", dataset,
		"--min-point-distance", p.distance, "--free-space-support", "0", "--target-face-num", num(faces),
		"--remove-spurious", "15", "--remove-spikes", "1", "--close-holes", "15",
		"--smooth", "1", "--roi-border", "10",
		"--max-threads", nt, "--process-priority", "-1"); err != nil {
		return err
	}
	mesh := filepath.Join(dir, "scene_mesh.ply")
	if _, err = os.Stat(mesh); err != nil {
		return err
	}
	polished := m.meshPolish != ""
	if polished {
		stage("polish")
		flat := filepath.Join(dir, "scene_mesh_flat.ply")
		if err = b.step("polish", dir, m.meshPolish, "--input", mesh, "--output", flat, "--normal-sigma-deg", "20.0",
			"--iterations", "4", "--vertex-iterations", "8", "--max-disp", "0.04", "--threads", nt); err != nil {
			return err
		}
		if _, err = os.Stat(flat); err != nil {
			return err
		}
		mesh = flat
	}
	cams := map[string]int{}
	var texEnhanceReport map[string]any
	var tx meshTexturing
	if m.texrecon != "" {
		views := filepath.Join(dir, "tex_scene")
		start := time.Now()
		if err = b.convert(&cams, "--tex-scene", dataset, views); err != nil {
			return err
		}
		b.timings["cameraExport"] = meshSeconds(time.Since(start))
		if texEnhanceReport, err = r.enhanceTextureViews(b, work, views, resolveTextureEnhanceMode(textureEnhance, isVideo), stage); err != nil {
			return err
		}
		outlierRemoval := "gauss_damping"
		if isVideo {
			outlierRemoval = "gauss_clamping"
		}
		tx = meshTexturing{name: "texrecon", dir: tex, obj: filepath.Join(tex, "model.obj"), run: func() error {
			return b.step("texture", tex, m.texrecon, views, mesh, filepath.Join(tex, "model"),
				"-d", "gmi", "-s", "potts", "-o", outlierRemoval, "--keep_unseen_faces",
				"--no_intermediate_results", "--num_threads="+nt, "--max_texture_size="+num(p.texture))
		}}
	} else {
		tx = meshTexturing{name: "openmvs-fallback", dir: tex, obj: filepath.Join(tex, "scene_textured.obj"), run: func() error {
			return b.step("texture", tex, tool("TextureMesh"), "-i", scenePath, "-m", mesh, "-o", filepath.Join(tex, "scene_textured.mvs"), "-w", dataset,
				"--resolution-level", "0", "--max-texture-size", num(p.texture),
				"--global-seam-leveling", "0", "--local-seam-leveling", "0",
				"--export-type", "obj",
				"--max-threads", nt, "--process-priority", "-1")
		}}
	}
	stage("texture")
	if err = b.texture(tx, work); err != nil {
		return err
	}
	stage("export")
	start := time.Now()
	report, err := b.export(tx, work, func() (map[string]any, error) {
		return exportMeshWithOptions(work, tx.obj, filepath.Join(dir, "scene_dense.ply"), scene.Georeference, num(p.jpeg), nt, targetPcdSpacing(scene, res), b.convert)
	})
	if err != nil {
		return err
	}
	b.timings["export"] = meshSeconds(time.Since(start))
	total := 0.0
	for _, v := range b.timings {
		total += v
	}
	for k, v := range map[string]any{
		"engine": "mesh", "appVersion": r.AppVersion, "featureBackend": scene.backend(),
		"productType": "mesh-3dtiles", "quality": quality, "texturer": tx.name, "polished": polished,
		"videoFrames": isVideo,
		"photos":      scene.Photos, "registered": scene.Registered, "sparsePoints": scene.SparsePoints,
		"reprojectionError": scene.ReprojectionError, "georeference": scene.Georeference,
		"densify":     map[string]int{"level": p.level, "resolution": res, "number_views": numViews, "fuse_views": fuseViews},
		"meshFaceCap": faces, "cameraExport": cams, "timingsSeconds": b.timings,
		"totalSeconds": math.Round(total*100) / 100,
	} {
		report[k] = v
	}
	if scene.MatchingStrategy != "" {
		report["matchingStrategy"] = scene.MatchingStrategy
	}
	if videoSource != nil {
		report["videoSource"] = videoSource
	}
	if texEnhanceReport != nil {
		report["textureEnhance"] = texEnhanceReport
	}
	data, err = json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	sink.Log("info", fmt.Sprintf("实景网格各阶段合计 %.2f 秒", total))
	return os.WriteFile(filepath.Join(work, "output", "conversion-report.json"), data, 0600)
}

// enhanceTextureViews optionally sharpens (and for video, upscales) the
// texturing views in place and returns tex_enhance.py's report.
func (r Runtime) enhanceTextureViews(b *meshBuild, work, views, mode string, stage func(string)) (map[string]any, error) {
	if mode == jobs.TextureEnhanceOff || r.python == "" {
		return nil, nil
	}
	stage("enhance")
	start := time.Now()
	script := filepath.Join(work, "tex_enhance.py")
	if err := os.WriteFile(script, []byte(texEnhanceScript), 0600); err != nil {
		return nil, err
	}
	cmd := process.CommandContext(b.ctx, r.python, "-I", "-B", "-X", "utf8", "-u", script,
		views, "--mode", mode, "--threads", b.threads)
	cmd.Env = b.env
	lowerMeshPriority(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if b.ctx.Err() != nil {
			return nil, b.ctx.Err()
		}
		return nil, fmt.Errorf("贴图视图提清失败: %w %s", err, strings.TrimSpace(stderr.String()))
	}
	var report map[string]any
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		return nil, fmt.Errorf("贴图视图提清报告解析失败: %w", err)
	}
	b.timings["textureEnhance"] = meshSeconds(time.Since(start))
	if applied, _ := report["applied"].(bool); applied {
		kept, _ := report["keptViews"].(float64)
		total, _ := report["inputViews"].(float64)
		dropped, _ := report["droppedBlurryViews"].(float64)
		upscaled, _ := report["upscaledViews"].(float64)
		enhanced, _ := report["enhancedViews"].(float64)
		b.sink.Log("info", fmt.Sprintf("贴图视图提清（%s）：保留 %.0f/%.0f 张，筛除 %.0f 张模糊帧，去模糊 %.0f 张，2× 超分 %.0f 张",
			mode, kept, total, dropped, enhanced, upscaled))
	}
	return report, nil
}
