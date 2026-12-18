package gaussian

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/process"
	gaussianscripts "github.com/muq9738/jinggou/app/scripts"
)

type openMVSRuntime struct {
	bin, library, backend string // OpenMVS folder, visibility library, depth device
	tool, source          string // external MVS executable, depth source
	guided                bool
	separatePriors        bool
	photoSheets           bool
}

func (r Runtime) OpenMVSError() string { return r.openMVSError }

// Where per-view depth comes from. OpenMVS stays the default so every existing
// installation keeps running unchanged; a pluggable tool that writes COLMAP
// geometric maps is an alternative source for the same downstream contract.
const (
	mvsOpenMVS     = "openmvs"
	mvsColmapCUDA  = "colmap-cuda"
	mvsExternal    = "external"
	mvsPrecomputed = "precomputed"
)

// Each source names the depth devices it may report. A native OpenMVS
// installation can only use its own compute backends, COLMAP CUDA runs on
// NVIDIA GPUs via patch_match_stereo without PyTorch/gsplat, and a wgpu tool
// may run on any adapter it supports. A silent downgrade is never accepted.
var mvsDevices = map[string][]string{
	mvsOpenMVS:     {"cpu", "metal"},
	mvsColmapCUDA:  {"cuda"},
	mvsExternal:    {"cpu", "metal", "vulkan", "dx12", "wgpu"},
	mvsPrecomputed: {"cpu", "metal", "vulkan", "dx12", "wgpu", "cuda"},
}

func validMVSDevice(source, device string) bool {
	return slices.Contains(mvsDevices[source], device)
}

// Historical reports predate depthSource, so only the native path may omit it.
func (m *openMVSRuntime) depthSource() string {
	if m.source == "" {
		return mvsOpenMVS
	}
	return m.source
}

func (m *openMVSRuntime) confirmedSource(report string) bool {
	source := m.depthSource()
	return report == source || (report == "" && source == mvsOpenMVS)
}

func mvsDeviceError(source string) string {
	if source == mvsOpenMVS {
		return "JINGGOU_OPENMVS_BACKEND 或 JINGGOU_MVS_BACKEND 请选择 cpu，macOS 也可使用 metal。"
	}
	if source == mvsColmapCUDA {
		return "COLMAP CUDA 深度后端（JINGGOU_MVS_SOURCE=colmap-cuda）请使用 cuda 设备。"
	}
	return "JINGGOU_MVS_BACKEND 请选择 cpu、wgpu、vulkan 或 dx12，macOS 也可使用 metal。"
}

// This path uses a separate MVS installation. Do not probe for a GPU or
// require PyTorch or gsplat to offer it.
func discoverOpenMVS(ctx context.Context, bin, dataDir string, cfg RuntimeSettings, python, brushHelp string) (*openMVSRuntime, string) {
	folder := os.Getenv("JINGGOU_OPENMVS_BIN")
	if folder == "" {
		folder = cfg.OpenMVSBin
	}
	libraryEnv := strings.TrimSpace(os.Getenv("JINGGOU_ORBIT_LIBRARY"))
	libraryExplicit := libraryEnv != "" || cfg.OrbitLibrary != ""
	library := resolveOrbitLibrary(bin, dataDir, cfg)
	tool := os.Getenv("JINGGOU_MVS_TOOL")
	if tool == "" {
		tool = cfg.MVSTool
	}
	colmapExe := resolveColmapPath(bin, dataDir, cfg)
	sourceHint := strings.TrimSpace(os.Getenv("JINGGOU_MVS_SOURCE"))
	if sourceHint == "" {
		sourceHint = cfg.MVSSource
	}
	backend := os.Getenv("JINGGOU_MVS_BACKEND")
	if backend == "" {
		backend = os.Getenv("JINGGOU_OPENMVS_BACKEND")
	}
	if backend == "" {
		backend = cfg.MVSBackend
	}
	libraryPresent := library != ""
	if libraryPresent {
		if info, err := os.Stat(library); err != nil || !info.Mode().IsRegular() {
			libraryPresent = false
		}
	}
	source := mvsOpenMVS
	switch sourceHint {
	case "":
		if tool != "" {
			source = mvsExternal
		} else if folder == "" && colmapExe != "" && (backend == "cuda" || (backend == "" && libraryPresent)) {
			source = mvsColmapCUDA
			tool = colmapExe
		}
	case mvsOpenMVS:
		source = mvsOpenMVS
	case mvsExternal:
		source = mvsExternal
	case mvsColmapCUDA:
		source = mvsColmapCUDA
		if tool == "" {
			tool = colmapExe
		}
		if tool == "" && runtime.GOOS == "windows" {
			tool = filepath.Join(bin, "gaussian", "colmap", "bin", "colmap.exe")
		}
	default:
		return nil, "JINGGOU_MVS_SOURCE 请选择 openmvs、colmap-cuda 或 external。"
	}
	if folder == "" && !libraryExplicit && tool == "" && sourceHint == "" {
		return nil, ""
	}
	if source == mvsOpenMVS && folder == "" {
		return nil, "请用 JINGGOU_OPENMVS_BIN 指定 OpenMVS 可执行文件所在目录，或用 JINGGOU_MVS_TOOL 指定实现几何深度契约的外部工具。"
	}
	if source == mvsColmapCUDA && tool == "" {
		return nil, "请用 JINGGOU_COLMAP 或 JINGGOU_MVS_TOOL 指定支持 CUDA PatchMatch 的 COLMAP 可执行文件。"
	}
	if backend == "" {
		if source == mvsColmapCUDA {
			backend = "cuda"
		} else if runtime.GOOS == "darwin" {
			backend = "metal"
		} else {
			backend = "cpu"
		}
	}
	if !validMVSDevice(source, backend) || (backend == "metal" && runtime.GOOS != "darwin") {
		return nil, mvsDeviceError(source)
	}
	suffix := ""
	if runtime.GOOS == "windows" {
		suffix = ".exe"
	}
	executable := func(path string) bool {
		info, err := os.Stat(path)
		return err == nil && info.Mode().IsRegular() &&
			(runtime.GOOS == "windows" || info.Mode().Perm()&0111 != 0)
	}
	switch source {
	case mvsOpenMVS:
		for _, name := range []string{"InterfaceCOLMAP", "DensifyPointCloud"} {
			if !executable(filepath.Join(folder, name+suffix)) {
				return nil, "请检查 JINGGOU_OPENMVS_BIN 目录中的 " + name + suffix + "。"
			}
		}
	case mvsColmapCUDA:
		if !executable(tool) {
			return nil, "请检查 JINGGOU_COLMAP 或 JINGGOU_MVS_TOOL 指向的 COLMAP 可执行文件。"
		}
		help, err := colmapCommand(ctx, tool, "patch_match_stereo", "-h").CombinedOutput()
		if err != nil || !strings.Contains(string(help), "PatchMatchStereo.geom_consistency") || strings.Contains(string(help), "without CUDA") {
			return nil, "请指定支持 CUDA PatchMatch 的 COLMAP 可执行文件（JINGGOU_COLMAP / JINGGOU_MVS_TOOL）。"
		}
	default:
		if !executable(tool) {
			return nil, "请检查 JINGGOU_MVS_TOOL 指向的外部 MVS 可执行文件。"
		}
	}
	if !libraryPresent {
		return nil, "请配置 JINGGOU_ORBIT_LIBRARY 指向本机的环绕可见性动态库。"
	}
	if !strings.Contains(brushHelp, "--match-alpha-weight") {
		return nil, "OpenMVS 需要支持 --match-alpha-weight 的 Brush。"
	}
	guided := os.Getenv("JINGGOU_BRUSH_GUIDED")
	if guided == "" && cfg.BrushGuided {
		guided = "1"
	}
	if guided != "" && guided != "0" && guided != "1" {
		return nil, "JINGGOU_BRUSH_GUIDED 请选择 0 或 1。"
	}
	separate := os.Getenv("JINGGOU_SEPARATE_PRIORS")
	if separate == "" && cfg.SeparatePriors {
		separate = "1"
	}
	if separate != "" && separate != "0" && separate != "1" {
		return nil, "JINGGOU_SEPARATE_PRIORS 请选择 0 或 1。"
	}
	sheets := os.Getenv("JINGGOU_PHOTO_SHEETS")
	if sheets != "" && sheets != "0" && sheets != "1" {
		return nil, "JINGGOU_PHOTO_SHEETS 请选择 0 或 1。"
	}
	if sheets == "1" {
		guided, separate = "1", "1"
	}
	check := "import ctypes, cv2, sys; from pycolmap import stereo_fusion, StereoFusionOptions, create_pose_prior_bundle_adjuster; ctypes.CDLL(sys.argv[1]).observe"
	if err := process.CommandContext(ctx, python, "-I", "-c", check, library).Run(); err != nil {
		return nil, "请检查 JINGGOU_ORBIT_LIBRARY 动态库、OpenCV 和支持多视融合与位姿先验的 pycolmap。"
	}
	return &openMVSRuntime{bin: folder, library: library, backend: backend, tool: tool, source: source,
		guided: guided == "1", separatePriors: separate == "1", photoSheets: sheets == "1"}, ""
}

// Keep the same relative script locations as the standalone pipeline. The
// generated app never reads Python source from the photo or output folder.
func stageOpenMVS(work string) error {
	if err := os.CopyFS(filepath.Join(work, "scripts"), gaussianscripts.Portable); err != nil {
		return err
	}
	dir := filepath.Join(work, "internal", "gaussian")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	for file, script := range map[string]string{
		"prepare.py": prepareScript, "export.py": exportScript,
		"mvs_geometry.py": geometryScript, "mvs_pipeline.py": mvsPipelineScript,
	} {
		if err := os.WriteFile(filepath.Join(dir, file), []byte(script), 0600); err != nil {
			return err
		}
	}
	return nil
}

const openMVSSteps = 4200

func (r Runtime) reconstructOpenMVS(ctx context.Context, spec jobs.Spec, sink jobs.Sink, work string, stage func(string)) error {
	if err := stageOpenMVS(work); err != nil {
		return err
	}
	m := r.openMVS
	output := filepath.Join(work, "output")
	args := []string{"-I", "-B", "-X", "utf8", "-u", filepath.Join(work, "scripts", "gaussian", "portable_mvs.py"),
		"--input", spec.Input, "--output", output}
	if m.bin != "" {
		args = append(args, "--openmvs-bin", m.bin)
	}
	args = append(args, "--brush", r.brush, "--backend", m.backend,
		"--orbit-library", m.library, "--complete-structures")
	if m.guided {
		args = append(args, "--guided")
	}
	if m.separatePriors {
		args = append(args, "--separate-priors")
	}
	if m.photoSheets {
		args = append(args, "--photo-sheets")
	}
	// Only pass the non-default depth source, so legacy installations keep the
	// exact command line they had before pluggable backends existed.
	if m.depthSource() != mvsOpenMVS {
		args = append(args, "--depth-backend", m.depthSource())
	}
	if m.tool != "" {
		args = append(args, "--mvs-tool", m.tool)
	}
	cmd := process.CommandContext(ctx, r.python, args...)
	cmd.Env = brushEnv(os.Environ())
	stage("prepare")
	progress := jobs.Progress{Stage: "train", Total: openMVSSteps, Unit: "steps", Source: "brush"}
	err := runOpenMVSCommand(ctx, cmd, func(line string) {
		switch {
		case strings.HasPrefix(line, "OpenMVS PatchMatch"):
			stage("multiview")
			sink.Log("info", line)
		case strings.HasPrefix(line, "深度后端"), strings.HasPrefix(line, "外部 MVS PatchMatch"), strings.HasPrefix(line, "COLMAP CUDA PatchMatch"):
			stage("multiview")
			sink.Log("info", line)
		case strings.HasPrefix(line, "Brush 多视"):
			sink.Log("info", line)
			sink.Progress(progress)
		case line == "structure":
			progress.Done = progress.Total
			sink.Progress(progress)
			stage(line)
		case strings.HasPrefix(line, "实拍基底 "), strings.HasPrefix(line, "按实拍细分 "), strings.HasPrefix(line, "视觉层新增 "):
			sink.Log("info", line)
		default:
			if fields := refinement.FindStringSubmatch(line); fields != nil {
				progress.Done, _ = strconv.Atoi(fields[1])
				sink.Progress(progress)
				return
			}
			stage(line)
		}
	})
	if err != nil {
		return fmt.Errorf("OpenMVS 照片建模失败：%w", err)
	}
	stage("export")
	if err := m.checkOutput(output); err != nil {
		return err
	}
	sink.Log("info", "仅使用照片多视表面测量。独立推测层只供漫游，不能用于测量或确认建筑构造。")
	return nil
}

func (m *openMVSRuntime) checkOutput(output string) error {
	data, err := os.ReadFile(filepath.Join(output, "conversion-report.json"))
	if err != nil {
		return err
	}
	var report struct {
		Engine, Quality, DepthBackend, DepthSource string
		Steps, Splats, MeasurePoints               int
		Registered                                 int
		Georeference                               *mvsReference
		MVS                                        struct{ Count, FusionViews int }
		Training                                   struct {
			Steps, Splats, DepthUpdates, DepthSamples int
			Guided, SheetSupervision                  bool
			Seeding                                   struct {
				Strict                     bool
				WeightedPhotos, Peripheral int
			}
		}
		Layers struct {
			Observed, Inferred         int
			ObservedFile, InferredFile string
			UseForMeasurement          *bool
		}
	}
	if err := json.Unmarshal(data, &report); err != nil {
		return err
	}
	tr, layers := report.Training, report.Layers
	if report.Engine != "brush-openmvs-structure" || report.Quality != "full" || report.DepthBackend != m.backend ||
		!validMVSDevice(m.depthSource(), report.DepthBackend) || !m.confirmedSource(report.DepthSource) ||
		report.Steps != openMVSSteps || tr.Steps != report.Steps || tr.Splats < 1 || tr.Guided != m.guided ||
		(m.guided && (tr.DepthUpdates != tr.Steps/4 || tr.DepthSamples < 1)) ||
		tr.SheetSupervision != m.photoSheets ||
		(m.photoSheets && (!tr.Seeding.Strict || report.Registered < report.MVS.FusionViews ||
			tr.Seeding.WeightedPhotos != report.Registered ||
			tr.Seeding.Peripheral != 0)) ||
		report.Georeference == nil || report.MVS.Count < 1 || report.MVS.FusionViews < 3 {
		return errors.New("OpenMVS 重建报告缺少有效定位、多视几何或训练信息")
	}
	if layers.Observed < 1 || layers.Inferred < 0 || layers.Observed+layers.Inferred != report.Splats ||
		layers.ObservedFile != "observed.ply" || layers.UseForMeasurement == nil || *layers.UseForMeasurement ||
		(layers.Inferred > 0 && layers.InferredFile != "inferred.ply") || (layers.Inferred == 0 && layers.InferredFile != "") {
		return errors.New("实拍基底或独立推测层记录无效")
	}
	checkView := func(name, uri, mode string) error {
		return checkMVSSurface(output, name, report.Georeference, report.MVS.Count, report.MeasurePoints,
			&mvsPreview{URI: uri, Mode: mode, Inferred: layers.Inferred})
	}
	if err := checkView("tileset.json", "model.glb", "combined"); err != nil {
		return err
	}
	files := []string{"observed.ply"}
	if layers.Inferred > 0 {
		if err := checkView("observed.json", "observed.glb", "observed"); err != nil {
			return err
		}
		files = append(files, "inferred.ply", "observed.glb")
	}
	for _, name := range files {
		info, err := os.Stat(filepath.Join(output, name))
		if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			return fmt.Errorf("高斯分层产物缺失或为空：%s", name)
		}
	}
	return nil
}
