package gaussian

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/muq9738/jinggou/app/internal/hostpath"
	"github.com/muq9738/jinggou/app/internal/process"
)

const (
	defaultOpenMVSWinCUDAURL = "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64_CUDA.7z"
	defaultOpenMVSWinZipURL  = "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64.zip"
	maxInstallerLogLines     = 200
)

// componentDownloadURLs maps component -> "GOOS/GOARCH" -> verified official release URL.
var componentDownloadURLs = map[string]map[string]string{
	"brush": {
		"windows/amd64": "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip",
		"darwin/arm64":  "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-aarch64-apple-darwin.tar.xz",
		"linux/amd64":   "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-unknown-linux-gnu.tar.xz",
	},
	"colmap": {
		"windows/amd64": "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip",
		"darwin/arm64":  "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-arm64-macos.zip",
	},
	"openmvs": {
		"windows/amd64": defaultOpenMVSWinCUDAURL,
		"darwin/arm64":  "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_macOS_arm64.zip",
		"linux/amd64":   "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Ubuntu_x64.zip",
	},
	"uv": {
		"windows/amd64": "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-pc-windows-msvc.zip",
		"windows/arm64": "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-aarch64-pc-windows-msvc.zip",
		"darwin/arm64":  "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-aarch64-apple-darwin.tar.gz",
		"darwin/amd64":  "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-apple-darwin.tar.gz",
		"linux/amd64":   "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-unknown-linux-gnu.tar.gz",
		"linux/arm64":   "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-aarch64-unknown-linux-gnu.tar.gz",
	},
}

func componentDownloadURL(component string) string {
	return componentDownloadURLFor(component, runtime.GOOS, runtime.GOARCH)
}

func componentDownloadURLFor(component, goos, goarch string) string {
	if table := componentDownloadURLs[component]; table != nil {
		return table[goos+"/"+goarch]
	}
	return ""
}

var defaultGitHubDownloadProxies = []string{
	"https://gh-proxy.com/",
	"https://ghfast.top/",
	"https://gh-proxy.org/",
}

// SystemPython describes a Python interpreter found on the host machine.
type SystemPython struct {
	Path    string `json:"path"`
	Version string `json:"version"`
	Source  string `json:"source"`
}

// ComponentStatus reports the readiness of an individual Gaussian component.
type ComponentStatus struct {
	Ready         bool     `json:"ready"`
	Path          string   `json:"path,omitempty"`
	Source        string   `json:"source"` // env | settings | managed | bundled | system | workspace | none
	EnvOverride   bool     `json:"envOverride,omitempty"`
	Detail        string   `json:"detail,omitempty"`
	DetailKey     string   `json:"detailKey,omitempty"`
	DetailArgs    MsgArgs  `json:"detailArgs,omitempty"`
	DownloadURL   string   `json:"downloadUrl,omitempty"`
	InstallHint   string   `json:"installHint,omitempty"`
	Capabilities  []string `json:"capabilities,omitempty"`
	NotApplicable bool     `json:"notApplicable,omitempty"`
	Device        string   `json:"device,omitempty"`
	ModelsReady   bool     `json:"modelsReady,omitempty"`
	Models        []string `json:"models,omitempty"`
	ModelsDir     string   `json:"modelsDir,omitempty"`
}

// InstallTaskStatus tracks the active or most recent component installation.
type InstallTaskStatus struct {
	Active          bool     `json:"active"`
	Component       string   `json:"component,omitempty"`
	Mode            string   `json:"mode,omitempty"`
	Stage           string   `json:"stage,omitempty"`
	Message         string   `json:"message,omitempty"`
	MessageKey      string   `json:"messageKey,omitempty"`
	MessageArgs     MsgArgs  `json:"messageArgs,omitempty"`
	DownloadedBytes int64    `json:"downloadedBytes,omitempty"`
	TotalBytes      int64    `json:"totalBytes,omitempty"`
	Percent         int      `json:"percent,omitempty"`
	Done            bool     `json:"done,omitempty"`
	Error           string   `json:"error,omitempty"`
	ErrorKey        string   `json:"errorKey,omitempty"`
	ErrorArgs       MsgArgs  `json:"errorArgs,omitempty"`
	Logs            []string `json:"logs,omitempty"`
}

// RuntimeStatus is returned by GET /api/gaussian/runtime.
type RuntimeStatus struct {
	Platform              string            `json:"platform"`
	RuntimeDir            string            `json:"runtimeDir"`
	DefaultRuntimeDir     string            `json:"defaultRuntimeDir,omitempty"`
	RuntimeDirEnvOverride bool              `json:"runtimeDirEnvOverride,omitempty"`
	Available             bool              `json:"available"`
	Engines               []string          `json:"engines"`
	Error                 string            `json:"error,omitempty"`
	ErrorKey              string            `json:"errorKey,omitempty"`
	ErrorArgs             MsgArgs           `json:"errorArgs,omitempty"`
	Settings              RuntimeSettings   `json:"settings"`
	SystemPythons         []SystemPython    `json:"systemPythons"`
	Python                ComponentStatus   `json:"python"`
	Brush                 ComponentStatus   `json:"brush"`
	Colmap                ComponentStatus   `json:"colmap"`
	OpenMVS               ComponentStatus   `json:"openmvs"`
	Texrecon              ComponentStatus   `json:"texrecon"`
	MeshPolish            ComponentStatus   `json:"meshPolish"`
	CUDA                  ComponentStatus   `json:"cuda"`
	Orbit                 ComponentStatus   `json:"orbit"`
	Semantic              ComponentStatus   `json:"semantic"`
	FFmpeg                ComponentStatus   `json:"ffmpeg"`
	MeshDetail            string            `json:"meshDetail,omitempty"`
	MeshDetailKey         string            `json:"meshDetailKey,omitempty"`
	MeshDetailArgs        MsgArgs           `json:"meshDetailArgs,omitempty"`
	MVSDetail             string            `json:"mvsDetail,omitempty"`
	MVSDetailKey          string            `json:"mvsDetailKey,omitempty"`
	MVSDetailArgs         MsgArgs           `json:"mvsDetailArgs,omitempty"`
	CUDADetail            string            `json:"cudaDetail,omitempty"`
	CUDADetailKey         string            `json:"cudaDetailKey,omitempty"`
	CUDADetailArgs        MsgArgs           `json:"cudaDetailArgs,omitempty"`
	Task                  InstallTaskStatus `json:"task"`
}

// InstallRequest starts a modular component download, venv install, or offline import.
type InstallRequest struct {
	Component    string `json:"component"`              // python | brush | colmap | bundle
	Mode         string `json:"mode"`                   // system-python | portable-python | download | import-file | import-archive | use-existing
	Path         string `json:"path,omitempty"`         // local file/archive/dir path
	SystemPython string `json:"systemPython,omitempty"` // host python path for venv creation
	PipIndexURL  string `json:"pipIndexUrl,omitempty"`  // optional PyPI mirror
	CustomURL    string `json:"customUrl,omitempty"`    // optional custom download URL
	InstallDeps  bool   `json:"installDeps,omitempty"`  // when use-existing python, run pip install
}

// RuntimeManager manages persistent Gaussian component configuration, probing,
// online downloads, and offline imports without requiring application restarts.
type RuntimeManager struct {
	binDir   string
	dataDir  string
	onReload func()
	client   *http.Client

	mu           sync.Mutex
	task         InstallTaskStatus
	cancelFn     context.CancelFunc
	proxies      []string
	ffmpegPath   string
	ffmpegSource string
}

// SetFFmpeg registers the resolved FFmpeg path and discovery source for status reporting.
func (m *RuntimeManager) SetFFmpeg(path, source string) {
	m.mu.Lock()
	m.ffmpegPath = strings.TrimSpace(path)
	m.ffmpegSource = strings.TrimSpace(source)
	m.mu.Unlock()
}

// NewRuntimeManager creates a manager bound to the application binary directory
// and persistent data directory.
func NewRuntimeManager(binDir, dataDir string, onReload func()) *RuntimeManager {
	return &RuntimeManager{
		binDir:   binDir,
		dataDir:  dataDir,
		onReload: onReload,
		client:   &http.Client{Timeout: 0},
		proxies:  append([]string(nil), defaultGitHubDownloadProxies...),
	}
}

// Close cancels any running installation task.
func (m *RuntimeManager) Close() {
	m.Cancel()
}

// Cancel stops an active installation task if one is running.
func (m *RuntimeManager) Cancel() bool {
	m.mu.Lock()
	cancel := m.cancelFn
	active := m.task.Active
	m.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	return active
}

// SaveSettings persists manual component settings and triggers a hot reload.
func (m *RuntimeManager) SaveSettings(cfg RuntimeSettings) (RuntimeStatus, error) {
	cfg.normalize()
	if cfg.RuntimeDir != "" {
		if !filepath.IsAbs(cfg.RuntimeDir) {
			return RuntimeStatus{}, codedErr("be.settings.runtimeDirAbs", "组件存放目录必须是绝对路径", nil, nil)
		}
		if err := os.MkdirAll(cfg.RuntimeDir, 0700); err != nil {
			return RuntimeStatus{}, codedErr("be.settings.runtimeDirCreate", "无法创建组件存放目录：{detail}", MsgArgs{"detail": err.Error()}, err)
		}
	}
	prev, _ := LoadRuntimeSettings(m.dataDir)
	prevRoot := EffectiveRuntimeDir(m.dataDir, prev)
	nextRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if !sameCleanPath(prevRoot, nextRoot) {
		if isPathWithinDir(cfg.Python, prevRoot) {
			cfg.Python = ""
		}
		if isPathWithinDir(cfg.Brush, prevRoot) {
			cfg.Brush = ""
		}
		if isPathWithinDir(cfg.Colmap, prevRoot) {
			cfg.Colmap = ""
		}
		if isPathWithinDir(cfg.OpenMVSBin, prevRoot) {
			cfg.OpenMVSBin = ""
		}
		if isPathWithinDir(cfg.Texrecon, prevRoot) {
			cfg.Texrecon = ""
		}
		if isPathWithinDir(cfg.OrbitLibrary, prevRoot) {
			cfg.OrbitLibrary = ""
		}
	}
	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return RuntimeStatus{}, err
	}
	if m.onReload != nil {
		m.onReload()
	}
	return m.Inspect(context.Background()), nil
}

// Inspect probes all individual components and returns their live status.
func (m *RuntimeManager) Inspect(ctx context.Context) RuntimeStatus {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	if cfg.PipIndexURL == "" {
		cfg.PipIndexURL = DefaultPipIndexURL
	}
	if ctx == nil {
		ctx = context.Background()
	}
	probeCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	rt, rtErr := DiscoverWithOptions(m.binDir, m.dataDir, &cfg)
	pyStatus := m.inspectPython(probeCtx, cfg)
	brushStatus := m.inspectBrush(probeCtx, cfg)
	colmapStatus := m.inspectColmap(probeCtx, cfg)
	openmvsStatus := m.inspectOpenMVS(cfg)
	texreconStatus := m.inspectTexrecon(cfg)
	polishStatus := m.inspectMeshPolish(cfg)
	cudaStatus := m.inspectCUDA(probeCtx, cfg, pyStatus, colmapStatus)
	semanticStatus := m.inspectSemantic(probeCtx, cfg)

	status := RuntimeStatus{
		Platform:              runtime.GOOS + "/" + runtime.GOARCH,
		RuntimeDir:            EffectiveRuntimeDir(m.dataDir, cfg),
		DefaultRuntimeDir:     RuntimeDir(m.dataDir),
		RuntimeDirEnvOverride: strings.TrimSpace(os.Getenv("JINGGOU_GAUSSIAN_DIR")) != "",
		Available:             rtErr == nil && len(rt.Engines()) > 0,
		Engines:               rt.Engines(),
		Settings:              cfg,
		SystemPythons:         detectSystemPythons(probeCtx),
		Python:                pyStatus,
		Brush:                 brushStatus,
		Colmap:                colmapStatus,
		OpenMVS:               openmvsStatus,
		Texrecon:              texreconStatus,
		MeshPolish:            polishStatus,
		CUDA:                  cudaStatus,
		Orbit:                 m.inspectOrbit(cfg),
		Semantic:              semanticStatus,
		FFmpeg:                m.inspectFFmpeg(),
		MeshDetail:            rt.MeshError(),
		MeshDetailKey:         rt.meshErrorKey,
		MeshDetailArgs:        rt.meshErrorArgs,
		MVSDetail:             rt.OpenMVSError(),
		MVSDetailKey:          rt.openMVSErrorKey,
		MVSDetailArgs:         rt.openMVSErrorArgs,
		CUDADetail:            rt.CUDAError(),
		CUDADetailKey:         rt.cudaErrorKey,
		CUDADetailArgs:        rt.cudaErrorArgs,
		Task:                  m.snapshotTask(),
	}
	if status.Engines == nil {
		status.Engines = []string{}
	}
	if rtErr != nil {
		status.Error = rtErr.Error()
		if key, args, ok := ExtractCodedError(rtErr); ok {
			status.ErrorKey = key
			status.ErrorArgs = cloneArgs(args)
		}
	}
	return status
}

func (m *RuntimeManager) inspectPython(ctx context.Context, cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_PYTHON"))
	path := resolvePythonPath(m.binDir, m.dataDir, cfg)
	source := componentSource(env, cfg.Python, managedPythonPathFor(m.dataDir, cfg), path)
	st := ComponentStatus{Path: path, Source: source, EnvOverride: env != ""}
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		st.Path = ""
		st.Source = "none"
		st.setDetail("be.python.missing", "未安装：可直接用本机 Python 建环境，或自动下载便携 Python", nil)
		return st
	}
	check := "import sys, numpy, plyfile, pyproj, scipy.spatial, PIL.Image, pycolmap; " +
		"from pycolmap import FeatureExtractionOptions, UndistortCameraOptions; " +
		"print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
	out, err := process.CommandContext(ctx, path, "-I", "-c", check).CombinedOutput()
	if err != nil {
		st.setDetail("be.python.missingDeps", "Python 存在但缺少照片建模依赖（numpy/pycolmap/scipy 等），可一键补装", nil)
		return st
	}
	ver := strings.TrimSpace(string(out))
	st.Ready = true
	st.setDetail("be.python.ready", "Python {ver}（基础依赖齐全）", MsgArgs{"ver": ver})
	return st
}

func (m *RuntimeManager) inspectBrush(ctx context.Context, cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_BRUSH"))
	path := resolveBrushPath(m.binDir, m.dataDir, cfg)
	source := m.classifySource(env, cfg.Brush, managedBrushPathFor(m.dataDir, cfg), path)
	st := ComponentStatus{Path: path, Source: source, EnvOverride: env != "", DownloadURL: brushDownloadURL()}
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		st.Path = ""
		st.Source = "none"
		st.InstallHint = hostpath.InstallHint("brush")
		st.setDetail("be.brush.missing", "未安装：可一键下载官方 Brush 0.3.0 或导入本地文件/压缩包", nil)
		return st
	}
	help, err := process.CommandContext(ctx, path, "--help").Output()
	if err != nil || !strings.Contains(string(help), "--growth-stop-iter") {
		st.setDetail("be.brush.outdated", "文件存在但不支持 --growth-stop-iter，请更新为 Brush 0.3.0+", nil)
		return st
	}
	st.Ready = true
	if strings.Contains(string(help), "--match-alpha-weight") {
		st.setDetail("be.brush.readyFull", "已就绪（支持多视深度初始化与兼容模式）", nil)
	} else {
		st.setDetail("be.brush.readyCompat", "已就绪（支持兼容模式；多视深度需支持 --match-alpha-weight 的 0.3.0+）", nil)
	}
	return st
}

func (m *RuntimeManager) inspectColmap(ctx context.Context, cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_COLMAP"))
	path := resolveColmapPath(m.binDir, m.dataDir, cfg)
	source := m.classifySource(env, cfg.Colmap, managedColmapPathFor(m.dataDir, cfg), path)
	st := ComponentStatus{Path: path, Source: source, EnvOverride: env != "", DownloadURL: colmapDownloadURL()}
	if path == "" {
		st.Source = "none"
		st.InstallHint = hostpath.InstallHint("colmap")
		if runtime.GOOS == "windows" {
			st.setDetail("be.colmap.missingWin", "可选（NVIDIA 显卡推荐）：可一键下载 COLMAP 4.2.1 CUDA 或导入本地压缩包", nil)
		} else if st.DownloadURL != "" {
			st.setDetail("be.colmap.missingDownload", "未安装：可一键下载 COLMAP 4.2.1 或通过系统包管理器安装（{hint}）", MsgArgs{"hint": st.InstallHint})
		} else if st.InstallHint != "" {
			st.setDetail("be.colmap.missingHint", "未安装：可通过系统包管理器安装（{hint}）或在设置中指定路径", MsgArgs{"hint": st.InstallHint})
		} else {
			st.setDetail("be.colmap.missingOptional", "可选：可在高级设置中指定外部 MVS / OpenMVS 目录", nil)
		}
		return st
	}
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		st.setDetail("be.common.pathMissing", "指定路径不存在：{path}", MsgArgs{"path": path})
		return st
	}
	if colmapHasCUDA(ctx, path) {
		st.Ready = true
		st.Capabilities = []string{"sfm", "cuda-patchmatch"}
		st.setDetail("be.colmap.readyCuda", "已就绪（支持 CUDA PatchMatch，零 AGPL）", nil)
		return st
	}
	st.Capabilities = []string{"sfm"}
	st.setDetail("be.colmap.noCuda", "已找到 COLMAP（无 CUDA）：可用于稀疏空三 SfM / OpenMVS；CUDA 稠密深度需 NVIDIA 显卡", nil)
	return st
}

func (m *RuntimeManager) inspectCUDA(ctx context.Context, _ RuntimeSettings, pyStatus, colmapStatus ComponentStatus) ComponentStatus {
	if !pyStatus.Ready || pyStatus.Path == "" {
		if runtime.GOOS == "darwin" {
			st := ComponentStatus{Source: "none", NotApplicable: true, Device: "metal"}
			st.setDetail("be.cuda.darwinNA", "macOS 无 CUDA：3DGS 训练使用 Brush（wgpu/Metal），gsplat CUDA 不适用", nil)
			return st
		}
		st := ComponentStatus{Source: "none"}
		st.setDetail("be.cuda.needPython", "需先配置第①步 Python 基础环境（再安装 PyTorch 与 gsplat）", nil)
		return st
	}
	st := ComponentStatus{
		Path:        pyStatus.Path,
		Source:      pyStatus.Source,
		EnvOverride: pyStatus.EnvOverride,
	}
	probe := `import json
info = {"torch": "", "cudaVer": "", "cudaAvail": False, "mps": False, "hip": "", "gpu": "", "gsplat": "", "pycolmapFusion": False}
try:
    import torch
    info["torch"] = getattr(torch, "__version__", "")
    info["cudaVer"] = getattr(torch.version, "cuda", None) or ""
    info["hip"] = getattr(torch.version, "hip", None) or ""
    info["cudaAvail"] = bool(torch.cuda.is_available())
    mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_mod is not None:
        info["mps"] = bool(mps_mod.is_available())
    if info["cudaAvail"]:
        try:
            info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
except Exception:
    pass
try:
    import gsplat
    info["gsplat"] = getattr(gsplat, "__version__", "")
except Exception:
    pass
try:
    from pycolmap import stereo_fusion, StereoFusionOptions, create_pose_prior_bundle_adjuster
    info["pycolmapFusion"] = True
except Exception:
    pass
print(json.dumps(info, ensure_ascii=False))`
	out, err := process.CommandContext(ctx, pyStatus.Path, "-I", "-c", probe).Output()
	if err != nil {
		st.setDetail("be.cuda.probeFailed", "检测 PyTorch / gsplat 环境失败，请检查 Python 运行库", nil)
		return st
	}
	var parsed struct {
		Torch          string `json:"torch"`
		CudaVer        string `json:"cudaVer"`
		CudaAvail      bool   `json:"cudaAvail"`
		MPS            bool   `json:"mps"`
		HIP            string `json:"hip"`
		GPU            string `json:"gpu"`
		Gsplat         string `json:"gsplat"`
		PycolmapFusion bool   `json:"pycolmapFusion"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		st.setDetail("be.cuda.parseFailed", "解析 PyTorch / gsplat 检测输出失败", nil)
		return st
	}
	switch {
	case parsed.CudaAvail:
		st.Device = "cuda"
	case parsed.HIP != "":
		st.Device = "rocm"
	case parsed.MPS:
		st.Device = "mps"
	}
	if parsed.HIP != "" && !parsed.CudaAvail {
		st.setDetail("be.cuda.rocm", "检测到 ROCm（HIP {hip}）；gsplat 暂未提供 ROCm 构建，请改用 Brush 引擎", MsgArgs{"hip": parsed.HIP})
		return st
	}
	if parsed.Torch == "" {
		if runtime.GOOS == "darwin" {
			st.NotApplicable = true
			st.Device = "metal"
			st.setDetail("be.cuda.darwinNA", "macOS 无 CUDA：3DGS 训练使用 Brush（wgpu/Metal），gsplat CUDA 不适用", nil)
			return st
		}
		st.setDetail("be.cuda.noTorch", "未安装 PyTorch：需安装带 CUDA 的 torch 与 gsplat，方可启用 CUDA 几何监督训练", nil)
		return st
	}
	if parsed.Gsplat == "" {
		st.setDetail("be.cuda.noGsplat", "已安装 PyTorch {torch}，缺少 gsplat 扩展", MsgArgs{"torch": parsed.Torch})
		return st
	}
	if !parsed.PycolmapFusion {
		st.setDetail("be.cuda.noFusion", "已安装 PyTorch {torch} / gsplat {gsplat}，但当前 pycolmap 不支持立体融合（需 >=4.2）", MsgArgs{"torch": parsed.Torch, "gsplat": parsed.Gsplat})
		return st
	}
	if !parsed.CudaAvail {
		if runtime.GOOS == "darwin" {
			st.NotApplicable = true
			if st.Device == "" {
				st.Device = "metal"
			}
			st.setDetail("be.cuda.darwinNA", "macOS 无 CUDA：3DGS 训练使用 Brush（wgpu/Metal），gsplat CUDA 不适用", nil)
			return st
		}
		st.setDetail("be.cuda.noGpu", "已安装 PyTorch {torch} / gsplat {gsplat}，但当前未检测到可用 CUDA GPU", MsgArgs{"torch": parsed.Torch, "gsplat": parsed.Gsplat})
		return st
	}
	st.Ready = true
	parts := []string{"PyTorch " + parsed.Torch, "gsplat " + parsed.Gsplat}
	if parsed.GPU != "" {
		parts = append(parts, parsed.GPU)
	}
	if colmapStatus.Ready {
		st.setDetail("be.cuda.ready", "{info}（CUDA 几何监督训练已就绪）", MsgArgs{"info": strings.Join(parts, " · ")})
	} else {
		st.setDetail("be.cuda.readyNeedColmap", "{info}（已就绪；需同时配置第③步 COLMAP CUDA 才可启用 CUDA 引擎）", MsgArgs{"info": strings.Join(parts, " · ")})
	}
	return st
}

func (m *RuntimeManager) inspectOpenMVS(cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_OPENMVS_BIN"))
	dir := resolveOpenMVSBin(m.binDir, m.dataDir, cfg)
	source := m.classifySource(env, cfg.OpenMVSBin, managedOpenMVSDirFor(m.dataDir, cfg), dir)
	st := ComponentStatus{Path: dir, Source: source, EnvOverride: env != "", DownloadURL: openMVSDownloadURL()}
	if dir == "" {
		st.Source = "none"
		st.InstallHint = hostpath.InstallHint("openmvs")
		st.setDetail("be.openmvs.missing", "未安装：一键按需下载外置 OpenMVS v2.4.0（AGPL-3.0 独立子进程隔离）或导入离线包", nil)
		return st
	}
	if ok, reason := hasOpenMVSMeshBinaries(dir); !ok {
		st.setDetail("be.openmvs.incomplete", "{reason}", MsgArgs{"reason": reason})
		return st
	}
	st.Ready = true
	st.setDetail("be.openmvs.ready", "已就绪（支持 GPU/CPU 稠密点云与三维图割构网）", nil)
	return st
}

func (m *RuntimeManager) inspectTexrecon(cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_TEXRECON"))
	path := resolveTexreconPath(m.binDir, m.dataDir, cfg)
	source := m.classifySource(env, cfg.Texrecon, managedTexreconPathFor(m.dataDir, cfg), path)
	st := ComponentStatus{Path: path, Source: source, EnvOverride: env != ""}
	if path == "" {
		st.Source = "none"
		st.InstallHint = hostpath.InstallHint("texrecon")
		st.setDetail("be.texrecon.missing", "未安装（可选 · BSD-3）：缺失时自动回退至 OpenMVS TextureMesh；也可编译或导入 texrecon 工具包", nil)
		return st
	}
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		st.setDetail("be.common.pathMissing", "指定路径不存在：{path}", MsgArgs{"path": path})
		return st
	}
	st.Ready = true
	st.setDetail("be.texrecon.ready", "已就绪（BSD-3 · GMI 梯度优先多图集原片贴图）", nil)
	return st
}

func (m *RuntimeManager) inspectFFmpeg() ComponentStatus {
	m.mu.Lock()
	ffPath := m.ffmpegPath
	ffSource := m.ffmpegSource
	m.mu.Unlock()
	if ffPath == "" {
		if sys := hostpath.Find("ffmpeg"); sys != "" {
			ffPath = sys
			ffSource = "system"
		}
	}
	st := ComponentStatus{
		Path:        ffPath,
		Source:      ffSource,
		EnvOverride: ffSource == "env",
	}
	if ffPath == "" {
		st.Source = "none"
		st.InstallHint = hostpath.InstallHint("ffmpeg")
		if st.InstallHint != "" {
			st.setDetail("be.ffmpeg.missingHint", "未安装：视频抽帧与 MP4 直通建模需要 FFmpeg（{hint}）", MsgArgs{"hint": st.InstallHint})
		} else {
			st.setDetail("be.ffmpeg.missing", "未安装：视频抽帧与 MP4 直通建模需要 FFmpeg", nil)
		}
		return st
	}
	if info, err := os.Stat(ffPath); err != nil || !info.Mode().IsRegular() {
		if st.Source == "" {
			st.Source = "none"
		}
		st.setDetail("be.common.pathMissing", "指定路径不存在：{path}", MsgArgs{"path": ffPath})
		return st
	}
	if st.Source == "" {
		st.Source = "system"
	}
	st.Ready = true
	st.setDetail("be.ffmpeg.ready", "已就绪（视频智能抽帧与 MP4 直通建模）", nil)
	return st
}

func (m *RuntimeManager) inspectMeshPolish(cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_MESH_POLISH"))
	path := resolveMeshPolishPath(m.binDir, m.dataDir, cfg)
	st := ComponentStatus{Path: path, EnvOverride: env != ""}
	if path == "" {
		st.Source = "none"
		st.setDetail("be.polish.missing", "未找到双边法向墙面平直滤波工具（可选）", nil)
		return st
	}
	effDir := EffectiveRuntimeDir(m.dataDir, cfg)
	switch {
	case env != "":
		st.Source = "env"
	case effDir != "" && isPathWithinDir(path, effDir):
		st.Source = "managed"
	default:
		st.Source = "bundled"
	}
	st.Ready = true
	st.setDetail("be.polish.ready", "已内置就绪（双边法向平直滤波）", nil)
	return st
}

func (m *RuntimeManager) inspectOrbit(cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_ORBIT_LIBRARY"))
	path := resolveOrbitLibrary(m.binDir, m.dataDir, cfg)
	st := ComponentStatus{Path: path, EnvOverride: env != ""}
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		st.Path = ""
		st.Source = "none"
		st.setDetail("be.orbit.missing", "未找到环绕可见性动态库（orbit_visibility）", nil)
		return st
	}
	effDir := EffectiveRuntimeDir(m.dataDir, cfg)
	defDir := RuntimeDir(m.dataDir)
	switch {
	case env != "":
		st.Source = "env"
	case cfg.OrbitLibrary != "":
		st.Source = "settings"
	case (effDir != "" && isPathWithinDir(path, effDir)) || (defDir != "" && isPathWithinDir(path, defDir)):
		st.Source = "managed"
	default:
		st.Source = "bundled"
	}
	st.Ready = true
	st.setDetail("be.orbit.ready", "已内置就绪", nil)
	return st
}

func (m *RuntimeManager) inspectSemantic(ctx context.Context, cfg RuntimeSettings) ComponentStatus {
	env := strings.TrimSpace(os.Getenv("JINGGOU_SEMANTIC_BIN"))
	if env == "" {
		env = strings.TrimSpace(os.Getenv("UAV_SEMANTIC_BIN"))
	}
	if env == "" {
		env = strings.TrimSpace(os.Getenv("JINGGOU_SEMANTIC_PYTHON"))
	}
	rt, err := DiscoverSemantic(ctx, m.binDir, m.dataDir, &cfg)
	if err != nil {
		path := rt.NativeBin
		if path == "" {
			path = rt.Python
		}
		st := ComponentStatus{Path: path, Source: "none", EnvOverride: env != "", ModelsDir: rt.ModelsDir}
		if path != "" {
			st.Source = "bundled"
		}
		msg := err.Error()
		switch {
		case strings.Contains(msg, "尚未导出静态 2D 模型"):
			st.setDetail("be.semantic.nativeMissingModels", msg, nil)
		case strings.Contains(msg, "未找到 semantic"):
			st.setDetail("be.semantic.missingEngine", msg, nil)
		case strings.Contains(msg, "未配置语义分割"):
			st.setDetail("be.semantic.missingEnv", msg, nil)
		default:
			st.setDetail("be.semantic.detail", "{detail}", MsgArgs{"detail": msg})
		}
		return st
	}
	if rt.IsNative {
		src := "native"
		if strings.TrimSpace(os.Getenv("JINGGOU_SEMANTIC_BIN")) != "" || strings.TrimSpace(os.Getenv("UAV_SEMANTIC_BIN")) != "" {
			src = "env"
		}
		st := ComponentStatus{
			Ready:       true,
			Path:        filepath.Clean(rt.NativeBin),
			Source:      src,
			EnvOverride: env != "",
			Device:      rt.Device,
			Models:      rt.Models,
			ModelsDir:   rt.ModelsDir,
			ModelsReady: len(rt.Models) >= 2,
		}
		st.setDetail("be.semantic.detail", "{detail}", MsgArgs{"detail": rt.Detail})
		return st
	}
	path := rt.Python
	source := componentSource(env, cfg.SemanticPython, managedSemanticPythonPathIn(EffectiveRuntimeDir(m.dataDir, cfg)), path)
	if source == "bundled" && strings.Contains(filepath.ToSlash(path), ".agent/venv-semantic") {
		source = "workspace"
	}
	st := ComponentStatus{
		Ready:       true,
		Path:        filepath.Clean(path),
		Source:      source,
		EnvOverride: env != "",
		Device:      rt.Device,
		Models:      rt.Models,
		ModelsDir:   rt.ModelsDir,
		ModelsReady: len(rt.Models) >= 3,
	}
	st.setDetail("be.semantic.detail", "{detail}", MsgArgs{"detail": rt.Detail})
	return st
}

func componentSource(env, setting, managed, resolved string) string {
	switch {
	case env != "":
		return "env"
	case setting != "" && filepath.Clean(setting) == filepath.Clean(resolved):
		return "settings"
	case managed != "" && filepath.Clean(managed) == filepath.Clean(resolved):
		return "managed"
	case resolved != "":
		return "bundled"
	default:
		return "none"
	}
}

func (m *RuntimeManager) classifySource(env, setting, managed, resolved string) string {
	if resolved == "" {
		return "none"
	}
	if env != "" {
		return "env"
	}
	if setting != "" && sameCleanPath(setting, resolved) {
		return "settings"
	}
	if managed != "" && (sameCleanPath(managed, resolved) || isPathWithinDir(resolved, filepath.Dir(managed))) {
		return "managed"
	}
	if m.binDir != "" && isPathWithinDir(resolved, m.binDir) {
		return "bundled"
	}
	return "system"
}

func brushDownloadURL() string {
	return componentDownloadURL("brush")
}

func colmapDownloadURL() string {
	return componentDownloadURL("colmap")
}

func openMVSDownloadURL() string {
	return componentDownloadURL("openmvs")
}

func uvDownloadURL() string {
	return componentDownloadURL("uv")
}

// StartInstall validates and starts a modular install/import job in the background.
func (m *RuntimeManager) StartInstall(req InstallRequest) (InstallTaskStatus, error) {
	if m.dataDir == "" {
		return InstallTaskStatus{}, codedErr("be.install.noDataDir", "未配置数据目录，无法安装外部组件", nil, nil)
	}
	req.Component = strings.TrimSpace(req.Component)
	req.Mode = strings.TrimSpace(req.Mode)
	req.Path = strings.TrimSpace(req.Path)
	req.SystemPython = strings.TrimSpace(req.SystemPython)
	req.PipIndexURL = strings.TrimSpace(req.PipIndexURL)
	req.CustomURL = strings.TrimSpace(req.CustomURL)

	switch req.Component {
	case "python", "brush", "colmap", "openmvs", "texrecon", "cuda", "semantic", "bundle":
	default:
		return InstallTaskStatus{}, codedErr("be.install.badComponent", "不支持的组件类型：{component}", MsgArgs{"component": req.Component}, nil)
	}
	if req.Mode == "" {
		return InstallTaskStatus{}, codedErr("be.install.noMode", "请指定安装或导入方式", nil, nil)
	}

	m.mu.Lock()
	if m.task.Active {
		m.mu.Unlock()
		return InstallTaskStatus{}, codedErr("be.install.busy", "已有组件正在安装，请等待完成或先取消", nil, nil)
	}
	ctx, cancel := context.WithCancel(context.Background())
	m.cancelFn = cancel
	m.task = InstallTaskStatus{
		Active:     true,
		Component:  req.Component,
		Mode:       req.Mode,
		Stage:      "starting",
		Message:    "正在准备…",
		MessageKey: "be.task.starting",
	}
	snapshot := m.snapshotTaskLocked()
	m.mu.Unlock()

	go m.runInstall(ctx, req)
	return snapshot, nil
}

func (m *RuntimeManager) runInstall(ctx context.Context, req InstallRequest) {
	var err error
	defer func() {
		m.mu.Lock()
		if m.cancelFn != nil {
			m.cancelFn()
			m.cancelFn = nil
		}
		m.task.Active = false
		m.task.Done = err == nil
		if err != nil {
			if errors.Is(err, context.Canceled) {
				m.task.Stage = "canceled"
				m.task.Error = "已取消安装"
				m.task.ErrorKey = "be.task.canceled"
				m.task.Message = "已取消"
				m.task.MessageKey = "be.task.canceledShort"
			} else {
				m.task.Stage = "failed"
				m.task.Error = err.Error()
				if key, args, ok := ExtractCodedError(err); ok {
					m.task.ErrorKey = key
					m.task.ErrorArgs = cloneArgs(args)
				} else {
					m.task.ErrorKey = ""
					m.task.ErrorArgs = nil
				}
				m.task.Message = "安装失败"
				m.task.MessageKey = "be.task.failed"
			}
		} else {
			m.task.Stage = "done"
			m.task.Percent = 100
			m.task.Error = ""
			m.task.ErrorKey = ""
			m.task.ErrorArgs = nil
		}
		m.mu.Unlock()
		if m.onReload != nil {
			m.onReload()
		}
	}()

	switch req.Component {
	case "python":
		err = m.installPython(ctx, req)
	case "brush":
		err = m.installBrush(ctx, req)
	case "colmap":
		err = m.installColmap(ctx, req)
	case "openmvs":
		err = m.installOpenMVS(ctx, req)
	case "texrecon":
		err = m.installTexrecon(ctx, req)
	case "cuda":
		err = m.installCUDA(ctx, req)
	case "semantic":
		err = m.installSemantic(ctx, req)
	case "bundle":
		err = m.installBundle(ctx, req)
	}
}

func (m *RuntimeManager) setStage(stage, msg string, percent int) {
	m.mu.Lock()
	m.task.Stage = stage
	m.task.Message = msg
	m.task.MessageKey = ""
	m.task.MessageArgs = nil
	if percent >= 0 {
		m.task.Percent = percent
	}
	m.mu.Unlock()
}

func (m *RuntimeManager) setDownloadProgress(downloaded, total int64) {
	m.mu.Lock()
	m.task.DownloadedBytes = downloaded
	m.task.TotalBytes = total
	if total > 0 {
		pct := int(downloaded * 100 / total)
		if pct > 100 {
			pct = 100
		}
		m.task.Percent = pct
	}
	m.mu.Unlock()
}

func (m *RuntimeManager) appendLog(line string) {
	line = strings.TrimSpace(line)
	if line == "" {
		return
	}
	m.mu.Lock()
	m.task.Logs = append(m.task.Logs, line)
	if len(m.task.Logs) > maxInstallerLogLines {
		m.task.Logs = append([]string(nil), m.task.Logs[len(m.task.Logs)-maxInstallerLogLines:]...)
	}
	m.mu.Unlock()
}

func (m *RuntimeManager) snapshotTask() InstallTaskStatus {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.snapshotTaskLocked()
}

func (m *RuntimeManager) snapshotTaskLocked() InstallTaskStatus {
	cp := m.task
	if len(m.task.Logs) > 0 {
		cp.Logs = append([]string(nil), m.task.Logs...)
	}
	return cp
}

func (m *RuntimeManager) installPython(ctx context.Context, req InstallRequest) error {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0700); err != nil {
		return err
	}
	toolEnv := runtimeToolEnv(runtimeRoot)
	pipIndex := req.PipIndexURL
	if pipIndex == "" {
		pipIndex = cfg.PipIndexURL
	}
	reqFile := filepath.Join(runtimeRoot, "requirements.txt")
	if err := os.WriteFile(reqFile, []byte(requirementsText), 0600); err != nil {
		return err
	}

	switch req.Mode {
	case "system-python":
		hostPy := req.SystemPython
		if hostPy == "" {
			found := detectSystemPythons(ctx)
			if len(found) == 0 {
				return errors.New("未检测到本机 Python，请改用「下载便携 Python」或手动选择已有 python 路径")
			}
			hostPy = found[0].Path
		}
		venvDir := filepath.Join(runtimeRoot, "venv")
		venvPy := managedPythonPathFor(m.dataDir, cfg)
		m.setStage("venv", "正在使用本机 Python 创建独立虚拟环境…", 10)
		m.appendLog("使用本机 Python：" + hostPy)
		if _, err := os.Stat(venvPy); err != nil {
			if err := m.runLoggedWithEnv(ctx, toolEnv, hostPy, "-m", "venv", venvDir); err != nil {
				return fmt.Errorf("创建虚拟环境失败：%w", err)
			}
		} else {
			m.appendLog("复用已有虚拟环境：" + venvDir)
		}
		m.setStage("pip", "正在安装照片建模依赖（numpy / pycolmap / opencv 等）…", 35)
		args := []string{"-m", "pip", "install", "--disable-pip-version-check", "-r", reqFile}
		if pipIndex != "" {
			args = append(args, "-i", pipIndex)
		}
		if err := m.runLoggedWithEnv(ctx, toolEnv, venvPy, args...); err != nil {
			return fmt.Errorf("安装 Python 依赖失败：%w", err)
		}
		cfg.Python = venvPy
		cfg.PipIndexURL = pipIndex
		if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
			return err
		}
		m.setStage("verify", "正在校验 Python 环境…", 95)
		if st := m.inspectPython(ctx, cfg); !st.Ready {
			return errors.New("依赖安装完成但校验未通过：" + st.Detail)
		}
		m.setStage("done", "Python 环境与依赖已就绪", 100)
		return nil

	case "portable-python":
		uvURL := req.CustomURL
		if uvURL == "" {
			uvURL = uvDownloadURL()
		}
		if uvURL == "" {
			return errors.New("当前平台暂不支持自动下载便携 Python，请使用本机 Python 或手动指定路径")
		}
		toolsDir := filepath.Join(runtimeRoot, "tools")
		if err := os.MkdirAll(toolsDir, 0700); err != nil {
			return err
		}
		uvBin := filepath.Join(toolsDir, exeName("uv"))
		if _, err := os.Stat(uvBin); err != nil {
			m.setStage("download", "正在下载便携 Python 管理器 (uv)…", 5)
			tmpArchive := filepath.Join(toolsDir, "uv-download"+archiveExt(uvURL))
			defer os.Remove(tmpArchive)
			if err := m.downloadWithMirrors(ctx, uvURL, tmpArchive); err != nil {
				return fmt.Errorf("下载 uv 失败：%w", err)
			}
			m.setStage("extract", "正在解压 uv…", 20)
			stageDir := filepath.Join(toolsDir, "uv-extract")
			_ = os.RemoveAll(stageDir)
			defer os.RemoveAll(stageDir)
			if err := extractArchive(ctx, tmpArchive, stageDir); err != nil {
				return fmt.Errorf("解压 uv 失败：%w", err)
			}
			foundUV, err := findFileByName(stageDir, exeName("uv"))
			if err != nil {
				return err
			}
			if err := copyFile(foundUV, uvBin, 0755); err != nil {
				return err
			}
		}
		venvDir := filepath.Join(runtimeRoot, "venv")
		venvPy := managedPythonPathFor(m.dataDir, cfg)
		m.setStage("venv", "正在自动下载 Python 3.10 并创建虚拟环境…", 30)
		if err := m.runLoggedWithEnv(ctx, toolEnv, uvBin, "venv", "--python", "3.10", "--seed", "--clear", venvDir); err != nil {
			return fmt.Errorf("创建便携 Python 环境失败：%w", err)
		}
		m.setStage("pip", "正在安装照片建模依赖…", 55)
		args := []string{"pip", "install", "--python", venvPy, "-r", reqFile}
		if pipIndex != "" {
			args = append(args, "--default-index", pipIndex)
		}
		if err := m.runLoggedWithEnv(ctx, toolEnv, uvBin, args...); err != nil {
			return fmt.Errorf("安装 Python 依赖失败：%w", err)
		}
		cfg.Python = venvPy
		cfg.PipIndexURL = pipIndex
		if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
			return err
		}
		m.setStage("verify", "正在校验 Python 环境…", 95)
		if st := m.inspectPython(ctx, cfg); !st.Ready {
			return errors.New("便携 Python 安装完成但校验未通过：" + st.Detail)
		}
		m.setStage("done", "便携 Python 与依赖已就绪", 100)
		return nil

	case "use-existing":
		if req.Path == "" {
			return errors.New("请指定已有的 Python 可执行文件路径")
		}
		info, err := os.Stat(req.Path)
		if err != nil || !info.Mode().IsRegular() {
			return errors.New("指定的 Python 文件不存在：" + req.Path)
		}
		if req.InstallDeps {
			m.setStage("pip", "正在向所选 Python 安装缺失依赖…", 35)
			args := []string{"-m", "pip", "install", "--disable-pip-version-check", "-r", reqFile}
			if pipIndex != "" {
				args = append(args, "-i", pipIndex)
			}
			if err := m.runLoggedWithEnv(ctx, toolEnv, req.Path, args...); err != nil {
				return fmt.Errorf("安装依赖失败：%w", err)
			}
		}
		cfg.Python = req.Path
		if pipIndex != "" {
			cfg.PipIndexURL = pipIndex
		}
		if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
			return err
		}
		if st := m.inspectPython(ctx, cfg); !st.Ready {
			return errors.New("所选 Python 缺少依赖：" + st.Detail)
		}
		m.setStage("done", "已关联本机 Python 环境", 100)
		return nil

	case "import-archive":
		if req.Path == "" {
			return errors.New("请选择 Python 离线压缩包")
		}
		m.setStage("extract", "正在导入 Python 离线环境…", 20)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-py-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, req.Path, stageDir); err != nil {
			return fmt.Errorf("解压失败：%w", err)
		}
		venvDir := filepath.Join(runtimeRoot, "venv")
		pyPath, err := relocatePythonEnv(stageDir, venvDir)
		if err != nil {
			return err
		}
		cfg.Python = pyPath
		if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
			return err
		}
		m.setStage("verify", "正在校验导入的 Python 环境…", 90)
		if st := m.inspectPython(ctx, cfg); !st.Ready {
			return errors.New("导入完成但校验未通过：" + st.Detail)
		}
		m.setStage("done", "已导入离线 Python 环境", 100)
		return nil

	default:
		return errors.New("不支持的 Python 安装方式：" + req.Mode)
	}
}

func (m *RuntimeManager) installBrush(ctx context.Context, req InstallRequest) error {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	brushDir := filepath.Join(runtimeRoot, "brush")
	if err := os.MkdirAll(brushDir, 0700); err != nil {
		return err
	}
	targetExe := managedBrushPathFor(m.dataDir, cfg)

	switch req.Mode {
	case "download":
		dlURL := req.CustomURL
		if dlURL == "" {
			dlURL = brushDownloadURL()
		}
		if dlURL == "" {
			hint := hostpath.InstallHint("brush")
			if hint != "" {
				return codedErr("be.install.brushNoUrlHint", "当前平台暂不支持自动下载 Brush，请手动导入（参考 {hint}）", MsgArgs{"hint": hint}, nil)
			}
			return codedErr("be.install.brushNoUrl", "当前平台暂不支持自动下载 Brush，请手动导入", nil, nil)
		}
		m.setStage("download", "正在下载 Brush 0.3.0…", 5)
		tmpArchive := filepath.Join(runtimeRoot, "brush-download"+archiveExt(dlURL))
		defer os.Remove(tmpArchive)
		if err := m.downloadWithMirrors(ctx, dlURL, tmpArchive); err != nil {
			return fmt.Errorf("下载 Brush 失败：%w", err)
		}
		m.setStage("extract", "正在解压 Brush…", 80)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-brush-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, tmpArchive, stageDir); err != nil {
			return fmt.Errorf("解压 Brush 失败：%w", err)
		}
		found, err := findBrushBinary(stageDir)
		if err != nil {
			return err
		}
		if err := copyFile(found, targetExe, 0755); err != nil {
			return err
		}
		cfg.Brush = targetExe

	case "import-file", "import-archive":
		if req.Path == "" {
			return errors.New("请选择 Brush 可执行文件或压缩包")
		}
		if isArchivePath(req.Path) {
			m.setStage("extract", "正在解压本地 Brush 压缩包…", 30)
			stageDir, err := os.MkdirTemp(runtimeRoot, ".import-brush-*")
			if err != nil {
				return err
			}
			defer os.RemoveAll(stageDir)
			if err := extractArchive(ctx, req.Path, stageDir); err != nil {
				return fmt.Errorf("解压 Brush 压缩包失败：%w", err)
			}
			found, err := findBrushBinary(stageDir)
			if err != nil {
				return err
			}
			if err := copyFile(found, targetExe, 0755); err != nil {
				return err
			}
			cfg.Brush = targetExe
		} else {
			m.setStage("copy", "正在导入本地 Brush 可执行文件…", 50)
			if err := copyFile(req.Path, targetExe, 0755); err != nil {
				return fmt.Errorf("复制 Brush 失败：%w", err)
			}
			cfg.Brush = targetExe
		}

	case "use-existing":
		if req.Path == "" {
			return errors.New("请指定已有 Brush 可执行文件路径")
		}
		cfg.Brush = req.Path

	default:
		return errors.New("不支持的 Brush 安装方式：" + req.Mode)
	}

	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return err
	}
	m.setStage("verify", "正在校验 Brush…", 95)
	if st := m.inspectBrush(ctx, cfg); !st.Ready {
		return errors.New("Brush 校验未通过：" + st.Detail)
	}
	m.setStage("done", "Brush 已就绪", 100)
	return nil
}

func (m *RuntimeManager) installColmap(ctx context.Context, req InstallRequest) error {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0700); err != nil {
		return err
	}
	colmapDir := filepath.Join(runtimeRoot, "colmap")

	switch req.Mode {
	case "download":
		dlURL := req.CustomURL
		if dlURL == "" {
			dlURL = colmapDownloadURL()
		}
		if dlURL == "" {
			hint := hostpath.InstallHint("colmap")
			if hint != "" {
				return codedErr("be.install.colmapNoUrlHint", "当前平台暂不支持自动下载 COLMAP，请运行 {hint} 或手动导入", MsgArgs{"hint": hint}, nil)
			}
			return codedErr("be.install.colmapNoUrl", "当前平台暂不支持自动下载 COLMAP，请手动导入", nil, nil)
		}
		m.setStage("download", "正在下载 COLMAP 4.2.1…", 5)
		tmpArchive := filepath.Join(runtimeRoot, "colmap-download"+archiveExt(dlURL))
		defer os.Remove(tmpArchive)
		if err := m.downloadWithMirrors(ctx, dlURL, tmpArchive); err != nil {
			return fmt.Errorf("下载 COLMAP 失败：%w", err)
		}
		m.setStage("extract", "正在解压 COLMAP（含 CUDA 运行库与插件）…", 80)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-colmap-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, tmpArchive, stageDir); err != nil {
			return fmt.Errorf("解压 COLMAP 失败：%w", err)
		}
		exePath, err := relocateColmapDir(stageDir, colmapDir)
		if err != nil {
			return err
		}
		cfg.Colmap = exePath

	case "import-archive":
		if req.Path == "" {
			return errors.New("请选择 COLMAP 离线压缩包")
		}
		m.setStage("extract", "正在解压本地 COLMAP 压缩包…", 25)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-colmap-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, req.Path, stageDir); err != nil {
			return fmt.Errorf("解压 COLMAP 压缩包失败：%w", err)
		}
		exePath, err := relocateColmapDir(stageDir, colmapDir)
		if err != nil {
			return err
		}
		cfg.Colmap = exePath

	case "use-existing":
		if req.Path == "" {
			return errors.New("请指定 COLMAP 可执行文件或解压目录")
		}
		exePath := req.Path
		if info, err := os.Stat(exePath); err == nil && info.IsDir() {
			found, ferr := findFileByName(exePath, exeName("colmap"))
			if ferr != nil {
				return errors.New("所选目录中未找到 " + exeName("colmap"))
			}
			exePath = found
		}
		cfg.Colmap = exePath

	default:
		return errors.New("不支持的 COLMAP 安装方式：" + req.Mode)
	}

	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return err
	}
	m.setStage("verify", "正在校验 COLMAP…", 95)
	st := m.inspectColmap(ctx, cfg)
	hasSFM := false
	for _, capName := range st.Capabilities {
		if capName == "sfm" {
			hasSFM = true
			break
		}
	}
	if runtime.GOOS == "darwin" {
		if !hasSFM {
			return errors.New("COLMAP 校验未通过：" + st.Detail)
		}
		m.setStage("done", "COLMAP 已就绪（CPU/Metal，无 CUDA）", 100)
		return nil
	}
	if !st.Ready {
		return errors.New("COLMAP 校验未通过：" + st.Detail)
	}
	m.setStage("done", "COLMAP CUDA 已就绪", 100)
	return nil
}

func (m *RuntimeManager) installOpenMVS(ctx context.Context, req InstallRequest) error {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0700); err != nil {
		return err
	}
	openmvsDir := filepath.Join(runtimeRoot, "openmvs")

	switch req.Mode {
	case "download":
		dlURL := req.CustomURL
		if dlURL == "" {
			dlURL = openMVSDownloadURL()
		}
		if dlURL == "" {
			hint := hostpath.InstallHint("openmvs")
			if hint != "" {
				return codedErr("be.install.openmvsNoUrlHint", "当前平台暂不支持自动下载 OpenMVS，请手动导入或参考 {hint}", MsgArgs{"hint": hint}, nil)
			}
			return codedErr("be.install.openmvsNoUrl", "当前平台暂不支持自动下载 OpenMVS，请手动导入压缩包或指定已有目录", nil, nil)
		}
		if runtime.GOOS == "windows" && strings.HasSuffix(strings.ToLower(dlURL), ".7z") && find7zExtractor() == "" {
			m.appendLog("未检测到 7-Zip/tar 7z 解压工具，自动切换为官方 ZIP 安装包")
			dlURL = defaultOpenMVSWinZipURL
		}
		m.setStage("download", "正在按需下载外置 OpenMVS v2.4.0（AGPL-3.0 独立子进程）…", 5)
		tmpArchive := filepath.Join(runtimeRoot, "openmvs-download"+archiveExt(dlURL))
		defer os.Remove(tmpArchive)
		if err := m.downloadWithMirrors(ctx, dlURL, tmpArchive); err != nil {
			return fmt.Errorf("下载 OpenMVS 失败：%w", err)
		}
		m.setStage("extract", "正在解压 OpenMVS…", 80)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-openmvs-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, tmpArchive, stageDir); err != nil {
			if runtime.GOOS == "windows" && dlURL == defaultOpenMVSWinCUDAURL {
				m.appendLog("7z 解压失败，自动改用官方 ZIP 备用包：" + err.Error())
				zipArchive := filepath.Join(runtimeRoot, "openmvs-download.zip")
				defer os.Remove(zipArchive)
				if derr := m.downloadWithMirrors(ctx, defaultOpenMVSWinZipURL, zipArchive); derr != nil {
					return fmt.Errorf("下载 OpenMVS ZIP 备用包失败：%w", derr)
				}
				_ = os.RemoveAll(stageDir)
				if err2 := extractArchive(ctx, zipArchive, stageDir); err2 != nil {
					return fmt.Errorf("解压 OpenMVS 失败：%w", err2)
				}
			} else {
				return fmt.Errorf("解压 OpenMVS 失败：%w", err)
			}
		}
		dirPath, err := relocateOpenMVSDir(stageDir, openmvsDir)
		if err != nil {
			return err
		}
		cfg.OpenMVSBin = dirPath

	case "import-archive":
		if req.Path == "" {
			return errors.New("请选择 OpenMVS 离线压缩包（.7z / .zip）")
		}
		m.setStage("extract", "正在解压本地 OpenMVS 压缩包…", 25)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-openmvs-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, req.Path, stageDir); err != nil {
			return fmt.Errorf("解压 OpenMVS 压缩包失败：%w", err)
		}
		dirPath, err := relocateOpenMVSDir(stageDir, openmvsDir)
		if err != nil {
			return err
		}
		cfg.OpenMVSBin = dirPath

	case "use-existing":
		if req.Path == "" {
			return errors.New("请指定 OpenMVS 可执行文件所在目录")
		}
		dirPath := req.Path
		if info, err := os.Stat(dirPath); err == nil && !info.IsDir() {
			dirPath = filepath.Dir(dirPath)
		}
		cfg.OpenMVSBin = dirPath

	default:
		return errors.New("不支持的 OpenMVS 安装方式：" + req.Mode)
	}

	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return err
	}
	m.setStage("verify", "正在校验 OpenMVS 构网组件…", 95)
	if st := m.inspectOpenMVS(cfg); !st.Ready {
		return errors.New("OpenMVS 校验未通过：" + st.Detail)
	}
	m.setStage("done", "OpenMVS v2.4.0 已就绪", 100)
	return nil
}

func (m *RuntimeManager) installTexrecon(ctx context.Context, req InstallRequest) error {
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0700); err != nil {
		return err
	}
	texDir := filepath.Join(runtimeRoot, "texrecon")

	switch req.Mode {
	case "download":
		if req.CustomURL == "" {
			return errors.New("请提供 texrecon 压缩包下载地址，或改用「导入压缩包 / 指定路径」")
		}
		m.setStage("download", "正在下载 texrecon 工具包…", 10)
		tmpArchive := filepath.Join(runtimeRoot, "texrecon-download"+archiveExt(req.CustomURL))
		defer os.Remove(tmpArchive)
		if err := m.downloadWithMirrors(ctx, req.CustomURL, tmpArchive); err != nil {
			return fmt.Errorf("下载 texrecon 失败：%w", err)
		}
		m.setStage("extract", "正在解压 texrecon…", 75)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-texrecon-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, tmpArchive, stageDir); err != nil {
			return fmt.Errorf("解压 texrecon 失败：%w", err)
		}
		exePath, err := relocateTexreconDir(stageDir, texDir)
		if err != nil {
			return err
		}
		cfg.Texrecon = exePath

	case "import-archive":
		if req.Path == "" {
			return errors.New("请选择 texrecon 离线压缩包（.zip）")
		}
		m.setStage("extract", "正在解压 texrecon 压缩包…", 30)
		stageDir, err := os.MkdirTemp(runtimeRoot, ".import-texrecon-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(stageDir)
		if err := extractArchive(ctx, req.Path, stageDir); err != nil {
			return fmt.Errorf("解压 texrecon 失败：%w", err)
		}
		exePath, err := relocateTexreconDir(stageDir, texDir)
		if err != nil {
			return err
		}
		cfg.Texrecon = exePath

	case "import-file":
		if req.Path == "" {
			return errors.New("请选择 texrecon 可执行文件")
		}
		if isArchivePath(req.Path) {
			req.Mode = "import-archive"
			return m.installTexrecon(ctx, req)
		}
		target := filepath.Join(texDir, exeName("texrecon"))
		if err := copyFile(req.Path, target, 0755); err != nil {
			return fmt.Errorf("复制 texrecon 失败：%w", err)
		}
		cfg.Texrecon = target

	case "use-existing":
		if req.Path == "" {
			return errors.New("请指定已有 texrecon 可执行文件或目录")
		}
		exePath := req.Path
		if info, err := os.Stat(exePath); err == nil && info.IsDir() {
			found, ferr := findFileByName(exePath, exeName("texrecon"))
			if ferr != nil {
				return errors.New("所选目录中未找到 " + exeName("texrecon"))
			}
			exePath = found
		}
		cfg.Texrecon = exePath

	default:
		return errors.New("不支持的 texrecon 安装方式：" + req.Mode)
	}

	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return err
	}
	m.setStage("verify", "正在校验 texrecon…", 95)
	if st := m.inspectTexrecon(cfg); !st.Ready {
		return errors.New("texrecon 校验未通过：" + st.Detail)
	}
	m.setStage("done", "texrecon 贴图器已就绪", 100)
	return nil
}

func (m *RuntimeManager) installCUDA(ctx context.Context, req InstallRequest) error {
	if runtime.GOOS == "darwin" {
		return codedErr("be.install.cudaDarwin", "macOS 无 CUDA：请改用 Brush（wgpu/Metal）引擎进行 3DGS 训练", nil, nil)
	}
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0700); err != nil {
		return err
	}
	pyStatus := m.inspectPython(ctx, cfg)
	if !pyStatus.Ready || pyStatus.Path == "" {
		return errors.New("请先完成第①步 Python 基础环境配置，再安装 PyTorch + gsplat")
	}
	pipIndex := req.PipIndexURL
	if pipIndex == "" {
		pipIndex = cfg.PipIndexURL
	}
	if pipIndex == "" {
		pipIndex = DefaultPipIndexURL
	}
	toolEnv := runtimeToolEnv(runtimeRoot)
	uvBin := filepath.Join(runtimeRoot, "tools", exeName("uv"))
	_, uvErr := os.Stat(uvBin)
	useUV := uvErr == nil

	runInstallCmd := func(pkgArgs ...string) error {
		if useUV {
			args := append([]string{"pip", "install", "--python", pyStatus.Path, "--only-binary=:all:"}, pkgArgs...)
			if pipIndex != "" {
				args = append(args, "--default-index", pipIndex)
			}
			return m.runLoggedWithEnv(ctx, toolEnv, uvBin, args...)
		}
		args := append([]string{"-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:"}, pkgArgs...)
		if pipIndex != "" {
			args = append(args, "-i", pipIndex)
		}
		return m.runLoggedWithEnv(ctx, toolEnv, pyStatus.Path, args...)
	}

	switch req.Mode {
	case "install", "download":
		m.setStage("pip", "正在安装 PyTorch (CUDA) 与 gsplat 训练依赖…", 20)
		cudaIndex := strings.TrimSpace(req.CustomURL)
		if cudaIndex == "" && (runtime.GOOS == "windows" || (runtime.GOOS == "linux" && hostpath.Find("nvidia-smi") != "")) {
			cudaIndex = "https://download.pytorch.org/whl/cu124"
		}
		args := []string{"torch", "gsplat", "pycolmap>=4.2,<5", "packaging", "setuptools"}
		if cudaIndex != "" {
			args = append(args, "--extra-index-url", cudaIndex)
		}
		if err := runInstallCmd(args...); err != nil {
			return fmt.Errorf("安装 PyTorch / gsplat 失败（可改用「导入离线 wheel 包」）：%w", err)
		}
	case "import-file", "import-archive", "import-wheels":
		if req.Path == "" {
			return errors.New("请选择 .whl 文件或包含 wheel 的 .zip 压缩包")
		}
		if isArchivePath(req.Path) {
			m.setStage("extract", "正在解压离线 wheel 压缩包…", 20)
			stageDir, err := os.MkdirTemp(runtimeRoot, ".import-cuda-*")
			if err != nil {
				return err
			}
			defer os.RemoveAll(stageDir)
			if err := extractArchive(ctx, req.Path, stageDir); err != nil {
				return fmt.Errorf("解压离线包失败：%w", err)
			}
			wheels, err := findFilesByExt(stageDir, ".whl")
			if err != nil {
				return err
			}
			if len(wheels) == 0 {
				return errors.New("压缩包中未找到 .whl 文件")
			}
			m.setStage("pip", fmt.Sprintf("正在安装 %d 个离线 wheel 包…", len(wheels)), 50)
			args := append([]string{"--find-links", stageDir}, wheels...)
			if err := runInstallCmd(args...); err != nil {
				return fmt.Errorf("安装离线 wheel 失败：%w", err)
			}
		} else if strings.EqualFold(filepath.Ext(req.Path), ".whl") {
			m.setStage("pip", "正在安装离线 wheel 包…", 45)
			args := []string{"--find-links", filepath.Dir(req.Path), req.Path}
			if err := runInstallCmd(args...); err != nil {
				return fmt.Errorf("安装离线 wheel 失败：%w", err)
			}
		} else {
			return errors.New("仅支持 .whl 文件或 .zip/.tar.gz/.tgz/.tar.xz 离线压缩包")
		}
	default:
		return errors.New("不支持的 CUDA 训练环境安装方式：" + req.Mode)
	}

	m.setStage("verify", "正在校验 PyTorch / gsplat / CUDA 环境…", 92)
	colmapStatus := m.inspectColmap(ctx, cfg)
	if st := m.inspectCUDA(ctx, cfg, pyStatus, colmapStatus); !st.Ready {
		return errors.New("安装完成但 CUDA 校验未通过：" + st.Detail)
	}
	m.setStage("done", "PyTorch + gsplat CUDA 训练环境已就绪", 100)
	return nil
}

// installBundle inspects an offline archive and installs whichever components
// (venv, brush, colmap, orbit_visibility, openmvs) are contained inside it.
func (m *RuntimeManager) installBundle(ctx context.Context, req InstallRequest) error {
	if req.Path == "" {
		return errors.New("请选择离线扩展压缩包")
	}
	cfg, _ := LoadRuntimeSettings(m.dataDir)
	runtimeRoot := EffectiveRuntimeDir(m.dataDir, cfg)
	if err := os.MkdirAll(runtimeRoot, 0700); err != nil {
		return err
	}
	m.setStage("extract", "正在解压离线扩展包…", 15)
	stageDir, err := os.MkdirTemp(runtimeRoot, ".import-bundle-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(stageDir)
	if err := extractArchive(ctx, req.Path, stageDir); err != nil {
		return fmt.Errorf("解压离线扩展包失败：%w", err)
	}

	var imported []string

	if pyPath, err := relocatePythonEnv(stageDir, filepath.Join(runtimeRoot, "venv")); err == nil {
		cfg.Python = pyPath
		imported = append(imported, "Python")
		m.appendLog("已导入 Python 环境：" + pyPath)
	}
	if brushFound, err := findBrushBinary(stageDir); err == nil {
		target := managedBrushPathFor(m.dataDir, cfg)
		if err := os.MkdirAll(filepath.Dir(target), 0700); err == nil {
			if err := copyFile(brushFound, target, 0755); err == nil {
				cfg.Brush = target
				imported = append(imported, "Brush")
				m.appendLog("已导入 Brush：" + target)
			}
		}
	}
	if colmapExe, err := relocateColmapDir(stageDir, filepath.Join(runtimeRoot, "colmap")); err == nil {
		cfg.Colmap = colmapExe
		imported = append(imported, "COLMAP")
		m.appendLog("已导入 COLMAP：" + colmapExe)
	}
	if openmvsDir, err := relocateOpenMVSDir(stageDir, filepath.Join(runtimeRoot, "openmvs")); err == nil {
		cfg.OpenMVSBin = openmvsDir
		imported = append(imported, "OpenMVS")
		m.appendLog("已导入 OpenMVS：" + openmvsDir)
	}
	if texExe, err := relocateTexreconDir(stageDir, filepath.Join(runtimeRoot, "texrecon")); err == nil {
		cfg.Texrecon = texExe
		imported = append(imported, "texrecon")
		m.appendLog("已导入 texrecon：" + texExe)
	}
	orbitName := "orbit_visibility" + orbitLibraryExt()
	if orbitFound, err := findFileByName(stageDir, orbitName); err == nil {
		target := filepath.Join(runtimeRoot, orbitName)
		if err := copyFile(orbitFound, target, 0644); err == nil {
			cfg.OrbitLibrary = target
			imported = append(imported, "orbit_visibility")
			m.appendLog("已导入动态库：" + target)
		}
	}
	if len(imported) == 0 {
		return errors.New("压缩包中未识别到 Python(venv)、Brush、COLMAP、OpenMVS、texrecon 或 orbit_visibility 组件")
	}
	if err := SaveRuntimeSettings(m.dataDir, cfg); err != nil {
		return err
	}
	m.setStage("done", "已导入组件："+strings.Join(imported, "、"), 100)
	return nil
}

func (m *RuntimeManager) downloadWithMirrors(ctx context.Context, rawURL, dest string) error {
	var candidates []string
	if strings.HasPrefix(rawURL, "https://github.com/") {
		for _, proxy := range m.proxies {
			if p := strings.TrimRight(strings.TrimSpace(proxy), "/"); p != "" {
				candidates = append(candidates, p+"/"+rawURL)
			}
		}
	}
	candidates = append(candidates, rawURL)

	var lastErr error
	for _, candidate := range candidates {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		m.appendLog("尝试下载：" + candidate)
		if err := m.downloadOne(ctx, candidate, dest); err == nil {
			return nil
		} else {
			lastErr = err
			m.appendLog("下载节点失败，切换下一节点：" + err.Error())
		}
	}
	if lastErr == nil {
		return errors.New("没有可用的下载地址")
	}
	return lastErr
}

func (m *RuntimeManager) downloadOne(ctx context.Context, targetURL, dest string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "jinggou-installer")
	resp, err := m.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	if ct := strings.ToLower(resp.Header.Get("Content-Type")); strings.Contains(ct, "text/html") {
		return errors.New("返回了 HTML 页面而非安装包")
	}
	tmp := dest + ".part"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	var downloaded int64
	total := resp.ContentLength
	m.setDownloadProgress(0, total)
	buf := make([]byte, 128<<10)
	lastReport := time.Now()
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := out.Write(buf[:n]); werr != nil {
				out.Close()
				_ = os.Remove(tmp)
				return werr
			}
			downloaded += int64(n)
			if time.Since(lastReport) >= 150*time.Millisecond {
				m.setDownloadProgress(downloaded, total)
				lastReport = time.Now()
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			out.Close()
			_ = os.Remove(tmp)
			return rerr
		}
	}
	m.setDownloadProgress(downloaded, total)
	if err := out.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if downloaded == 0 {
		_ = os.Remove(tmp)
		return errors.New("下载文件为空")
	}
	return os.Rename(tmp, dest)
}

func (m *RuntimeManager) runLogged(ctx context.Context, name string, args ...string) error {
	return m.runLoggedWithEnv(ctx, nil, name, args...)
}

func (m *RuntimeManager) runLoggedWithEnv(ctx context.Context, extraEnv []string, name string, args ...string) error {
	cmd := process.CommandContext(ctx, name, args...)
	if len(extraEnv) > 0 {
		cmd.Env = append(os.Environ(), extraEnv...)
	}
	pipeR, pipeW := io.Pipe()
	cmd.Stdout = pipeW
	cmd.Stderr = pipeW
	if err := cmd.Start(); err != nil {
		pipeW.Close()
		pipeR.Close()
		return err
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		scanner := bufio.NewScanner(pipeR)
		scanner.Buffer(make([]byte, 64<<10), 1<<20)
		for scanner.Scan() {
			m.appendLog(scanner.Text())
		}
	}()
	waitErr := cmd.Wait()
	pipeW.Close()
	<-done
	pipeR.Close()
	return waitErr
}

// detectSystemPythons finds usable host Python 3.9+ interpreters while skipping
// the Windows Microsoft Store shim.
func detectSystemPythons(ctx context.Context) []SystemPython {
	type candidate struct {
		cmd    string
		args   []string
		source string
	}
	var probes []candidate
	if runtime.GOOS == "windows" {
		probes = []candidate{
			{"py", []string{"-3.12"}, "Python Launcher 3.12"},
			{"py", []string{"-3.11"}, "Python Launcher 3.11"},
			{"py", []string{"-3.10"}, "Python Launcher 3.10"},
			{"py", []string{"-3"}, "Python Launcher"},
			{"python", nil, "PATH python"},
			{"python3", nil, "PATH python3"},
		}
	} else {
		probes = []candidate{
			{"python3.12", nil, "python3.12"},
			{"python3.11", nil, "python3.11"},
			{"python3.10", nil, "python3.10"},
			{"/opt/homebrew/bin/python3", nil, "Homebrew python3"},
			{"python3", nil, "PATH python3"},
		}
	}
	seen := make(map[string]bool)
	var found []SystemPython
	script := "import sys; print(sys.executable); print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
	for _, p := range probes {
		if _, err := exec.LookPath(p.cmd); err != nil {
			continue
		}
		args := append(append([]string(nil), p.args...), "-c", script)
		subCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
		out, err := process.CommandContext(subCtx, p.cmd, args...).Output()
		cancel()
		if err != nil {
			continue
		}
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		if len(lines) < 2 {
			continue
		}
		exe := strings.TrimSpace(lines[0])
		ver := strings.TrimSpace(lines[1])
		if exe == "" || strings.Contains(strings.ToLower(exe), "windowsapps") {
			continue
		}
		clean := filepath.Clean(exe)
		key := clean
		if runtime.GOOS == "windows" {
			key = strings.ToLower(key)
		}
		if seen[key] {
			continue
		}
		seen[key] = true
		found = append(found, SystemPython{Path: clean, Version: ver, Source: p.source})
	}
	return found
}

func exeName(base string) string {
	if runtime.GOOS == "windows" {
		return base + ".exe"
	}
	return base
}

func archiveExt(raw string) string {
	lower := strings.ToLower(raw)
	switch {
	case strings.HasSuffix(lower, ".tar.gz"):
		return ".tar.gz"
	case strings.HasSuffix(lower, ".tar.xz"):
		return ".tar.xz"
	case strings.HasSuffix(lower, ".tgz"):
		return ".tgz"
	case strings.HasSuffix(lower, ".7z"):
		return ".7z"
	default:
		return ".zip"
	}
}

func isArchivePath(p string) bool {
	lower := strings.ToLower(p)
	return strings.HasSuffix(lower, ".zip") || strings.HasSuffix(lower, ".7z") ||
		strings.HasSuffix(lower, ".tar.gz") || strings.HasSuffix(lower, ".tgz") ||
		strings.HasSuffix(lower, ".tar.xz")
}

func find7zExtractor() string {
	for _, name := range []string{"7z", "7zz"} {
		if p, err := exec.LookPath(name); err == nil {
			return p
		}
	}
	if runtime.GOOS == "windows" {
		for _, cand := range []string{
			`C:\Program Files\7-Zip\7z.exe`,
			`C:\Program Files (x86)\7-Zip\7z.exe`,
		} {
			if info, err := os.Stat(cand); err == nil && info.Mode().IsRegular() {
				return cand
			}
		}
		// Windows 11 built-in bsdtar supports .7z extraction.
		if p, err := exec.LookPath("tar.exe"); err == nil {
			return p
		}
	}
	return ""
}

func extract7z(ctx context.Context, archivePath, destDir string) error {
	tool := find7zExtractor()
	if tool == "" {
		return errors.New("未找到 7z 或 tar 解压工具，请安装 7-Zip 或导入 .zip 格式压缩包")
	}
	base := strings.ToLower(filepath.Base(tool))
	if strings.HasPrefix(base, "tar") {
		return process.CommandContext(ctx, tool, "-xf", archivePath, "-C", destDir).Run()
	}
	return process.CommandContext(ctx, tool, "x", "-y", "-o"+destDir, archivePath).Run()
}

func extractArchive(ctx context.Context, archivePath, destDir string) error {
	if err := os.MkdirAll(destDir, 0700); err != nil {
		return err
	}
	lower := strings.ToLower(archivePath)
	switch {
	case strings.HasSuffix(lower, ".zip"):
		return extractZip(archivePath, destDir)
	case strings.HasSuffix(lower, ".7z"):
		return extract7z(ctx, archivePath, destDir)
	case strings.HasSuffix(lower, ".tar.gz"), strings.HasSuffix(lower, ".tgz"):
		return extractTarGz(archivePath, destDir)
	case strings.HasSuffix(lower, ".tar.xz"):
		return process.CommandContext(ctx, "tar", "-xf", archivePath, "-C", destDir).Run()
	default:
		return errors.New("不支持的压缩包格式：" + filepath.Base(archivePath))
	}
}

func safeJoin(destDir, name string) (string, error) {
	clean := filepath.Clean(filepath.FromSlash(name))
	if filepath.IsAbs(clean) || strings.HasPrefix(clean, "..") {
		return "", fmt.Errorf("压缩包包含非法路径：%s", name)
	}
	target := filepath.Join(destDir, clean)
	rel, err := filepath.Rel(destDir, target)
	if err != nil || strings.HasPrefix(rel, "..") {
		return "", fmt.Errorf("压缩包路径越界：%s", name)
	}
	return target, nil
}

func extractZip(archivePath, destDir string) error {
	zr, err := zip.OpenReader(archivePath)
	if err != nil {
		return err
	}
	defer zr.Close()
	for _, f := range zr.File {
		target, err := safeJoin(destDir, f.Name)
		if err != nil {
			return err
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(target, 0755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0755); err != nil {
			return err
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		mode := f.Mode()
		if mode == 0 {
			mode = 0644
		}
		out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
		if err != nil {
			rc.Close()
			return err
		}
		_, cerr := io.Copy(out, rc)
		rc.Close()
		if werr := out.Close(); cerr == nil {
			cerr = werr
		}
		if cerr != nil {
			return cerr
		}
	}
	return nil
}

func extractTarGz(archivePath, destDir string) error {
	f, err := os.Open(archivePath)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		target, err := safeJoin(destDir, hdr.Name)
		if err != nil {
			return err
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(target), 0755); err != nil {
				return err
			}
			mode := os.FileMode(hdr.Mode)
			if mode == 0 {
				mode = 0644
			}
			out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
			if err != nil {
				return err
			}
			_, cerr := io.Copy(out, tr)
			if werr := out.Close(); cerr == nil {
				cerr = werr
			}
			if cerr != nil {
				return cerr
			}
		}
	}
}

func copyFile(src, dst string, mode os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}

func findFileByName(root, targetName string) (string, error) {
	var found string
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if strings.EqualFold(d.Name(), targetName) {
			found = p
			return filepath.SkipAll
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	if found == "" {
		return "", fmt.Errorf("压缩包中未找到 %s", targetName)
	}
	return found, nil
}

func findBrushBinary(root string) (string, error) {
	names := []string{"brush_app", "brush_cli", "brush"}
	if runtime.GOOS == "windows" {
		names = []string{"brush_app.exe", "brush_cli.exe", "brush.exe"}
	}
	for _, name := range names {
		if found, err := findFileByName(root, name); err == nil {
			return found, nil
		}
	}
	return "", errors.New("压缩包中未找到 Brush 可执行文件（brush_app）")
}

func relocatePythonEnv(stageDir, targetVenv string) (string, error) {
	pyName := "python3"
	relSub := filepath.Join("bin", "python3")
	if runtime.GOOS == "windows" {
		pyName = "python.exe"
		relSub = filepath.Join("Scripts", "python.exe")
	}
	found, err := findFileByName(stageDir, pyName)
	if err != nil {
		return "", err
	}
	srcRoot := filepath.Dir(filepath.Dir(found))
	if filepath.Base(filepath.Dir(found)) != "Scripts" && filepath.Base(filepath.Dir(found)) != "bin" {
		srcRoot = filepath.Dir(found)
		relSub = pyName
	}
	if err := replaceDir(srcRoot, targetVenv); err != nil {
		return "", err
	}
	return filepath.Join(targetVenv, relSub), nil
}

func relocateColmapDir(stageDir, targetDir string) (string, error) {
	// Official macOS arm64 release wraps COLMAP-mac.zip inside the outer zip.
	if nested, err := findFileByName(stageDir, "COLMAP-mac.zip"); err == nil {
		innerDir := filepath.Join(stageDir, ".nested-colmap")
		if err := extractZip(nested, innerDir); err != nil {
			return "", fmt.Errorf("解压内层 COLMAP-mac.zip 失败：%w", err)
		}
		stageDir = innerDir
	}
	colmapExeName := exeName("colmap")
	found, err := findFileByName(stageDir, colmapExeName)
	if err != nil {
		return "", err
	}
	binDir := filepath.Dir(found)
	// Preserve COLMAP.app bundle intact on macOS.
	if strings.EqualFold(filepath.Base(binDir), "MacOS") && strings.EqualFold(filepath.Base(filepath.Dir(binDir)), "Contents") {
		appDir := filepath.Dir(filepath.Dir(binDir))
		if err := os.MkdirAll(targetDir, 0755); err != nil {
			return "", err
		}
		dstApp := filepath.Join(targetDir, filepath.Base(appDir))
		if err := replaceDir(appDir, dstApp); err != nil {
			return "", err
		}
		exePath := filepath.Join(dstApp, "Contents", "MacOS", colmapExeName)
		if runtime.GOOS != "windows" {
			_ = os.Chmod(exePath, 0755)
			if entries, err := os.ReadDir(filepath.Dir(exePath)); err == nil {
				for _, e := range entries {
					if !e.IsDir() && strings.HasSuffix(e.Name(), ".sh") {
						_ = os.Chmod(filepath.Join(filepath.Dir(exePath), e.Name()), 0755)
					}
				}
			}
		}
		return exePath, nil
	}
	srcRoot := binDir
	relExe := colmapExeName
	if strings.EqualFold(filepath.Base(binDir), "bin") {
		srcRoot = filepath.Dir(binDir)
		relExe = filepath.Join("bin", colmapExeName)
	}
	if err := replaceDir(srcRoot, targetDir); err != nil {
		return "", err
	}
	exePath := filepath.Join(targetDir, relExe)
	if runtime.GOOS != "windows" {
		_ = os.Chmod(exePath, 0755)
	}
	return exePath, nil
}

func relocateOpenMVSDir(stageDir, targetDir string) (string, error) {
	found, err := findFileByName(stageDir, exeName("ReconstructMesh"))
	if err != nil {
		return "", errors.New("压缩包中未找到 " + exeName("ReconstructMesh"))
	}
	srcRoot := filepath.Dir(found)
	if err := replaceDir(srcRoot, targetDir); err != nil {
		return "", err
	}
	if runtime.GOOS != "windows" {
		for _, name := range []string{"InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh", "TransformScene", "InterfaceMVSNet", "InterfaceMetashape", "InterfacePolycam"} {
			p := filepath.Join(targetDir, name)
			if info, err := os.Stat(p); err == nil && info.Mode().IsRegular() {
				_ = os.Chmod(p, 0755)
			}
		}
	}
	return targetDir, nil
}

func relocateTexreconDir(stageDir, targetDir string) (string, error) {
	texName := exeName("texrecon")
	found, err := findFileByName(stageDir, texName)
	if err != nil {
		return "", errors.New("压缩包中未找到 " + texName)
	}
	srcRoot := filepath.Dir(found)
	if err := replaceDir(srcRoot, targetDir); err != nil {
		return "", err
	}
	return filepath.Join(targetDir, texName), nil
}

func replaceDir(src, dst string) error {
	backup := dst + ".old"
	_ = os.RemoveAll(backup)
	if _, err := os.Stat(dst); err == nil {
		if err := os.Rename(dst, backup); err != nil {
			return err
		}
	}
	if err := os.Rename(src, dst); err != nil {
		// Fallback for cross-device move.
		if cerr := copyTree(src, dst); cerr != nil {
			if _, berr := os.Stat(backup); berr == nil {
				_ = os.Rename(backup, dst)
			}
			return cerr
		}
	}
	_ = os.RemoveAll(backup)
	return nil
}

func copyTree(src, dst string) error {
	return filepath.WalkDir(src, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, p)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0755)
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		return copyFile(p, target, info.Mode().Perm())
	})
}

func runtimeToolEnv(runtimeRoot string) []string {
	if runtimeRoot == "" {
		return nil
	}
	return []string{
		"UV_CACHE_DIR=" + filepath.Join(runtimeRoot, "cache", "uv"),
		"UV_PYTHON_INSTALL_DIR=" + filepath.Join(runtimeRoot, "python"),
		"PIP_CACHE_DIR=" + filepath.Join(runtimeRoot, "cache", "pip"),
		"TORCH_HOME=" + filepath.Join(runtimeRoot, "cache", "torch"),
	}
}

func sameCleanPath(a, b string) bool {
	if a == "" || b == "" {
		return a == b
	}
	ca, cb := filepath.Clean(a), filepath.Clean(b)
	if runtime.GOOS == "windows" {
		return strings.EqualFold(ca, cb)
	}
	return ca == cb
}

func isPathWithinDir(path, dir string) bool {
	if path == "" || dir == "" {
		return false
	}
	cleanPath := filepath.Clean(path)
	cleanDir := filepath.Clean(dir)
	if runtime.GOOS == "windows" {
		cleanPath = strings.ToLower(cleanPath)
		cleanDir = strings.ToLower(cleanDir)
	}
	rel, err := filepath.Rel(cleanDir, cleanPath)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func findFilesByExt(root, ext string) ([]string, error) {
	var files []string
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if strings.EqualFold(filepath.Ext(d.Name()), ext) {
			files = append(files, p)
		}
		return nil
	})
	return files, err
}
