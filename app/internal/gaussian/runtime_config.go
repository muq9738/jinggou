package gaussian

import (
	_ "embed"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/muq9738/jinggou/app/internal/hostpath"
)

//go:embed requirements.txt
var requirementsText string

// RuntimeSettings stores user-managed external runtime paths inside the
// application data directory so desktop auto-updates never wipe them.
type RuntimeSettings struct {
	RuntimeDir     string `json:"runtimeDir,omitempty"`
	Python         string `json:"python,omitempty"`
	Brush          string `json:"brush,omitempty"`
	Colmap         string `json:"colmap,omitempty"`
	MVSSource      string `json:"mvsSource,omitempty"`
	MVSBackend     string `json:"mvsBackend,omitempty"`
	MVSTool        string `json:"mvsTool,omitempty"`
	OpenMVSBin     string `json:"openmvsBin,omitempty"`
	Texrecon       string `json:"texrecon,omitempty"`
	OrbitLibrary   string `json:"orbitLibrary,omitempty"`
	BrushGuided    bool   `json:"brushGuided,omitempty"`
	SeparatePriors bool   `json:"separatePriors,omitempty"`
	PipIndexURL    string `json:"pipIndexUrl,omitempty"`
	SemanticPython    string `json:"semanticPython,omitempty"`
	SemanticDevice    string `json:"semanticDevice,omitempty"`
	SemanticNativeBin string `json:"semanticNativeBin,omitempty"`
	SemanticModelsDir string `json:"semanticModelsDir,omitempty"`
}

const DefaultPipIndexURL = "https://pypi.tuna.tsinghua.edu.cn/simple"

// RuntimeDir returns the default persistent directory under dataDir used for
// storing settings.json and managed photo reconstruction components.
func RuntimeDir(dataDir string) string {
	if strings.TrimSpace(dataDir) == "" {
		return ""
	}
	return filepath.Join(dataDir, "gaussian-runtime")
}

// EffectiveRuntimeDir returns the directory where managed Gaussian components
// (venv, brush, colmap, tools, caches) are stored and probed.
func EffectiveRuntimeDir(dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_GAUSSIAN_DIR")); env != "" {
		return filepath.Clean(env)
	}
	if dir := strings.TrimSpace(cfg.RuntimeDir); dir != "" {
		return filepath.Clean(dir)
	}
	return RuntimeDir(dataDir)
}

func settingsPath(dataDir string) string {
	dir := RuntimeDir(dataDir)
	if dir == "" {
		return ""
	}
	return filepath.Join(dir, "settings.json")
}

// LoadRuntimeSettings reads persisted Gaussian runtime settings. Missing files
// return zero-value defaults without error.
func LoadRuntimeSettings(dataDir string) (RuntimeSettings, error) {
	path := settingsPath(dataDir)
	if path == "" {
		return RuntimeSettings{}, nil
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return RuntimeSettings{}, nil
	}
	if err != nil {
		return RuntimeSettings{}, err
	}
	var cfg RuntimeSettings
	if err := json.Unmarshal(data, &cfg); err != nil {
		return RuntimeSettings{}, err
	}
	cfg.normalize()
	return cfg, nil
}

// SaveRuntimeSettings atomically persists Gaussian runtime settings under dataDir.
func SaveRuntimeSettings(dataDir string, cfg RuntimeSettings) error {
	dir := RuntimeDir(dataDir)
	if dir == "" {
		return errors.New("未配置数据目录，无法保存照片建模环境设置")
	}
	cfg.normalize()
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp := filepath.Join(dir, "settings.json.tmp")
	if err := os.WriteFile(tmp, raw, 0600); err != nil {
		return err
	}
	return os.Rename(tmp, settingsPath(dataDir))
}

func (c *RuntimeSettings) normalize() {
	c.RuntimeDir = strings.TrimSpace(c.RuntimeDir)
	if c.RuntimeDir != "" {
		c.RuntimeDir = filepath.Clean(c.RuntimeDir)
	}
	c.Python = strings.TrimSpace(c.Python)
	c.Brush = strings.TrimSpace(c.Brush)
	c.Colmap = strings.TrimSpace(c.Colmap)
	c.MVSSource = strings.TrimSpace(c.MVSSource)
	c.MVSBackend = strings.TrimSpace(c.MVSBackend)
	c.MVSTool = strings.TrimSpace(c.MVSTool)
	c.OpenMVSBin = strings.TrimSpace(c.OpenMVSBin)
	c.Texrecon = strings.TrimSpace(c.Texrecon)
	c.OrbitLibrary = strings.TrimSpace(c.OrbitLibrary)
	c.PipIndexURL = strings.TrimSpace(c.PipIndexURL)
	c.SemanticPython = strings.TrimSpace(c.SemanticPython)
	c.SemanticDevice = strings.TrimSpace(strings.ToLower(c.SemanticDevice))
	c.SemanticNativeBin = strings.TrimSpace(c.SemanticNativeBin)
	c.SemanticModelsDir = strings.TrimSpace(c.SemanticModelsDir)
}

func managedPythonPathIn(dir string) string {
	if dir == "" {
		return ""
	}
	if runtime.GOOS == "windows" {
		return filepath.Join(dir, "venv", "Scripts", "python.exe")
	}
	return filepath.Join(dir, "venv", "bin", "python3")
}

func managedPythonPath(dataDir string) string {
	return managedPythonPathIn(RuntimeDir(dataDir))
}

func managedPythonPathFor(dataDir string, cfg RuntimeSettings) string {
	return managedPythonPathIn(EffectiveRuntimeDir(dataDir, cfg))
}

func managedBrushPathIn(dir string) string {
	if dir == "" {
		return ""
	}
	name := "brush_app"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	return filepath.Join(dir, "brush", name)
}

func managedBrushPath(dataDir string) string {
	return managedBrushPathIn(RuntimeDir(dataDir))
}

func managedBrushPathFor(dataDir string, cfg RuntimeSettings) string {
	return managedBrushPathIn(EffectiveRuntimeDir(dataDir, cfg))
}

func managedColmapPathIn(dir string) string {
	if dir == "" {
		return ""
	}
	name := "colmap"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	if runtime.GOOS == "darwin" {
		appBin := filepath.Join(dir, "colmap", "COLMAP.app", "Contents", "MacOS", name)
		if info, err := os.Stat(appBin); err == nil && info.Mode().IsRegular() {
			return appBin
		}
	}
	return filepath.Join(dir, "colmap", "bin", name)
}

func managedColmapPath(dataDir string) string {
	return managedColmapPathIn(RuntimeDir(dataDir))
}

func managedColmapPathFor(dataDir string, cfg RuntimeSettings) string {
	return managedColmapPathIn(EffectiveRuntimeDir(dataDir, cfg))
}

func orbitLibraryExt() string {
	switch runtime.GOOS {
	case "darwin":
		return ".dylib"
	case "windows":
		return ".dll"
	default:
		return ".so"
	}
}

func firstRegularFile(candidates ...string) string {
	for _, candidate := range candidates {
		if candidate == "" {
			continue
		}
		if info, err := os.Stat(candidate); err == nil && info.Mode().IsRegular() {
			return candidate
		}
	}
	return ""
}

func resolveOrbitLibrary(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_ORBIT_LIBRARY")); env != "" {
		return env
	}
	if cfg.OrbitLibrary != "" {
		return cfg.OrbitLibrary
	}
	name := "orbit_visibility" + orbitLibraryExt()
	var candidates []string
	if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
		candidates = append(candidates, filepath.Join(dir, name))
	}
	if defaultDir := RuntimeDir(dataDir); defaultDir != "" && defaultDir != EffectiveRuntimeDir(dataDir, cfg) {
		candidates = append(candidates, filepath.Join(defaultDir, name))
	}
	if bin != "" {
		candidates = append(candidates,
			filepath.Join(bin, name),
			filepath.Join(bin, "gaussian", name),
		)
	}
	if found := firstRegularFile(candidates...); found != "" {
		return found
	}
	if bin != "" {
		return filepath.Join(bin, "gaussian", name)
	}
	return ""
}

func resolvePythonPath(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_PYTHON")); env != "" {
		return env
	}
	if cfg.Python != "" {
		return cfg.Python
	}
	if managed := managedPythonPathFor(dataDir, cfg); managed != "" {
		if info, err := os.Stat(managed); err == nil && info.Mode().IsRegular() {
			return managed
		}
	}
	if runtime.GOOS == "windows" {
		return filepath.Join(bin, "gaussian", "venv", "Scripts", "python.exe")
	}
	return filepath.Join(bin, "gaussian", "venv", "bin", "python3")
}

func resolveBrushPath(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_BRUSH")); env != "" {
		return env
	}
	if cfg.Brush != "" {
		return cfg.Brush
	}
	if managed := managedBrushPathFor(dataDir, cfg); managed != "" {
		if info, err := os.Stat(managed); err == nil && info.Mode().IsRegular() {
			return managed
		}
	}
	path := filepath.Join(bin, "gaussian", "brush_app")
	if runtime.GOOS == "windows" {
		path += ".exe"
	}
	if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() {
		return path
	}
	if sys := hostpath.Find("brush_app", "brush"); sys != "" {
		return sys
	}
	return path
}

func resolveColmapPath(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_COLMAP")); env != "" {
		return env
	}
	if cfg.Colmap != "" {
		return cfg.Colmap
	}
	if managed := managedColmapPathFor(dataDir, cfg); managed != "" {
		if info, err := os.Stat(managed); err == nil && info.Mode().IsRegular() {
			return managed
		}
	}
	if runtime.GOOS == "windows" && bin != "" {
		candidate := filepath.Join(bin, "gaussian", "colmap", "bin", "colmap.exe")
		if info, err := os.Stat(candidate); err == nil && info.Mode().IsRegular() {
			return candidate
		}
	}
	if sys := hostpath.Find("colmap"); sys != "" {
		return sys
	}
	return ""
}

func managedOpenMVSDirIn(dir string) string {
	if dir == "" {
		return ""
	}
	return filepath.Join(dir, "openmvs")
}

func managedOpenMVSDirFor(dataDir string, cfg RuntimeSettings) string {
	return managedOpenMVSDirIn(EffectiveRuntimeDir(dataDir, cfg))
}

func managedTexreconPathIn(dir string) string {
	if dir == "" {
		return ""
	}
	name := "texrecon"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	return filepath.Join(dir, "texrecon", name)
}

func managedTexreconPathFor(dataDir string, cfg RuntimeSettings) string {
	return managedTexreconPathIn(EffectiveRuntimeDir(dataDir, cfg))
}

func resolveOpenMVSBin(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_OPENMVS_BIN")); env != "" {
		return env
	}
	if cfg.OpenMVSBin != "" {
		return cfg.OpenMVSBin
	}
	if managed := managedOpenMVSDirFor(dataDir, cfg); managed != "" {
		if ok, _ := hasOpenMVSMeshBinaries(managed); ok {
			return managed
		}
	}
	if bin != "" {
		cand := filepath.Join(bin, "gaussian", "openmvs")
		if ok, _ := hasOpenMVSMeshBinaries(cand); ok {
			return cand
		}
	}
	if sys := hostpath.Find("DensifyPointCloud"); sys != "" {
		dir := filepath.Dir(sys)
		if ok, _ := hasOpenMVSMeshBinaries(dir); ok {
			return dir
		}
	}
	if sys := hostpath.FindInSubdir("OpenMVS", "DensifyPointCloud"); sys != "" {
		dir := filepath.Dir(sys)
		if ok, _ := hasOpenMVSMeshBinaries(dir); ok {
			return dir
		}
	}
	return ""
}

func resolveTexreconPath(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_TEXRECON")); env != "" {
		return env
	}
	if cfg.Texrecon != "" {
		return cfg.Texrecon
	}
	name := "texrecon"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	var candidates []string
	if managed := managedTexreconPathFor(dataDir, cfg); managed != "" {
		candidates = append(candidates, managed)
	}
	if bin != "" {
		candidates = append(candidates,
			filepath.Join(bin, "texrecon", name),
			filepath.Join(bin, name),
			filepath.Join(bin, "gaussian", "texrecon", name),
		)
	}
	if found := firstRegularFile(candidates...); found != "" {
		return found
	}
	return hostpath.Find("texrecon")
}

func resolveMeshPolishPath(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_MESH_POLISH")); env != "" {
		return env
	}
	name := "jinggou_mesh_polish"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	var candidates []string
	if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
		candidates = append(candidates,
			filepath.Join(dir, "texrecon", name),
			filepath.Join(dir, name),
		)
	}
	if bin != "" {
		candidates = append(candidates,
			filepath.Join(bin, name),
			filepath.Join(bin, "gaussian", name),
		)
	}
	return firstRegularFile(candidates...)
}

func managedSemanticPythonPathIn(dir string) string {
	if dir == "" {
		return ""
	}
	if runtime.GOOS == "windows" {
		return filepath.Join(dir, "venv-semantic", "Scripts", "python.exe")
	}
	return filepath.Join(dir, "venv-semantic", "bin", "python3")
}

func workspaceSemanticPythonCandidates() []string {
	var candidates []string
	pyRel := filepath.Join(".agent", "venv-semantic", "bin", "python")
	if runtime.GOOS == "windows" {
		pyRel = filepath.Join(".agent", "venv-semantic", "Scripts", "python.exe")
	}
	if wd, err := os.Getwd(); err == nil {
		cur := wd
		for i := 0; i < 5; i++ {
			candidates = append(candidates, filepath.Join(cur, pyRel))
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	if exe, err := os.Executable(); err == nil {
		cur := filepath.Dir(exe)
		for i := 0; i < 5; i++ {
			candidates = append(candidates, filepath.Join(cur, pyRel))
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	return candidates
}

// ResolveSemanticPython locates the Python interpreter for 2D/3D semantic
// segmentation in priority order: env override, saved settings, managed
// venv-semantic, bundled semantic venv, dev .agent/venv-semantic, or main Python.
func ResolveSemanticPython(bin, dataDir string, cfg RuntimeSettings) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_SEMANTIC_PYTHON")); env != "" {
		return env
	}
	if cfg.SemanticPython != "" {
		return cfg.SemanticPython
	}
	var candidates []string
	if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
		candidates = append(candidates, managedSemanticPythonPathIn(dir))
	}
	if defaultDir := RuntimeDir(dataDir); defaultDir != "" && defaultDir != EffectiveRuntimeDir(dataDir, cfg) {
		candidates = append(candidates, managedSemanticPythonPathIn(defaultDir))
	}
	if bin != "" {
		if runtime.GOOS == "windows" {
			candidates = append(candidates, filepath.Join(bin, "semantic", "venv", "Scripts", "python.exe"))
		} else {
			candidates = append(candidates, filepath.Join(bin, "semantic", "venv", "bin", "python3"))
		}
	}
	candidates = append(candidates, workspaceSemanticPythonCandidates()...)
	if found := firstRegularFile(candidates...); found != "" {
		return found
	}
	py := resolvePythonPath(bin, dataDir, cfg)
	if info, err := os.Stat(py); err == nil && info.Mode().IsRegular() {
		return py
	}
	return ""
}

// ResolveSemanticPackageDir locates the directory containing the semantic Python package.
func ResolveSemanticPackageDir(bin string) string {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_SEMANTIC_DIR")); env != "" {
		return filepath.Clean(env)
	}
	var candidates []string
	if bin != "" {
		candidates = append(candidates,
			filepath.Join(bin, "semantic"),
			filepath.Join(bin, "..", "Resources", "semantic"),
		)
	}
	if wd, err := os.Getwd(); err == nil {
		cur := wd
		for i := 0; i < 5; i++ {
			candidates = append(candidates,
				filepath.Join(cur, "app", "internal", "semantic"),
				filepath.Join(cur, "internal", "semantic"),
				filepath.Join(cur, "semantic"),
			)
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	if exe, err := os.Executable(); err == nil {
		cur := filepath.Dir(exe)
		for i := 0; i < 5; i++ {
			candidates = append(candidates,
				filepath.Join(cur, "app", "internal", "semantic"),
				filepath.Join(cur, "internal", "semantic"),
				filepath.Join(cur, "semantic"),
			)
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	for _, cand := range candidates {
		if info, err := os.Stat(filepath.Join(cand, "cli.py")); err == nil && info.Mode().IsRegular() {
			return filepath.Clean(cand)
		}
	}
	return ""
}

// ResolveSemanticNativeBin locates the zero-Python C++20 native semantic binary (jinggou-semantic[.exe]).
func ResolveSemanticNativeBin(bin, dataDir string, cfg RuntimeSettings) string {
	for _, envKey := range []string{"JINGGOU_SEMANTIC_BIN", "UAV_SEMANTIC_BIN"} {
		if env := strings.TrimSpace(os.Getenv(envKey)); env != "" {
			return filepath.Clean(env)
		}
	}
	if cfg.SemanticNativeBin != "" {
		return filepath.Clean(cfg.SemanticNativeBin)
	}
	var names []string
	for _, base := range []string{"jinggou-semantic", "uav-semantic"} {
		if runtime.GOOS == "windows" {
			names = append(names, base+".exe")
		} else {
			names = append(names, base)
		}
	}
	var candidates []string
	for _, name := range names {
		if bin != "" {
			candidates = append(candidates,
				filepath.Join(bin, name),
				filepath.Join(bin, "semantic", name),
			)
		}
		if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
			candidates = append(candidates, filepath.Join(dir, name), filepath.Join(dir, "bin", name))
		}
		if wd, err := os.Getwd(); err == nil {
			cur := wd
			for i := 0; i < 5; i++ {
				candidates = append(candidates,
					filepath.Join(cur, "native", "build", name),
					filepath.Join(cur, "native", "build", "semantic", name),
					filepath.Join(cur, "native", "build", "Release", name),
				)
				parent := filepath.Dir(cur)
				if parent == cur {
					break
				}
				cur = parent
			}
		}
		if exe, err := os.Executable(); err == nil {
			cur := filepath.Dir(exe)
			for i := 0; i < 5; i++ {
				candidates = append(candidates,
					filepath.Join(cur, name),
					filepath.Join(cur, "native", "build", name),
					filepath.Join(cur, "native", "build", "semantic", name),
				)
				parent := filepath.Dir(cur)
				if parent == cur {
					break
				}
				cur = parent
			}
		}
	}
	return firstRegularFile(candidates...)
}

// ResolveSemanticModelsDir locates exported static ONNX/CoreML semantic models (models_manifest.json).
func ResolveSemanticModelsDir(bin, dataDir string, cfg RuntimeSettings) string {
	for _, envKey := range []string{"JINGGOU_SEMANTIC_MODELS_DIR", "UAV_SEMANTIC_MODELS_DIR"} {
		if env := strings.TrimSpace(os.Getenv(envKey)); env != "" {
			if info, err := os.Stat(filepath.Join(env, "models_manifest.json")); err == nil && info.Mode().IsRegular() {
				return filepath.Clean(env)
			}
		}
	}
	if cfg.SemanticModelsDir != "" {
		if info, err := os.Stat(filepath.Join(cfg.SemanticModelsDir, "models_manifest.json")); err == nil && info.Mode().IsRegular() {
			return filepath.Clean(cfg.SemanticModelsDir)
		}
	}
	var candidates []string
	if dir := EffectiveRuntimeDir(dataDir, cfg); dir != "" {
		candidates = append(candidates, filepath.Join(dir, "semantic_models"), filepath.Join(dir, "semantic-models"))
	}
	if bin != "" {
		candidates = append(candidates,
			filepath.Join(bin, "semantic_models"),
			filepath.Join(bin, "..", "semantic_models"),
			filepath.Join(bin, "..", "Resources", "semantic_models"),
		)
	}
	if wd, err := os.Getwd(); err == nil {
		cur := wd
		for i := 0; i < 5; i++ {
			candidates = append(candidates,
				filepath.Join(cur, ".agent", "semantic-models"),
				filepath.Join(cur, "models", "semantic"),
			)
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			cur = parent
		}
	}
	for _, cand := range candidates {
		if info, err := os.Stat(filepath.Join(cand, "models_manifest.json")); err == nil && info.Mode().IsRegular() {
			return filepath.Clean(cand)
		}
	}
	return ""
}
