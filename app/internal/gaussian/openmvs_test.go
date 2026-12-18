package gaussian

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
)

const mvsTransform = `[1,0,0,0,0,1,0,0,0,0,1,0,6400000,0,0,1]`
const openMVSReport = `{"engine":"brush-openmvs-structure","quality":"full","depthBackend":"cpu",
"steps":4200,"splats":10,"measurePoints":2,"georeference":{"transform":` + mvsTransform + `},
"mvs":{"count":2,"fusionViews":4},
"training":{"steps":4200,"splats":6,"guided":true,"depthUpdates":1050,"depthSamples":8100},
"layers":{"observed":7,"inferred":3,"observedFile":"observed.ply","inferredFile":"inferred.ply","useForMeasurement":false}}`
const combinedTiles = `{"asset":{"extras":{"mvsSurface":{"version":1,"count":2},
"visualLayers":{"version":1,"mode":"combined","inferred":3}}},
"root":{"transform":` + mvsTransform + `,"content":{"uri":"model.glb"}}}`
const observedTiles = `{"asset":{"extras":{"mvsSurface":{"version":1,"count":2},
"visualLayers":{"version":1,"mode":"observed","inferred":3}}},
"root":{"transform":` + mvsTransform + `,"content":{"uri":"observed.glb"}}}`

func sheetTestReport() string {
	report := strings.Replace(openMVSReport, `"guided":true`,
		`"guided":true,"sheetSupervision":true,"seeding":{"strict":true,"weightedPhotos":4,"peripheral":0}`, 1)
	return strings.Replace(report, `"mvs":`, `"registered":4,"mvs":`, 1)
}

func TestCheckOpenMVSOutput(t *testing.T) {
	m := openMVSRuntime{backend: "cpu", guided: true}
	dir := t.TempDir()
	write := func(name, body string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	files := map[string]string{
		"conversion-report.json": openMVSReport, "observed.json": observedTiles, "tileset.json": combinedTiles,
		"surface.bin": strings.Repeat("x", 72), "observed.ply": "base", "inferred.ply": "extra", "observed.glb": "glTF",
	}
	for name, body := range files {
		write(name, body)
	}
	if err := m.checkOutput(dir); err != nil {
		t.Fatal(err)
	}
	sheets := m
	sheets.photoSheets = true
	if sheets.checkOutput(dir) == nil {
		t.Fatal("depth-only trainer reported as a thickness-constrained run")
	}
	withWeights := sheetTestReport()
	write("conversion-report.json", withWeights)
	if err := sheets.checkOutput(dir); err != nil {
		t.Fatal(err)
	}
	write("conversion-report.json", strings.Replace(withWeights, `"peripheral":0`, `"peripheral":1`, 1))
	if sheets.checkOutput(dir) == nil {
		t.Fatal("a guessed visual initializer entered the photo fit")
	}
	write("conversion-report.json", openMVSReport)
	for _, bad := range []struct{ name, old, replacement string }{
		{"conversion-report.json", "6400000", "6300000"},
		{"conversion-report.json", `"inferred":3`, `"inferred":4`},
		{"conversion-report.json", `"useForMeasurement":false`, `"useForMeasurement":true`},
		{"conversion-report.json", `"depthUpdates":1050`, `"depthUpdates":0`},
		{"conversion-report.json", "full", "smoke"},
		{"conversion-report.json", "cpu", "metal"},
		{"observed.json", "6400000", "6400100"},
		{"observed.json", "observed.glb", "model.glb"},
		{"observed.json", `"count":2`, `"count":3`},
		{"observed.json", `"mode":"observed"`, `"mode":"combined"`},
		{"tileset.json", "model.glb", "observed.glb"},
		{"tileset.json", `"inferred":3`, `"inferred":2`},
		{"surface.bin", "x", ""},
		{"observed.glb", "glTF", ""},
		{"inferred.ply", "extra", ""},
	} {
		write(bad.name, strings.Replace(files[bad.name], bad.old, bad.replacement, 1))
		if err := m.checkOutput(dir); err == nil {
			t.Errorf("accepted invalid %s (%q -> %q)", bad.name, bad.old, bad.replacement)
		}
		write(bad.name, files[bad.name])
	}

	// With no supported structure the same observed PLY is the complete view.
	for _, name := range []string{"observed.json", "observed.glb", "inferred.ply"} {
		if err := os.Remove(filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	write("conversion-report.json", strings.NewReplacer(`"observed":7`, `"observed":10`, `"inferred":3`, `"inferred":0`, `"inferredFile":"inferred.ply"`, `"inferredFile":null`).Replace(openMVSReport))
	write("tileset.json", `{"asset":{"extras":{"mvsSurface":{"version":1,"count":2}}},
		"root":{"transform":`+mvsTransform+`,"content":{"uri":"model.glb"}}}`)
	if err := m.checkOutput(dir); err != nil {
		t.Fatal(err)
	}
}

func TestCheckExternalMVSOutput(t *testing.T) {
	report := func(device, source string) string {
		body := strings.Replace(openMVSReport, `"depthBackend":"cpu"`, `"depthBackend":"`+device+`"`, 1)
		if source != "" {
			body = strings.Replace(body, `"quality":"full"`, `"quality":"full","depthSource":"`+source+`"`, 1)
		}
		return body
	}
	output := func(t *testing.T, body string) string {
		t.Helper()
		dir := t.TempDir()
		for name, content := range map[string]string{
			"conversion-report.json": body, "observed.json": observedTiles, "tileset.json": combinedTiles,
			"surface.bin": strings.Repeat("x", 72), "observed.ply": "base", "inferred.ply": "extra", "observed.glb": "glTF",
		} {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0600); err != nil {
				t.Fatal(err)
			}
		}
		return dir
	}
	for _, device := range []string{"wgpu", "vulkan", "dx12", "cpu"} {
		m := openMVSRuntime{backend: device, source: mvsExternal, guided: true}
		if err := m.checkOutput(output(t, report(device, mvsExternal))); err != nil {
			t.Fatalf("%s: %v", device, err)
		}
	}
	// A tool may also be asked for a cached or replayed result.
	cached := openMVSRuntime{backend: "vulkan", source: mvsPrecomputed, guided: true}
	if err := cached.checkOutput(output(t, report("vulkan", mvsPrecomputed))); err != nil {
		t.Fatal(err)
	}
	// COLMAP CUDA geometric.bin + Brush lightweight path requires no OpenMVS or PyTorch/gsplat.
	colmapCUDA := openMVSRuntime{backend: "cuda", source: mvsColmapCUDA, guided: true}
	if err := colmapCUDA.checkOutput(output(t, report("cuda", mvsColmapCUDA))); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []struct {
		name    string
		runtime openMVSRuntime
		report  string
	}{
		{"native device on a pluggable tool", openMVSRuntime{backend: "cuda", source: mvsExternal, guided: true}, report("cuda", mvsExternal)},
		{"non-cuda device on colmap-cuda", openMVSRuntime{backend: "vulkan", source: mvsColmapCUDA, guided: true}, report("vulkan", mvsColmapCUDA)},
		{"native device on OpenMVS", openMVSRuntime{backend: "wgpu", source: mvsOpenMVS, guided: true}, report("wgpu", mvsOpenMVS)},
		{"unconfirmed source", openMVSRuntime{backend: "wgpu", source: mvsExternal, guided: true}, report("wgpu", "")},
		{"mislabelled source", openMVSRuntime{backend: "vulkan", source: mvsExternal, guided: true}, report("vulkan", mvsOpenMVS)},
		{"replayed as native", openMVSRuntime{backend: "cpu", source: mvsPrecomputed, guided: true}, report("cpu", "")},
	} {
		if err := bad.runtime.checkOutput(output(t, bad.report)); err == nil {
			t.Errorf("accepted %s", bad.name)
		}
	}
	// Historical reports carry no depth source and must keep validating.
	legacy := openMVSRuntime{backend: "cpu", source: mvsOpenMVS, guided: true}
	if err := legacy.checkOutput(output(t, report("cpu", ""))); err != nil {
		t.Fatal(err)
	}
}

func TestDiscoverExternalMVSTool(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX script fixtures")
	}
	dir := filepath.Join(t.TempDir(), "工具 目录")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	driver := filepath.Join(dir, "driver")
	const script = `#!/bin/sh
set -eu
if [ "$1" = "--help" ]; then echo "--growth-stop-iter --match-alpha-weight"; exit 0; fi
if [ "$2" = "-c" ]; then exit 0; fi
printf '%s\n' "$@" > "$ARGV_FILE"
exit 7
`
	for _, name := range []string{"driver", "DensifyPointCloud", "InterfaceCOLMAP", "visibility", "mvs_patchmatch"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0700); err != nil {
			t.Fatal(err)
		}
	}
	tool := filepath.Join(dir, "mvs_patchmatch")
	t.Setenv("JINGGOU_PYTHON", driver)
	t.Setenv("JINGGOU_BRUSH", driver)
	t.Setenv("JINGGOU_COLMAP", "")
	t.Setenv("JINGGOU_OPENMVS_BIN", "")
	t.Setenv("JINGGOU_OPENMVS_BACKEND", "")
	t.Setenv("JINGGOU_ORBIT_LIBRARY", filepath.Join(dir, "visibility"))
	t.Setenv("JINGGOU_BRUSH_GUIDED", "")
	t.Setenv("JINGGOU_SEPARATE_PRIORS", "")
	t.Setenv("JINGGOU_PHOTO_SHEETS", "")
	t.Setenv("JINGGOU_MVS_TOOL", tool)
	t.Setenv("JINGGOU_MVS_BACKEND", "wgpu")
	r, err := Discover(dir)
	if err != nil || r.openMVS == nil {
		t.Fatalf("discovery: %v %v", r.openMVS, err)
	}
	if m := r.openMVS; m.tool != tool || m.source != mvsExternal || m.backend != "wgpu" || m.bin != "" {
		t.Fatalf("unexpected external runtime: %+v", m)
	}
	// The depth backend overrides the legacy device variable.
	t.Setenv("JINGGOU_OPENMVS_BACKEND", "cpu")
	t.Setenv("JINGGOU_MVS_BACKEND", "vulkan")
	if r, err = Discover(dir); err != nil || r.openMVS == nil || r.openMVS.backend != "vulkan" {
		t.Fatalf("depth backend override: %v %v", r.openMVS, err)
	}
	t.Setenv("JINGGOU_MVS_BACKEND", "metal")
	if runtime.GOOS != "darwin" {
		if r, err = Discover(dir); err != nil || r.OpenMVSError() == "" {
			t.Fatalf("metal outside macOS: %v %v", r.openMVS, err)
		}
	}
	t.Setenv("JINGGOU_MVS_BACKEND", "cuda")
	if r, err = Discover(dir); err != nil || r.OpenMVSError() == "" {
		t.Fatalf("unknown device: %v %v", r.openMVS, err)
	}
	t.Setenv("JINGGOU_MVS_BACKEND", "wgpu")
	t.Setenv("JINGGOU_MVS_TOOL", filepath.Join(dir, "missing"))
	if r, err = Discover(dir); err != nil || r.OpenMVSError() == "" {
		t.Fatalf("missing tool: %v %v", r.openMVS, err)
	}
	t.Setenv("JINGGOU_MVS_TOOL", "")
	if r, err = Discover(dir); err != nil || r.OpenMVSError() == "" || !slices.Equal(r.Engines(), []string{jobs.GaussianBrush}) {
		t.Fatalf("no depth source: %v %v", r.Engines(), err)
	}
}

func TestExternalMVSToolArguments(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX script fixtures")
	}
	dir := filepath.Join(t.TempDir(), "引擎 目录")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	driver, argument := filepath.Join(dir, "driver"), filepath.Join(dir, "argv.txt")
	const script = `#!/bin/sh
set -eu
if [ "$1" = "--help" ]; then echo "--growth-stop-iter --match-alpha-weight"; exit 0; fi
if [ "$2" = "-c" ]; then exit 0; fi
printf '%s\n' "$@" > "$ARGV_FILE"
exit 7
`
	for _, name := range []string{"driver", "visibility", "mvs_patchmatch"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0700); err != nil {
			t.Fatal(err)
		}
	}
	tool := filepath.Join(dir, "mvs_patchmatch")
	t.Setenv("JINGGOU_PYTHON", driver)
	t.Setenv("JINGGOU_BRUSH", driver)
	t.Setenv("JINGGOU_COLMAP", "")
	t.Setenv("JINGGOU_OPENMVS_BIN", "")
	t.Setenv("JINGGOU_MVS_TOOL", tool)
	t.Setenv("JINGGOU_MVS_BACKEND", "vulkan")
	t.Setenv("JINGGOU_ORBIT_LIBRARY", filepath.Join(dir, "visibility"))
	t.Setenv("ARGV_FILE", argument)
	r, err := Discover(dir)
	if err != nil || r.openMVS == nil {
		t.Fatalf("discovery: %v %v", r.openMVS, err)
	}
	spec := jobs.Spec{Type: jobs.Gaussian, Input: dir, Output: filepath.Join(t.TempDir(), "成品"), Quality: "full", GaussianEngine: jobs.GaussianOpenMVS}
	if _, err := r.Reconstruct(t.Context(), spec, &recordingSink{}); err == nil {
		t.Fatal("a failing depth tool must fail the whole run")
	}
	data, err := os.ReadFile(argument)
	if err != nil {
		t.Fatal(err)
	}
	args := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	value := func(flag string) string {
		t.Helper()
		for i := 0; i+1 < len(args); i++ {
			if args[i] == flag {
				return args[i+1]
			}
		}
		t.Fatalf("missing %s in %q", flag, args)
		return ""
	}
	if value("--depth-backend") != mvsExternal || value("--mvs-tool") != tool ||
		value("--backend") != "vulkan" || value("--brush") != driver || slices.Contains(args, "--openmvs-bin") {
		t.Fatalf("unexpected driver arguments: %q", args)
	}
	if value("--input") != dir || value("--orbit-library") != filepath.Join(dir, "visibility") ||
		slices.Contains(args, "--complete-structures") == false {
		t.Fatalf("unexpected driver arguments: %q", args)
	}
}

type cancelAtMatching struct {
	*recordingSink
	cancel context.CancelFunc
}

func (s cancelAtMatching) Progress(p jobs.Progress) {
	s.recordingSink.Progress(p)
	if p.Stage == "multiview" {
		s.cancel()
	}
}

// This fixture only substitutes at the external tool boundary, and never
// invokes an actual 3D reconstruction or touches a graphics device.
func TestOpenMVSTaskLifecycle(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX script fixtures")
	}
	dir := filepath.Join(t.TempDir(), "引擎 目录")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	exe := filepath.Join(dir, "driver")
	script := `#!/bin/sh
set -eu
if [ "$1" = --help ]; then echo "--growth-stop-iter --match-alpha-weight"; exit; fi
if [ "$2" = -c ]; then exit; fi
test "$1" = -I
shift 5
test -f "$1"
test -f "$(dirname "$1")/architectural_prior.py"
test -f "$(dirname "$1")/multiview_surface.py"
test -f "$(dirname "$1")/../../internal/gaussian/prepare.py"
test "$2" = --input
test "$4" = --output
test "$6" = --openmvs-bin
test "$8" = --brush
test "${10}/${11}" = --backend/cpu
test "${12}" = --orbit-library
test "${14}" = --complete-structures
test "${15}" = --guided
if [ "$TEST_ENGINE" = "sheets" ]; then
  test "$#" = 17
  test "${16}" = --separate-priors
  test "${17}" = --photo-sheets
elif [ "${JINGGOU_SEPARATE_PRIORS-}" = 1 ]; then
  test "$#" = 16
  test "${16}" = --separate-priors
else
  test "$#" = 15
fi
test -z "${BRUSH_PHOTO_TARGETS-}"
echo "features 4"
case "$TEST_ENGINE" in
failure) echo "GPS insufficient" >&2; exit 9;;
cancel) sleep 30 & echo "OpenMVS PatchMatch (cpu)"; wait; exit 8;;
esac
echo "OpenMVS PatchMatch (cpu)"
echo fusion
echo surface
echo "Brush 多视深度训练"
echo "Refine iter 85, 20 splats"
echo "structure"
mkdir "$5"
cd "$5"
for f in model.glb model.spz model.ply observed.glb observed.ply inferred.ply; do echo stub > "$f"; done
printf '%072d' 0 > surface.bin
echo '` + combinedTiles + `' > tileset.json
echo '` + observedTiles + `' > observed.json
if [ "$TEST_ENGINE" = "sheets" ]; then
  echo '` + sheetTestReport() + `' > conversion-report.json
else
  echo '` + openMVSReport + `' > conversion-report.json
fi
`
	for _, file := range []string{"driver", "DensifyPointCloud", "InterfaceCOLMAP", "visibility"} {
		if err := os.WriteFile(filepath.Join(dir, file), []byte(script), 0700); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("JINGGOU_PYTHON", exe)
	t.Setenv("JINGGOU_BRUSH", exe)
	t.Setenv("JINGGOU_COLMAP", "")
	t.Setenv("JINGGOU_OPENMVS_BIN", dir)
	t.Setenv("JINGGOU_ORBIT_LIBRARY", filepath.Join(dir, "visibility"))
	t.Setenv("JINGGOU_OPENMVS_BACKEND", "cpu")
	t.Setenv("JINGGOU_BRUSH_GUIDED", "1")
	t.Setenv("JINGGOU_SEPARATE_PRIORS", "1")
	t.Setenv("JINGGOU_PHOTO_SHEETS", "")
	t.Setenv("BRUSH_PHOTO_TARGETS", "external/targets")
	r, err := Discover(dir)
	if err != nil || !slices.Equal(r.Engines(), []string{jobs.GaussianOpenMVS, jobs.GaussianBrush}) {
		t.Fatalf("discovery: %v, %v", r, err)
	}
	for _, outcome := range []string{"success", "sheets", "failure", "cancel"} {
		t.Run(outcome, func(t *testing.T) {
			engine := r
			if outcome == "cancel" || outcome == "sheets" {
				t.Setenv("JINGGOU_SEPARATE_PRIORS", "")
				if outcome == "sheets" {
					t.Setenv("JINGGOU_BRUSH_GUIDED", "0")
					t.Setenv("JINGGOU_PHOTO_SHEETS", "1")
				}
				var err error
				engine, err = Discover(dir)
				if err != nil {
					t.Fatal(err)
				}
			}
			t.Setenv("TEST_ENGINE", outcome)
			parent := t.TempDir()
			s := &recordingSink{}
			spec := jobs.Spec{Type: jobs.Gaussian, Input: dir, Output: filepath.Join(parent, "成品 result"), Quality: "full", GaussianEngine: jobs.GaussianOpenMVS}
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			var sink jobs.Sink = s
			if outcome == "cancel" {
				sink = cancelAtMatching{s, cancel}
			}
			start := time.Now()
			result, err := engine.Reconstruct(ctx, spec, sink)
			files, readErr := os.ReadDir(parent)
			if readErr != nil {
				t.Fatal(readErr)
			}
			if outcome == "success" || outcome == "sheets" {
				if err != nil || result.ExitCode != 0 || len(files) != 1 || files[0].Name() != filepath.Base(spec.Output) ||
					s.done != 4200 || !slices.Equal(s.stages, []string{"prepare", "features", "multiview", "fusion", "surface", "train", "structure", "export"}) {
					t.Fatalf("failed to publish %v %v %v", files, err, s)
				}
				return
			}
			if result.ExitCode == 0 || err == nil || len(files) != 0 {
				t.Fatalf("bad failure cleanup %v %v", files, err)
			}
			if outcome == "failure" && !strings.Contains(err.Error(), "GPS insufficient") {
				t.Fatal(err)
			}
			if outcome == "cancel" && (!errors.Is(err, context.Canceled) || time.Since(start) > 5*time.Second) {
				t.Fatalf("driver and child should both exit promptly on cancellation: %v", err)
			}
		})
	}
	t.Setenv("JINGGOU_ORBIT_LIBRARY", filepath.Join(dir, "missing"))
	r, err = Discover(dir)
	if err != nil || r.OpenMVSError() == "" || !slices.Equal(r.Engines(), []string{jobs.GaussianBrush}) {
		t.Fatalf("missing visibility runtime: %v, %v", r, err)
	}
}

func TestDiscoverAndRunColmapCUDABrush(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX script fixtures")
	}
	dir := filepath.Join(t.TempDir(), "轻量 CUDA")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	driver, argument := filepath.Join(dir, "driver"), filepath.Join(dir, "argv.txt")
	const driverScript = `#!/bin/sh
set -eu
if [ "$1" = "--help" ]; then echo "--growth-stop-iter --match-alpha-weight"; exit 0; fi
if [ "$2" = "-c" ]; then
  # Simulate lightweight Python env: no torch/gsplat, only requirements.txt + orbit_visibility.
  case "$3" in
    *gsplat*) exit 1 ;;
    *) exit 0 ;;
  esac
fi
printf '%s\n' "$@" > "$ARGV_FILE"
exit 7
`
	const colmapScript = `#!/bin/sh
set -eu
if [ "$1" = "patch_match_stereo" ] && [ "$2" = "-h" ]; then
  echo "  --PatchMatchStereo.geom_consistency arg (=1)"
  exit 0
fi
exit 1
`
	const cpuColmapScript = `#!/bin/sh
set -eu
echo "PatchMatchStereo.geom_consistency (compiled without CUDA)"
`
	for name, body := range map[string]string{
		"driver":     driverScript,
		"visibility": driverScript,
		"colmap":     colmapScript,
		"colmap-cpu": cpuColmapScript,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0700); err != nil {
			t.Fatal(err)
		}
	}
	colmap := filepath.Join(dir, "colmap")
	t.Setenv("JINGGOU_PYTHON", driver)
	t.Setenv("JINGGOU_BRUSH", driver)
	t.Setenv("JINGGOU_OPENMVS_BIN", "")
	t.Setenv("JINGGOU_OPENMVS_BACKEND", "")
	t.Setenv("JINGGOU_MVS_TOOL", "")
	t.Setenv("JINGGOU_MVS_SOURCE", mvsColmapCUDA)
	t.Setenv("JINGGOU_MVS_BACKEND", "")
	t.Setenv("JINGGOU_COLMAP", colmap)
	t.Setenv("JINGGOU_ORBIT_LIBRARY", filepath.Join(dir, "visibility"))
	t.Setenv("JINGGOU_BRUSH_GUIDED", "1")
	t.Setenv("JINGGOU_SEPARATE_PRIORS", "")
	t.Setenv("JINGGOU_PHOTO_SHEETS", "")
	t.Setenv("ARGV_FILE", argument)

	r, err := Discover(dir)
	if err != nil || r.openMVS == nil {
		t.Fatalf("discovery failed: %v %v (openmvsErr=%q)", r.openMVS, err, r.OpenMVSError())
	}
	// Lightweight mode must discover even when PyTorch/gsplat (r.colmap CUDA engine) is absent.
	if r.colmap != "" {
		t.Fatalf("expected legacy gsplat CUDA engine disabled without torch/gsplat, got %q", r.colmap)
	}
	if m := r.openMVS; m.source != mvsColmapCUDA || m.backend != "cuda" || m.tool != colmap || m.bin != "" {
		t.Fatalf("unexpected colmap-cuda runtime: %+v", m)
	}
	spec := jobs.Spec{Type: jobs.Gaussian, Input: dir, Output: filepath.Join(t.TempDir(), "成品"), Quality: "full", GaussianEngine: jobs.GaussianOpenMVS}
	if _, err := r.Reconstruct(t.Context(), spec, &recordingSink{}); err == nil {
		t.Fatal("expected fixture failure exit 7")
	}
	data, err := os.ReadFile(argument)
	if err != nil {
		t.Fatal(err)
	}
	args := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	value := func(flag string) string {
		t.Helper()
		for i := 0; i+1 < len(args); i++ {
			if args[i] == flag {
				return args[i+1]
			}
		}
		t.Fatalf("missing %s in %q", flag, args)
		return ""
	}
	if value("--depth-backend") != mvsColmapCUDA || value("--mvs-tool") != colmap ||
		value("--backend") != "cuda" || slices.Contains(args, "--openmvs-bin") {
		t.Fatalf("unexpected colmap-cuda CLI args: %q", args)
	}

	// Reject a CPU-only COLMAP build cleanly.
	t.Setenv("JINGGOU_COLMAP", filepath.Join(dir, "colmap-cpu"))
	if r, err = Discover(dir); err != nil || r.openMVS != nil || r.OpenMVSError() == "" {
		t.Fatalf("CPU-only COLMAP must be rejected: %v %v %q", r.openMVS, err, r.OpenMVSError())
	}
}
