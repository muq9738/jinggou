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

const trainingReport = `{"engine":"cuda","quality":"quick","steps":3000,"shDegree":0,"splats":10,
"mvs":{"count":8,"seeds":10,"inputPoints":10,"fusionViews":4},
"training":{"device":"test","steps":3000,"shDegree":0,"splats":10,"supervisedViews":4,"depthUpdates":10,"normalUpdates":10}}`

func TestDefaultEngineOrder(t *testing.T) {
	r := Runtime{brush: "brush", colmap: "colmap"}
	if !slices.Equal(r.Engines(), []string{jobs.GaussianBrush, jobs.GaussianCUDA}) {
		t.Fatalf("unexpected engines %v", r.Engines())
	}
}

func TestCUDAPlanAdaptiveBudget(t *testing.T) {
	steps, splats, mvs := cudaPlan("standard", presets["standard"], 50)
	if steps != 6000 || splats != 1000000 || mvs != 1440 {
		t.Fatalf("50-photo standard plan: got (%d, %d, %d)", steps, splats, mvs)
	}
	steps, splats, mvs = cudaPlan("standard", presets["standard"], 200)
	if steps != 10000 || splats != 1000000 || mvs != 1440 {
		t.Fatalf("200-photo standard plan: got (%d, %d, %d)", steps, splats, mvs)
	}
	steps, splats, mvs = cudaPlan("quick", presets["quick"], 0)
	if steps != 3000 || splats != 250000 || mvs != 1024 {
		t.Fatalf("fallback quick plan: got (%d, %d, %d)", steps, splats, mvs)
	}
}

func TestCheckCUDAOutput(t *testing.T) {
	output := t.TempDir()
	write := func(name, body string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(output, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	check := func(ok bool) {
		t.Helper()
		if err := checkCUDAOutput(output, presets["quick"]); (err == nil) != ok {
			t.Fatalf("expected success=%v, got %v", ok, err)
		}
	}
	write("conversion-report.json", trainingReport)
	write("tileset.json", `{"asset":{},"root":{}}`)
	check(true)
	write("surface.bin", strings.Repeat("a", 8*36))
	check(false)
	transform := `[1,0,0,0,0,1,0,0,0,0,1,0,6400000,0,0,1]`
	report := strings.TrimSuffix(trainingReport, "}") + `,"measurePoints":8,"georeference":{"transform":` + transform + `}}`
	write("conversion-report.json", report)
	check(false)
	tiles := `{"asset":{"extras":{"mvsSurface":{"version":1,"count":8}}},"root":{"transform":` + transform + `}}`
	write("tileset.json", tiles)
	check(true)
	for _, bad := range []string{
		strings.Replace(report, "6400000", "6400001", 1),
		strings.Replace(report, `"normalUpdates":10`, `"normalUpdates":0`, 1),
		strings.Replace(report, `"depthUpdates":10`, `"depthUpdates":0`, 1),
		strings.Replace(report, `"supervisedViews":4`, `"supervisedViews":2`, 1),
		strings.Replace(report, "cuda", "brush", 1),
	} {
		write("conversion-report.json", bad)
		check(false)
	}
	write("conversion-report.json", report)
	write("surface.bin", strings.Repeat("a", 8*36-1))
	check(false)
}

type recordingSink struct {
	stages []string
	done   int
}

func (s *recordingSink) Progress(p jobs.Progress) {
	if p.Stage == "train" {
		s.done = p.Done
	}
	if len(s.stages) == 0 || s.stages[len(s.stages)-1] != p.Stage {
		s.stages = append(s.stages, p.Stage)
	}
}
func (*recordingSink) Log(string, string) {}

// Stand-ins exercise the actual command boundaries, argument order, staging,
// cancellation and publication. This is not a CUDA hardware test.
func TestCUDATaskLifecycle(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX executable fixture")
	}
	dir := filepath.Join(t.TempDir(), "引擎 路径")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	exe := filepath.Join(dir, "worker")
	script := `#!/bin/sh
set -eu
if [ "$1" = patch_match_stereo ]; then
  if [ "$2" = -h ]; then echo PatchMatchStereo.geom_consistency; exit 0; fi
  test "$3" = dataset
  test -f prepared
  touch matched
  exit 0
fi
if [ "$2" = -c ]; then exit 0; fi
test "$1" = -I
shift 5
test -f "$1"
case "$1/$2" in
cuda_train.py/--check)
  case "$TEST_DEVICE" in
  missing) echo "missing CUDA" >&2; exit 2;;
  wait) exec sleep 60;;
  esac
  touch checked;;
prepare.py/*)
  test -f checked
  test "$6" = --patch-match
  test ! -e stereo.py
  touch prepared;;
cuda_pipeline.py/fuse)
  test -f matched
  test "$3" = 250000
  echo fusion
  echo surface
  touch fused;;
cuda_train.py/.)
  test -f fused
  test "$3/$4/$5" = 3000/1280/0
  echo train 3000
  touch trained;;
cuda_pipeline.py/export)
  test -f trained
  test "$3/$4/$5" = quick/3000/0
  mkdir output
  for x in model.glb model.ply model.spz; do echo fixture > "output/$x"; done
  echo '{"asset":{},"root":{}}' > output/tileset.json
  echo '` + trainingReport + `' > output/conversion-report.json;;
*) exit 9;;
esac
`
	if err := os.WriteFile(exe, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("JINGGOU_PYTHON", exe)
	t.Setenv("JINGGOU_BRUSH", filepath.Join(dir, "absent"))
	t.Setenv("JINGGOU_COLMAP", exe)
	r, err := Discover(dir)
	if err != nil || !slices.Equal(r.Engines(), []string{"cuda"}) {
		t.Fatalf("CUDA-only discovery: %v, %v", r, err)
	}
	for _, state := range []string{"missing", "wait", "ready"} {
		t.Run(state, func(t *testing.T) {
			t.Setenv("TEST_DEVICE", state)
			parent := t.TempDir()
			s := &recordingSink{}
			spec := jobs.Spec{Input: dir, Output: filepath.Join(parent, "结果 results"), Quality: "quick", GaussianEngine: jobs.GaussianCUDA}
			timeout := 5 * time.Second
			if state == "wait" {
				timeout = 150 * time.Millisecond
			}
			ctx, cancel := context.WithTimeout(context.Background(), timeout)
			defer cancel()
			result, err := r.Reconstruct(ctx, spec, s)
			files, readErr := os.ReadDir(parent)
			if readErr != nil {
				t.Fatal(readErr)
			}
			if state != "ready" {
				if err == nil || result.ExitCode == 0 || len(files) != 0 {
					t.Fatalf("published failed job %v %v", files, err)
				}
				if state == "wait" && !errors.Is(err, context.DeadlineExceeded) {
					t.Fatal(err)
				}
				if state == "missing" && !strings.Contains(err.Error(), "missing CUDA") {
					t.Fatal(err)
				}
				return
			}
			if err != nil || result.ExitCode != 0 || len(files) != 1 || files[0].Name() != filepath.Base(spec.Output) ||
				s.done != 3000 || !slices.Equal(s.stages, []string{"gpu", "prepare", "patchmatch", "fusion", "surface", "train", "export"}) {
				t.Fatalf("progress or publish failure %v %v %v", err, files, s)
			}
		})
	}
}
