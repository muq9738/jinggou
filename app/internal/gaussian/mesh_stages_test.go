//go:build !windows

package gaussian

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/muq9738/jinggou/app/internal/jobs"
)

// Exercise the production command boundaries without COLMAP or a GPU.
func TestMeshNativeStages(t *testing.T) {
	for _, useTex := range []bool{false, true} {
		work := t.TempDir()
		tool := func(name, body string) string {
			path := filepath.Join(work, name)
			if err := os.WriteFile(path, []byte("#!/bin/sh\nset -eu\n"+body+"\n"), 0700); err != nil {
				t.Fatal(err)
			}
			return path
		}
		m := &meshRuntime{openMVSBin: work}
		tool("InterfaceCOLMAP", `test "$1" = -i && test "$3" = -o`)
		tool("DensifyPointCloud", `case "$*" in *"--number-views 8"*"--number-views-fuse 2"*"--postprocess-dmaps 1"*"--crop-to-roi 0"*"--tower-mode 0"*"--sub-scene-area 10000"*) touch scene_dense.ply;; *) exit 1;; esac`)
		tool("ReconstructMesh", `case "$*" in *"--remove-spurious 15"*"--close-holes 15"*"--smooth 1"*) touch scene_mesh.ply;; *) exit 1;; esac`)
		want := []string{"prepare", "densify", "reconstruct"}
		if useTex {
			m.meshPolish = tool("polish", `case "$*" in *"--normal-sigma-deg 20.0"*"--iterations 4"*"--vertex-iterations 8"*"--max-disp 0.04"*) touch "$4";; *) exit 1;; esac`)
			m.texrecon = tool("texrecon", `test -f "$2"; case "$*" in *"-o gauss_damping"*) touch "$3.obj";; *) exit 1;; esac`)
			want = append(want, "polish")
		} else {
			tool("TextureMesh", `test -f "$4"; touch scene_textured.obj`)
		}
		want = append(want, "texture", "export")
		r := Runtime{mesh: m, python: tool("python", `test "$9" = 4000; test -n "$OMP_NUM_THREADS"; case ":$PATH:" in *":`+work+`:"*) ;; *) exit 1;; esac; echo '{"registered":210,"gpuFeatures":true}' > "$8/scene.json"`), Converter: tool("converter", `case "$1" in
 --tex-scene) echo '{"exported":210}';;
 --mesh-to-osgb) test -f "$2"; test -f "$5"; mkdir "$3" "$7"; echo '{"pcd":{}}';;
 *) mkdir "$2"; echo '{"preview":{"status":"complete"},"orthophoto":{"status":"complete"}}' > "$2/conversion-report.json";;
esac`)}
		var got []string
		if err := r.reconstructMesh(t.Context(), jobs.Spec{Input: "photos"}, &recordingSink{}, work, func(s string) { got = append(got, s) }); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatal(got)
		}
		data, err := os.ReadFile(filepath.Join(work, "output", "conversion-report.json"))
		if err != nil {
			t.Fatal(err)
		}
		var result struct {
			Polished     bool
			MeshFaceCap  int
			CameraExport map[string]int
		}
		if json.Unmarshal(data, &result) != nil || result.Polished != useTex || result.MeshFaceCap != 2000000 || (result.CameraExport["exported"] == 210) != useTex {
			t.Fatal(string(data))
		}
	}
}

// A failing tool reports its exit code and the last 20 output lines.
func TestMeshStageFailureTail(t *testing.T) {
	work := t.TempDir()
	write := func(name, body string) string {
		path := filepath.Join(work, name)
		if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body+"\n"), 0700); err != nil {
			t.Fatal(err)
		}
		return path
	}
	write("InterfaceCOLMAP", "true")
	write("DensifyPointCloud", "true")
	write("ReconstructMesh", `for i in $(seq 1 25); do echo "line $i"; done; exit 3`)
	r := Runtime{mesh: &meshRuntime{openMVSBin: work}, python: write("python", `echo '{"registered":10}' > "$8/scene.json"`)}
	err := r.reconstructMesh(t.Context(), jobs.Spec{Input: "photos"}, &recordingSink{}, work, func(string) {})
	if err == nil {
		t.Fatal("expected failure")
	}
	msg := err.Error()
	if !strings.Contains(msg, "退出码 3") || !strings.Contains(msg, "line 6\n") || !strings.Contains(msg, "line 25") || strings.Contains(msg, "line 5\n") {
		t.Fatal(msg)
	}
}

func TestMeshVideoTextureEnhanceStageAndBudget(t *testing.T) {
	work := t.TempDir()
	tool := func(name, body string) string {
		path := filepath.Join(work, name)
		if err := os.WriteFile(path, []byte("#!/bin/sh\nset -eu\n"+body+"\n"), 0700); err != nil {
			t.Fatal(err)
		}
		return path
	}
	m := &meshRuntime{
		openMVSBin: work,
		meshPolish: tool("polish", `touch "$4"`),
		texrecon:   tool("texrecon", `test -f "$2"; case "$*" in *"-o gauss_clamping"*) touch "$3.obj";; *) echo "bad texrecon args: $*"; exit 1;; esac`),
	}
	tool("InterfaceCOLMAP", `true`)
	// Verify video sequence with 210 frames keeps 3200 px MVS resolution and uses 12-view / 3-view fusion.
	tool("DensifyPointCloud", `case "$*" in *"--max-resolution 3200"*"--number-views 12"*"--number-views-fuse 3"*"--crop-to-roi 0"*) touch scene_dense.ply;; *) echo "bad args: $*"; exit 1;; esac`)
	tool("ReconstructMesh", `touch scene_mesh.ply`)
	r := Runtime{
		mesh: m,
		python: tool("python", `
case "$6" in
  *prepare.py)
    echo '{"registered":210,"gpuFeatures":true,"videoFrames":true,"matchingStrategy":"video-sequential+spatial"}' > "$8/scene.json"
    ;;
  *tex_enhance.py)
    case "$*" in
      *"--mode standard"*) echo '{"applied":true,"mode":"standard","inputViews":210,"keptViews":198,"droppedBlurryViews":12,"enhancedViews":18,"skippedSharpViews":180,"upscaledViews":0,"scale":1}';;
      *) echo "unexpected enhance args: $*" >&2; exit 1;;
    esac
    ;;
  *) exit 1;;
esac`),
		Converter: tool("converter", `case "$1" in
 --tex-scene) mkdir -p "$3"; echo '{"exported":210}';;
 --mesh-to-osgb) mkdir "$3" "$7"; echo '{"pcd":{}}';;
 *) mkdir "$2"; echo '{"preview":{"status":"complete"},"orthophoto":{"status":"complete"}}' > "$2/conversion-report.json";;
esac`),
	}
	var got []string
	spec := jobs.Spec{Input: "frames"}
	if err := r.reconstructMesh(t.Context(), spec, &recordingSink{}, work, func(s string) { got = append(got, s) }); err != nil {
		t.Fatal(err)
	}
	want := []string{"prepare", "densify", "reconstruct", "polish", "enhance", "texture", "export"}
	if !slices.Equal(got, want) {
		t.Fatalf("stages = %v, want %v", got, want)
	}
	data, err := os.ReadFile(filepath.Join(work, "output", "conversion-report.json"))
	if err != nil {
		t.Fatal(err)
	}
	var report struct {
		VideoFrames      bool           `json:"videoFrames"`
		MatchingStrategy string         `json:"matchingStrategy"`
		TextureEnhance   map[string]any `json:"textureEnhance"`
		Densify          map[string]int `json:"densify"`
	}
	if err := json.Unmarshal(data, &report); err != nil {
		t.Fatal(err)
	}
	if !report.VideoFrames || report.MatchingStrategy != "video-sequential+spatial" || report.Densify["resolution"] != 3200 || report.Densify["number_views"] != 12 || report.Densify["fuse_views"] != 3 {
		t.Fatalf("unexpected report: %s", string(data))
	}
	if report.TextureEnhance["applied"] != true || report.TextureEnhance["mode"] != "standard" || report.TextureEnhance["droppedBlurryViews"] != float64(12) {
		t.Fatalf("missing textureEnhance stats: %s", string(data))
	}
}

func TestMeshDirectMP4RequiresFFmpeg(t *testing.T) {
	mp4 := filepath.Join(t.TempDir(), "flight.mp4")
	if err := os.WriteFile(mp4, []byte("fake"), 0600); err != nil {
		t.Fatal(err)
	}
	r := Runtime{mesh: &meshRuntime{openMVSBin: t.TempDir()}}
	err := r.reconstructMesh(t.Context(), jobs.Spec{Input: mp4, GaussianEngine: jobs.GaussianMesh}, &recordingSink{}, t.TempDir(), func(string) {})
	if err == nil || !strings.Contains(err.Error(), "FFmpeg") {
		t.Fatalf("expected FFmpeg error, got %v", err)
	}
}
