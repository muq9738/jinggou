package api

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/runner"
)

func TestGaussianEngineSelection(t *testing.T) {
	for _, tt := range []struct {
		name      string
		available []string
		requested string
		disable   bool
		want      string
	}{
		{"CUDA alone", []string{"cuda"}, "", false, "cuda"},
		{"configured OpenMVS", []string{"openmvs", "brush", "cuda"}, "", false, "openmvs"},
		{"explicit OpenMVS", []string{"brush", "openmvs"}, "openmvs", false, "openmvs"},
		{"legacy terrain with OpenMVS", []string{"openmvs", "brush"}, "", true, "brush"},
		{"OpenMVS rejects terrain switch", []string{"openmvs", "brush"}, "openmvs", true, ""},
		{"no OpenMVS fallback", []string{"brush", "cuda"}, "openmvs", false, ""},
		{"preserve default", []string{"brush", "cuda"}, "", false, "brush"},
		{"explicit CUDA", []string{"brush", "cuda"}, "cuda", false, "cuda"},
		{"explicit brush", []string{"cuda", "brush"}, "brush", false, "brush"},
		{"legacy terrain", []string{"cuda", "brush"}, "", true, "brush"},
		{"mac compatibility", []string{"brush"}, "", false, "brush"},
		{"no fallback", []string{"brush"}, "cuda", false, ""},
		{"bad choice", []string{"cuda", "brush"}, "unknown", false, ""},
		{"terrain is brush only", []string{"cuda", "brush"}, "cuda", true, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			server, manager := newTestServer(t, Options{Runner: stubFeatures{runner.Features{
				Available: true, GaussianAvailable: true, GaussianEngines: tt.available,
			}}})
			status, payload := postJSON(t, server.URL+"/api/gaussian/jobs", map[string]any{
				"input": sampleInput(t), "output": t.TempDir(), "disableTerrain": tt.disable,
				"gaussianEngine": tt.requested,
			})
			if tt.want == "" {
				if status != 400 || len(manager.ListQueue(jobs.Gaussian)) != 0 {
					t.Fatalf("queued invalid engine request %d %v", status, payload)
				}
			} else if status != 201 || payload["spec"].(map[string]any)["gaussianEngine"] != tt.want {
				t.Fatalf("expected %s, got %d %v", tt.want, status, payload)
			}
		})
	}
}

type layeredTestRunner struct{}

func (layeredTestRunner) Convert(_ context.Context, spec jobs.Spec, _ jobs.Control, _ jobs.Sink) (jobs.Result, error) {
	for name, data := range map[string]string{
		"observed.json": `{"root":{"content":{"uri":"observed.glb"}}}`,
		"observed.glb":  "glTF-base", "model.glb": "glTF-both", "surface.bin": "surface",
	} {
		if err := os.WriteFile(filepath.Join(spec.Output, name), []byte(data), 0600); err != nil {
			return jobs.Result{}, err
		}
	}
	return jobs.Result{Report: []byte(`{"layers":{"observed":7,"inferred":3,"useForMeasurement":false}}`)}, nil
}

func TestOpenMVSJobAPI(t *testing.T) {
	manager, err := jobs.New(jobs.Config{Runner: layeredTestRunner{}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(manager.Close)
	server, _ := newTestServer(t, Options{Manager: manager, Runner: stubFeatures{runner.Features{
		Available: true, GaussianAvailable: true, GaussianEngines: []string{"openmvs", "brush"},
	}}})
	url := server.URL + "/api/gaussian/jobs"
	spec := map[string]string{"input": sampleInput(t), "output": t.TempDir()}
	status, created := postJSON(t, url, spec)
	if status != 201 || created["spec"].(map[string]any)["quality"] != "full" {
		t.Fatalf("default OpenMVS job: %d %v", status, created)
	}
	id := created["id"].(string)
	waitManagerState(t, manager, id, jobs.StateSucceeded)
	jobURL := url + "/" + id
	_, job := getJSON(t, jobURL)
	layers := job["report"].(map[string]any)["layers"].(map[string]any)
	if layers["inferred"] != float64(3) || layers["useForMeasurement"] != false {
		t.Fatalf("layer report lost: %v", job)
	}
	for name, prefix := range map[string]string{"observed.glb": "glTF-base", "model.glb": "glTF-both", "surface.bin": "surface", "observed.json": "{"} {
		resp, err := http.Get(jobURL + "/tiles/" + name)
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(io.LimitReader(resp.Body, int64(len(prefix))))
		resp.Body.Close()
		if err != nil || resp.StatusCode != 200 || string(body) != prefix {
			t.Fatalf("could not serve %s: %v %d %q", name, err, resp.StatusCode, body)
		}
	}
	spec["gaussianEngine"] = "openmvs"
	spec["quality"] = "quick"
	spec["output"] = t.TempDir()
	if status, _ := postJSON(t, url, spec); status != 400 {
		t.Fatalf("unexpected quick OpenMVS job: %d", status)
	}
	delete(spec, "gaussianEngine")
	status, created = postJSON(t, url, spec)
	if status != 201 || created["spec"].(map[string]any)["gaussianEngine"] != "brush" {
		t.Fatalf("older client: %d %v", status, created)
	}
	waitManagerState(t, manager, created["id"].(string), jobs.StateSucceeded)
}

func TestMeshDirectMP4JobAPI(t *testing.T) {
	mp4 := filepath.Join(t.TempDir(), "flight.mp4")
	if err := os.WriteFile(mp4, []byte("mp4"), 0644); err != nil {
		t.Fatal(err)
	}
	// Without FFmpeg -> 400
	serverNoFF, _ := newTestServer(t, Options{Runner: stubFeatures{runner.Features{
		Available: true, GaussianAvailable: true, GaussianEngines: []string{jobs.GaussianMesh, jobs.GaussianBrush},
	}}})
	status, _ := postJSON(t, serverNoFF.URL+"/api/gaussian/jobs", map[string]any{
		"input": mp4, "output": t.TempDir(), "gaussianEngine": jobs.GaussianMesh,
	})
	if status != 400 {
		t.Fatalf("expected 400 without FFmpeg, got %d", status)
	}
	// With FFmpeg + mesh engine -> 201 and preserves textureEnhance
	server, manager := newTestServer(t, Options{
		FFmpeg: "/fake/ffmpeg",
		Runner: stubFeatures{runner.Features{
			Available: true, GaussianAvailable: true, GaussianEngines: []string{jobs.GaussianMesh, jobs.GaussianBrush},
		}},
	})
	status, payload := postJSON(t, server.URL+"/api/gaussian/jobs", map[string]any{
		"input": mp4, "output": t.TempDir(), "textureEnhance": jobs.TextureEnhanceUpscale,
	})
	if status != 201 {
		t.Fatalf("expected 201 for direct MP4 mesh job, got %d %v", status, payload)
	}
	spec := payload["spec"].(map[string]any)
	if spec["gaussianEngine"] != jobs.GaussianMesh || spec["textureEnhance"] != jobs.TextureEnhanceUpscale {
		t.Fatalf("unexpected spec: %v", spec)
	}
	// Explicit non-mesh engine with MP4 -> 400
	status, _ = postJSON(t, server.URL+"/api/gaussian/jobs", map[string]any{
		"input": mp4, "output": t.TempDir(), "gaussianEngine": jobs.GaussianBrush,
	})
	if status != 400 || len(manager.ListQueue(jobs.Gaussian)) != 1 {
		t.Fatalf("brush engine must reject MP4 input: status=%d count=%d", status, len(manager.ListQueue(jobs.Gaussian)))
	}
}
