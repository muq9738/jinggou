package jobs

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// orthoRunner publishes tiles and an orthophoto the way the converter does.
type orthoRunner struct{ status string }

func (r orthoRunner) Convert(_ context.Context, spec Spec, _ Control, _ Sink) (Result, error) {
	dir := filepath.Join(spec.Output, "orthophoto")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return Result{}, err
	}
	for _, name := range []string{"orthophoto.tif", "orthophoto.tfw", "orthophoto.prj", "../tileset.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0o644); err != nil {
			return Result{}, err
		}
	}
	report := `{"glbs":1,"orthophoto":{"status":"` + r.status + `","uri":"orthophoto/orthophoto.tif","worldFileUri":"orthophoto/orthophoto.tfw","projectionUri":"orthophoto/orthophoto.prj","width":4}}`
	return Result{Report: json.RawMessage(report)}, nil
}

func TestOrthophotoIsExportedToItsOwnDirectory(t *testing.T) {
	manager, err := New(Config{Runner: orthoRunner{status: "complete"}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	root := t.TempDir()
	out, ortho := filepath.Join(root, "out"), filepath.Join(root, "ortho")
	if err := os.Mkdir(ortho, 0o755); err != nil { // an empty existing directory is accepted
		t.Fatal(err)
	}
	job, err := manager.Submit(Spec{Input: newInput(t), Output: out, OrthophotoOutput: ortho})
	if err != nil {
		t.Fatal(err)
	}
	job = waitFor(t, manager, job.ID, StateSucceeded)
	if _, err := os.Stat(filepath.Join(out, "orthophoto")); !os.IsNotExist(err) {
		t.Fatalf("3D Tiles output still holds the orthophoto: %v", err)
	}
	if _, err := os.Stat(filepath.Join(out, "tileset.json")); err != nil {
		t.Fatal(err)
	}
	var report struct {
		Orthophoto map[string]any `json:"orthophoto"`
	}
	if err := json.Unmarshal(job.Report, &report); err != nil {
		t.Fatal(err)
	}
	for key, name := range map[string]string{"uri": "orthophoto.tif", "worldFileUri": "orthophoto.tfw", "projectionUri": "orthophoto.prj"} {
		want := filepath.Join(ortho, name)
		if report.Orthophoto[key] != want {
			t.Fatalf("%s = %v, want %s", key, report.Orthophoto[key], want)
		}
		if data, err := os.ReadFile(want); err != nil || string(data) != name {
			t.Fatalf("%s: %q %v", want, data, err)
		}
	}
	if report.Orthophoto["directory"] != ortho || report.Orthophoto["status"] != "complete" || report.Orthophoto["width"] != 4.0 {
		t.Fatalf("report = %v", report.Orthophoto)
	}
}

func TestMeshOrthophotoOutput(t *testing.T) {
	manager, err := New(Config{Runner: orthoRunner{status: "complete"}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	root := t.TempDir()
	spec := Spec{Type: Gaussian, GaussianEngine: GaussianMesh, Input: newInput(t), Output: filepath.Join(root, "mesh")}
	for _, dir := range []string{spec.Input, filepath.Join(spec.Output, "ortho")} {
		spec.OrthophotoOutput = dir
		if _, err := normalize(spec); err == nil {
			t.Fatalf("accepted overlapping orthophoto output %s", dir)
		}
	}
	spec.OrthophotoOutput = filepath.Join(root, "ortho")
	job, err := manager.Submit(spec)
	if err != nil {
		t.Fatal(err)
	}
	job = waitFor(t, manager, job.ID, StateSucceeded)
	if _, err := os.Stat(filepath.Join(spec.OrthophotoOutput, "orthophoto.tif")); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(spec.Output, "conversion-report.json"))
	if err != nil || string(data) != string(job.Report) {
		t.Fatalf("mesh report not updated after moving orthophoto: %v", err)
	}
	spec.GaussianEngine = GaussianBrush
	if _, err := normalize(spec); err == nil {
		t.Fatal("accepted separate orthophoto for Brush")
	}
}

func TestOrthophotoOutputValidation(t *testing.T) {
	manager, err := New(Config{Runner: orthoRunner{status: "complete"}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	input := newInput(t)
	root := t.TempDir()
	out := filepath.Join(root, "out")
	filled := filepath.Join(root, "filled")
	if err := os.MkdirAll(filled, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(filled, "old.tif"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	for name, spec := range map[string]Spec{
		"inside output":  {Input: input, Output: out, OrthophotoOutput: filepath.Join(out, "ortho")},
		"inside input":   {Input: input, Output: out, OrthophotoOutput: filepath.Join(input, "ortho")},
		"not empty":      {Input: input, Output: out, OrthophotoOutput: filled},
		"other job type": {Type: VideoFrames, Input: input, Output: out, OrthophotoOutput: filepath.Join(root, "o")},
	} {
		if _, err := manager.Submit(spec); err == nil {
			t.Fatalf("%s: accepted", name)
		}
	}
	// Overwrite clears a previous orthophoto, as it does for the tiles output.
	job, err := manager.Submit(Spec{Input: input, Output: out, OrthophotoOutput: filled, Overwrite: true})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, job.ID, StateSucceeded)
	if _, err := os.Stat(filepath.Join(filled, "old.tif")); !os.IsNotExist(err) {
		t.Fatal("old orthophoto survived overwrite")
	}
}

func TestFailedOrthophotoStaysPutAndIsReported(t *testing.T) {
	spec := Spec{Output: t.TempDir(), OrthophotoOutput: filepath.Join(t.TempDir(), "ortho")}
	raw := json.RawMessage(`{"orthophoto":{"status":"failed","error":"x"}}`)
	got, err := separateOrthophoto(spec, raw)
	if err != nil || string(got) != string(raw) {
		t.Fatalf("got %s, %v", got, err)
	}
	// A move that cannot happen marks the orthophoto failed without failing the tiles.
	got, err = separateOrthophoto(spec, json.RawMessage(`{"orthophoto":{"status":"complete","uri":"orthophoto/orthophoto.tif"}}`))
	if err == nil || !strings.Contains(string(got), `"status":"failed"`) || !strings.Contains(string(got), "无法移到单独目录") {
		t.Fatalf("got %s, %v", got, err)
	}
}

// A separate orthophoto directory is cleared on overwrite and filled when the job ends, so it
// may not touch any directory of a job still in progress, in either direction.
func TestOrthophotoOutputAvoidsRunningJobs(t *testing.T) {
	release := make(chan struct{})
	manager, err := New(Config{Runner: &fakeRunner{release: release}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	defer close(release)
	root := t.TempDir()
	busyInput := newInput(t)
	busy, err := manager.Submit(Spec{Input: busyInput, Output: filepath.Join(root, "shared", "busy-out"), OrthophotoOutput: filepath.Join(root, "busy-ortho")})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, busy.ID, StateRunning)
	inside := filepath.Join(busyInput, "ortho")
	if err := os.Mkdir(inside, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, spec := range map[string]Spec{
		"overwrite inside a running input": {Input: newInput(t), Output: filepath.Join(root, "a"), OrthophotoOutput: inside, Overwrite: true},
		"ortho is a running input":         {Input: newInput(t), Output: filepath.Join(root, "b"), OrthophotoOutput: busyInput, Overwrite: true},
		"ortho holds a running output":     {Input: newInput(t), Output: filepath.Join(root, "c"), OrthophotoOutput: filepath.Join(root, "shared"), Overwrite: true},
		"ortho inside a running ortho":     {Input: newInput(t), Output: filepath.Join(root, "d"), OrthophotoOutput: filepath.Join(root, "busy-ortho", "x")},
		"input inside a running ortho":     {Input: filepath.Join(root, "busy-ortho"), Output: filepath.Join(root, "e")},
		"output inside a running ortho":    {Input: newInput(t), Output: filepath.Join(root, "busy-ortho", "out")},
	} {
		if name == "input inside a running ortho" {
			if err := os.MkdirAll(spec.Input, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(spec.Input, "metadata.xml"), []byte("<ModelMetadata/>"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := manager.Submit(spec); err == nil || !strings.Contains(err.Error(), "占用") {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if _, err := os.Stat(inside); err != nil {
		t.Fatalf("the running job's input was touched: %v", err)
	}
}
