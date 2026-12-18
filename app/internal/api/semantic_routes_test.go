package api

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/muq9738/jinggou/app/internal/gaussian"
	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/runner"
)

func copyFileQuick(t *testing.T, src, dst string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	in, err := os.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		t.Fatal(err)
	}
}

func TestAppendSemanticJobAndQueueIsolation(t *testing.T) {
	server, manager := newTestServer(t, Options{
		Runner: stubFeatures{runner.Features{
			Available:         true,
			GaussianAvailable: true,
			GaussianEngines:   []string{jobs.GaussianMesh},
			SemanticAvailable: true,
		}},
	})

	// Create and finish a mesh job (ordinary path: SemanticAnalysis=false).
	outDir := filepath.Join(t.TempDir(), "mesh-out")
	status, created := postJSON(t, server.URL+"/api/gaussian/jobs", map[string]any{
		"type":           jobs.Gaussian,
		"gaussianEngine": jobs.GaussianMesh,
		"input":          sampleInput(t),
		"output":         outDir,
	})
	if status != 201 {
		t.Fatalf("create mesh job: %d %v", status, created)
	}
	origID := created["id"].(string)
	deadline := time.Now().Add(3 * time.Second)
	for {
		_, j := getJSON(t, server.URL+"/api/gaussian/jobs/"+origID)
		if j["state"] == "succeeded" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("mesh job did not finish: %v", j)
		}
		time.Sleep(5 * time.Millisecond)
	}

	// Cross-queue route must return 404.
	if code, _ := postJSON(t, server.URL+"/api/conversions/jobs/"+origID+"/semantic", nil); code != 404 {
		t.Fatalf("expected 404 on wrong queue, got %d", code)
	}

	// Append semantic analysis on completed job via both /api/gaussian/jobs/... and /api/jobs/...
	code, semResp := postJSON(t, server.URL+"/api/gaussian/jobs/"+origID+"/semantic", map[string]any{
		"backend": "hybrid",
		"export":  true,
	})
	if code != 201 {
		t.Fatalf("append semantic failed: %d %v", code, semResp)
	}
	semID := semResp["id"].(string)
	semSpec := semResp["spec"].(map[string]any)
	if semSpec["gaussianEngine"] != jobs.GaussianSemantic || semSpec["sourceJobId"] != origID || semSpec["semanticAnalysis"] != true {
		t.Fatalf("unexpected appended semantic spec: %v", semSpec)
	}
	deadline = time.Now().Add(3 * time.Second)
	for {
		j, err := manager.Get(semID)
		if err != nil {
			t.Fatal(err)
		}
		if j.State == jobs.StateSucceeded {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("semantic job did not succeed: %+v", j)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestSemanticRoutesEndToEndWithSampleCopy(t *testing.T) {
	evalDir, err := filepath.Abs(filepath.Join("..", "..", "..", ".agent", "semantic-eval", "sample-village"))
	if err != nil {
		t.Fatal(err)
	}
	manifestSrc := filepath.Join(evalDir, "semantic_manifest.json")
	if _, err := os.Stat(manifestSrc); err != nil {
		t.Skip("sample-village semantic eval dataset not present")
	}
	if _, err := gaussian.DiscoverSemantic(t.Context(), "", t.TempDir(), nil); err != nil {
		t.Skipf("semantic python runtime unavailable: %v", err)
	}

	// Create a completed job pointing to an empty jobOut first, then populate its semantic/ subdir.
	jobOut := filepath.Join(t.TempDir(), "sample-village-out")
	semOut := filepath.Join(jobOut, "semantic")

	runnerStub := stubFeatures{runner.Features{
		Available:         true,
		GaussianAvailable: true,
		GaussianEngines:   []string{jobs.GaussianMesh},
		SemanticAvailable: true,
	}}
	server, _ := newTestServer(t, Options{Runner: runnerStub})

	status, created := postJSON(t, server.URL+"/api/gaussian/jobs", map[string]any{
		"type":           jobs.Gaussian,
		"gaussianEngine": jobs.GaussianMesh,
		"input":          sampleInput(t),
		"output":         jobOut,
	})
	if status != 201 {
		t.Fatalf("create job: %d %v", status, created)
	}
	jobID := created["id"].(string)
	deadline := time.Now().Add(3 * time.Second)
	for {
		_, j := getJSON(t, server.URL+"/api/gaussian/jobs/"+jobID)
		if j["state"] == "succeeded" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("job did not complete: %v", j)
		}
		time.Sleep(5 * time.Millisecond)
	}
	for _, name := range []string{
		"semantic_manifest.json",
		"semantic_labels.npy",
		"instance_ids.npy",
		"semantic_confidence.npy",
		"semantic_support_views.npy",
		"splat_semantic_labels.npy",
		"splat_instance_ids.npy",
		"splat_confidence.npy",
	} {
		copyFileQuick(t, filepath.Join(evalDir, name), filepath.Join(semOut, name))
	}

	baseURL := server.URL + "/api/gaussian/jobs/" + jobID + "/semantic"

	// 0) GET /status
	code, stRes := getJSON(t, baseURL+"/status")
	if code != 200 || stRes["hasSemantic"] != true || stRes["runtimeReady"] != true {
		t.Fatalf("GET status failed: %d %v", code, stRes)
	}

	// 1) GET /manifest
	code, manifest := getJSON(t, baseURL+"/manifest")
	if code != 200 || manifest["schema"] != "uavtools.semantic_assets.v1" {
		t.Fatalf("GET manifest failed: %d %v", code, manifest)
	}
	instances := manifest["instances"].([]any)
	initialCount := len(instances)
	if initialCount < 10 {
		t.Fatalf("expected many instances in sample-village, got %d", initialCount)
	}

	// Find two building instances to test merge -> split -> reclassify.
	var bldgIDs []int
	for _, raw := range instances {
		rec := raw.(map[string]any)
		if int(rec["semantic_class_id"].(float64)) == 5 {
			bldgIDs = append(bldgIDs, int(rec["instance_id"].(float64)))
			if len(bldgIDs) == 2 {
				break
			}
		}
	}
	if len(bldgIDs) < 2 {
		t.Fatal("expected at least 2 building instances")
	}

	// 2) GET /points (compact binary stream over 17.4M points)
	resp, err := http.Get(baseURL + "/points?maxPoints=12000")
	if err != nil {
		t.Fatal(err)
	}
	binBytes, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("GET points binary failed: %d %v", resp.StatusCode, err)
	}
	if resp.Header.Get("X-Stride") != "6" || len(binBytes) == 0 || len(binBytes)%24 != 0 {
		t.Fatalf("unexpected binary points headers/size: stride=%s bytes=%d", resp.Header.Get("X-Stride"), len(binBytes))
	}
	x0 := math.Float32frombits(binary.LittleEndian.Uint32(binBytes[0:4]))
	if math.IsNaN(float64(x0)) || math.IsInf(float64(x0), 0) {
		t.Fatalf("invalid float32 in points stream: %v", x0)
	}

	// 3) POST /overrides: merge two buildings
	code, mergeRes := postJSON(t, baseURL+"/overrides", map[string]any{
		"action":       "merge",
		"instance_ids": bldgIDs,
	})
	if code != 200 || mergeRes["status"] != "ok" {
		t.Fatalf("merge override failed: %d %v", code, mergeRes)
	}
	if gotCount := int(mergeRes["instances_total"].(float64)); gotCount != initialCount-1 {
		t.Fatalf("expected instances_total=%d after merge, got %d", initialCount-1, gotCount)
	}

	// 4) POST /overrides: split merged building back into 2 parts
	code, splitRes := postJSON(t, baseURL+"/overrides", map[string]any{
		"action":      "split",
		"instance_id": bldgIDs[0],
		"method":      "principal_axis",
		"parts":       2,
	})
	if code != 200 || splitRes["status"] != "ok" {
		t.Fatalf("split override failed: %d %v", code, splitRes)
	}
	if gotCount := int(splitRes["instances_total"].(float64)); gotCount != initialCount {
		t.Fatalf("expected instances_total=%d after split, got %d", initialCount, gotCount)
	}

	// 5) POST /overrides: reclassify a split instance to roof (6)
	splitIDs := splitRes["operation"].(map[string]any)["summary"].(map[string]any)["result_instance_ids"].([]any)
	secondID := int(splitIDs[1].(float64))
	code, reclassRes := postJSON(t, baseURL+"/overrides", map[string]any{
		"action":      "reclassify",
		"instance_id": secondID,
		"class_id":    6,
	})
	if code != 200 || reclassRes["status"] != "ok" {
		t.Fatalf("reclassify override failed: %d %v", code, reclassRes)
	}

	// Verify semantic_overrides.json & manifest overrides_history contain no custom hashes.
	ovRaw, err := os.ReadFile(filepath.Join(semOut, "semantic_overrides.json"))
	if err != nil {
		t.Fatalf("expected semantic_overrides.json: %v", err)
	}
	for _, forbidden := range []string{"sha256", "md5", "content_hash", "digest"} {
		if strings.Contains(strings.ToLower(string(ovRaw)), forbidden) {
			t.Fatalf("forbidden hash field %q found in semantic_overrides.json", forbidden)
		}
	}

	// 6) POST /export for one instance & GET /files/... to download its exported GLB/PLY.
	code, expRes := postJSON(t, baseURL+"/export", map[string]any{
		"instances": []string{"building_001"},
		"tiles3d":   false,
	})
	if code != 200 {
		t.Fatalf("export failed: %d %v", code, expRes)
	}
	fileResp, err := http.Get(baseURL + "/files/exports/assets/building_001.ply?download=1")
	if err != nil {
		t.Fatal(err)
	}
	plyData, _ := io.ReadAll(fileResp.Body)
	fileResp.Body.Close()
	if fileResp.StatusCode != 200 || len(plyData) == 0 || !strings.HasPrefix(string(plyData), "ply") {
		t.Fatalf("download exported PLY failed: status=%d len=%d", fileResp.StatusCode, len(plyData))
	}

	// 7) POST /export with survey=true -> instant CSV/GeoJSON/DXF ledger generation
	code, surveyRes := postJSON(t, baseURL+"/export", map[string]any{
		"survey": true,
	})
	if code != 200 || surveyRes["survey"] == nil {
		t.Fatalf("survey export failed: %d %v", code, surveyRes)
	}
	for _, rel := range []string{
		"exports/survey/asset_ledger.csv",
		"exports/survey/asset_footprints.geojson",
		"exports/survey/asset_footprints.dxf",
	} {
		fResp, err := http.Get(baseURL + "/files/" + rel + "?download=1")
		if err != nil {
			t.Fatal(err)
		}
		fBytes, _ := io.ReadAll(fResp.Body)
		fResp.Body.Close()
		if fResp.StatusCode != 200 || len(fBytes) == 0 {
			t.Fatalf("download %s failed: status=%d len=%d", rel, fResp.StatusCode, len(fBytes))
		}
	}

	// 8) POST /overrides: undo last reclassify, then reset back to initial count
	code, undoRes := postJSON(t, baseURL+"/overrides", map[string]any{"action": "undo"})
	if code != 200 || undoRes["status"] != "ok" {
		t.Fatalf("undo override failed: %d %v", code, undoRes)
	}
	code, resetRes := postJSON(t, baseURL+"/overrides", map[string]any{"action": "reset"})
	if code != 200 || resetRes["status"] != "ok" || int(resetRes["instances_total"].(float64)) != initialCount {
		t.Fatalf("reset override failed: %d %v", code, resetRes)
	}
}

func TestSemanticRoutesAuthAndMissingRuntime(t *testing.T) {
	server, _ := newTestServer(t, Options{
		Runner: stubFeatures{runner.Features{Available: true, GaussianAvailable: true}},
	})
	req, _ := http.NewRequest(http.MethodGet, server.URL+"/api/jobs/nonexistent/semantic/manifest", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 404 {
		t.Fatalf("expected 404 for missing job, got %d", resp.StatusCode)
	}

	// Verify GaussianRuntime inspects semantic without errors when unauthenticated/authenticated.
	rt := gaussian.NewRuntimeManager("", t.TempDir(), nil)
	defer rt.Close()
	srv2, _ := newTestServer(t, Options{
		Runner:          stubFeatures{runner.Features{Available: true}},
		GaussianRuntime: rt,
		Token:           "tok",
	})
	r, _ := http.NewRequest(http.MethodGet, srv2.URL+"/api/config", nil)
	r.Header.Set("Authorization", "Bearer tok")
	cfgResp, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Fatal(err)
	}
	defer cfgResp.Body.Close()
	if cfgResp.StatusCode != 200 {
		t.Fatalf("config failed: %d", cfgResp.StatusCode)
	}
	var cfg map[string]any
	if err := json.NewDecoder(cfgResp.Body).Decode(&cfg); err != nil {
		t.Fatal(err)
	}
	if _, ok := cfg["semanticAvailable"]; !ok {
		t.Fatal("expected semanticAvailable key in /api/config")
	}
}
