package gaussian

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

func TestMeshBudgetAndBackend(t *testing.T) {
	for _, c := range [][3]int{{50, 3200, 650000}, {120, 3200, 1560000}, {150, 2560, 1950000}, {300, 2560, 2000000}} {
		if res, faces := meshPresets["standard"].budget(c[0]); res != c[1] || faces != c[2] {
			t.Fatal(c, res, faces)
		}
	}
	// Video sequences keep >=2560 px depth up to 399 frames instead of clamping at 150.
	for _, c := range [][3]int{{150, 3200, 1950000}, {240, 3200, 2000000}, {350, 2560, 2000000}, {400, 2048, 2000000}} {
		if res, faces := meshPresets["standard"].budgetFor(c[0], true); res != c[1] || faces != c[2] {
			t.Fatalf("video standard budgetFor(%d) = (%d, %d), want (%d, %d)", c[0], res, faces, c[1], c[2])
		}
	}
	if res, _ := meshPresets["high"].budgetFor(200, true); res != 3200 {
		t.Fatalf("video high budgetFor(200) res = %d, want 3200", res)
	}
	if res, _ := meshPresets["high"].budgetFor(260, true); res != 2560 {
		t.Fatalf("video high budgetFor(260) res = %d, want 2560", res)
	}
	for _, tc := range []struct {
		req   string
		video bool
		want  string
	}{
		{"", false, "off"},
		{"auto", false, "off"},
		{"", true, "standard"},
		{"auto", true, "standard"},
		{"off", true, "off"},
		{"standard", false, "standard"},
		{"standard", true, "standard"},
		{"upscale", false, "upscale"},
		{"upscale", true, "upscale"},
	} {
		if got := resolveTextureEnhanceMode(tc.req, tc.video); got != tc.want {
			t.Fatalf("resolveTextureEnhanceMode(%q, %v) = %q, want %q", tc.req, tc.video, got, tc.want)
		}
	}
	for _, tc := range []struct {
		reg   int
		video bool
		nv    int
		fuse  int
	}{
		{34, false, 8, 2},
		{200, false, 8, 2},
		{20, true, 8, 2},
		{77, true, 12, 3},
		{210, true, 12, 3},
	} {
		nv, fuse := densifyViews(tc.reg, tc.video)
		if nv != tc.nv || fuse != tc.fuse {
			t.Fatalf("densifyViews(%d, %v) = (%d, %d), want (%d, %d)", tc.reg, tc.video, nv, fuse, tc.nv, tc.fuse)
		}
	}
	s := meshScene{}
	if s.backend() != nil {
		t.Fatal(s.backend())
	}
	gpu := false
	s.GPUFeatures = &gpu
	if s.backend() != "pycolmap CPU" {
		t.Fatal(s.backend())
	}
	gpu = true
	if s.backend() != "COLMAP GPU" {
		t.Fatal(s.backend())
	}
	s.CPUMatchingRetry = true
	if s.backend() != "COLMAP GPU + CPU 补充匹配" {
		t.Fatal(s.backend())
	}
}

func TestMeshExport(t *testing.T) {
	work := t.TempDir()
	frame := "1,0,0,0,0,1,0,0,0,0,1,0,-2792000,4781900,3154300,1"
	convert := func(result any, args ...string) error {
		if args[0] == "--mesh-to-osgb" {
			for k, v := range map[string]string{"--enu-frame": frame, "--leaf-size": "16", "--input-ply": "dense.ply"} {
				if args[slices.Index(args, k)+1] != v {
					t.Fatal(args)
				}
			}
			for _, dir := range []string{args[2], args[slices.Index(args, "--output-pcd")+1]} {
				if err := os.Mkdir(dir, 0700); err != nil {
					return err
				}
			}
			return json.Unmarshal([]byte(`{"pcd":{"points":42}}`), result)
		}
		if !slices.Contains(args, "--preview") || !slices.Contains(args, "--rebuild-top") || args[slices.Index(args, "--geometry")+1] != "draco" {
			t.Fatal(args)
		}
		if err := os.MkdirAll(filepath.Join(args[1], "orthophoto"), 0700); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(args[1], "orthophoto", "orthophoto.tif"), []byte("tif"), 0600); err != nil {
			return err
		}
		data, _ := json.Marshal(map[string]any{"preview": map[string]string{"status": "complete", "entry": "preview/tileset.json"}, "orthophoto": map[string]string{"status": "complete", "uri": "orthophoto/orthophoto.tif"}, "records": []map[string]string{{"source": filepath.Join(args[0], "Block.osgb")}}})
		return os.WriteFile(filepath.Join(args[1], "conversion-report.json"), data, 0600)
	}
	report, err := exportMesh(work, "model.obj", "dense.ply", json.RawMessage(`{"transform":[`+frame+`]}`), "92", "4", convert)
	if err != nil {
		t.Fatal(err)
	}
	if meshObjects(report, "records")[0]["source"] != "osgb/Block.osgb" || report["mesh"].(map[string]any)["pcd"].(map[string]any)["points"] != float64(42) {
		t.Fatal(report)
	}
	if report["tilesDir"] != "3dtiles" || report["tilesEntry"] != "3dtiles/tileset.json" {
		t.Fatalf("missing tilesDir/tilesEntry: %v", report)
	}
	if report["preview"].(map[string]any)["entry"] != "3dtiles/preview/tileset.json" {
		t.Fatalf("preview entry = %v", report["preview"])
	}
	for _, name := range []string{"3dtiles", "osgb", "pcd", "orthophoto"} {
		if _, err = os.Stat(filepath.Join(work, "output", name)); err != nil {
			t.Fatal(err)
		}
	}
	// Ensure 3dtiles/ stays pure (no embedded orthophoto, osgb, pcd or conversion-report.json).
	for _, forbidden := range []string{"orthophoto", "osgb", "pcd", "terra_osgbs", "terra_pcd", "conversion-report.json"} {
		if _, err = os.Stat(filepath.Join(work, "output", "3dtiles", forbidden)); !os.IsNotExist(err) {
			t.Fatalf("3dtiles should not contain %s", forbidden)
		}
	}
}

// The converter canonicalizes paths (here via a symlinked work directory, on
// Windows via junctions or subst drives); sources must still map into terra_osgbs.
func TestMeshExportCanonicalSource(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("directory symlinks need privileges on Windows")
	}
	work := t.TempDir()
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(work, alias); err != nil {
		t.Skip(err)
	}
	convert := func(result any, args ...string) error {
		if args[0] == "--mesh-to-osgb" {
			for _, dir := range []string{args[2], args[slices.Index(args, "--output-pcd")+1]} {
				if err := os.Mkdir(dir, 0700); err != nil {
					return err
				}
			}
			return json.Unmarshal([]byte(`{"pcd":{}}`), result)
		}
		if err := os.Mkdir(args[1], 0700); err != nil {
			return err
		}
		src := filepath.Join(alias, "osgb", "Data", "Tile_1", "Tile_1.osgb")
		data, _ := json.Marshal(map[string]any{"preview": map[string]string{"status": "complete"}, "orthophoto": map[string]string{"status": "complete"}, "records": []map[string]string{{"source": src}}})
		return os.WriteFile(filepath.Join(args[1], "conversion-report.json"), data, 0600)
	}
	report, err := exportMesh(work, "model.obj", "dense.ply", nil, "92", "4", convert)
	if err != nil {
		t.Fatal(err)
	}
	if got := meshObjects(report, "records")[0]["source"]; got != "osgb/Data/Tile_1/Tile_1.osgb" {
		t.Fatal(got)
	}
	if _, ok := relativeToDir(mustStat(t, work), filepath.Join(alias, "x")); !ok {
		t.Fatal("alias should resolve to work")
	}
	if _, ok := relativeToDir(mustStat(t, filepath.Join(work, "output")), filepath.Join(work, "x")); ok {
		t.Fatal("sibling path must be rejected")
	}
}

func mustStat(t *testing.T, path string) os.FileInfo {
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return info
}

func TestMeshExportFixture(t *testing.T) {
	root := os.Getenv("JINGGOU_MESH_FIXTURE")
	if root == "" {
		t.Skip("requires model.obj and scene_dense.ply")
	}
	convert := func(result any, args ...string) error {
		cmd := exec.Command(os.Getenv("JINGGOU_CONVERTER"), args...)
		cmd.Stderr = os.Stderr
		data, err := cmd.Output()
		if err != nil {
			return err
		}
		if result != nil {
			return json.Unmarshal(data, result)
		}
		return nil
	}
	report, err := exportMesh(t.TempDir(), filepath.Join(root, "model.obj"), filepath.Join(root, "scene_dense.ply"), nil, "92", "4", convert)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d records", len(meshObjects(report, "records")))
}

func TestTargetPcdSpacingAndExportArg(t *testing.T) {
	if got := targetPcdSpacing(meshScene{}, 3200); got != 0 {
		t.Fatalf("nil GSD gave %v, want 0", got)
	}
	lowGsd := 0.01184
	if got := targetPcdSpacing(meshScene{GsdMeters: &lowGsd, MaxPhotoWidth: 4000}, 3200); got != 0.018 {
		t.Fatalf("low GSD gave %v, want floor 0.018", got)
	}
	obliqueGsd := 0.06455
	gotOblique := targetPcdSpacing(meshScene{GsdMeters: &obliqueGsd, MaxPhotoWidth: 5280}, 3200)
	if want := 0.06455 * 5280.0 / 3200.0; gotOblique < want-1e-6 || gotOblique > want+1e-6 {
		t.Fatalf("oblique GSD gave %v, want %v", gotOblique, want)
	}
	highGsd := 0.25
	if got := targetPcdSpacing(meshScene{GsdMeters: &highGsd, MaxPhotoWidth: 4000}, 3200); got != 0.15 {
		t.Fatalf("high GSD gave %v, want cap 0.15", got)
	}

	work := t.TempDir()
	var captured []string
	convert := func(result any, args ...string) error {
		if len(args) > 0 && args[0] == "--mesh-to-osgb" {
			captured = append([]string{}, args...)
			out := args[2]
			pcd := args[6]
			if err := os.MkdirAll(out, 0700); err != nil {
				return err
			}
			if err := os.MkdirAll(pcd, 0700); err != nil {
				return err
			}
			b, _ := json.Marshal(map[string]any{"records": []map[string]string{}, "pcd": map[string]any{"points": 10}})
			return json.Unmarshal(b, result)
		}
		if err := os.MkdirAll(filepath.Join(args[1], "orthophoto"), 0700); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(args[1], "orthophoto", "orthophoto.tif"), []byte("tif"), 0600); err != nil {
			return err
		}
		b, _ := json.Marshal(map[string]any{"preview": map[string]string{"status": "complete"}, "orthophoto": map[string]string{"status": "complete"}, "records": []map[string]string{}})
		return os.WriteFile(filepath.Join(args[1], "conversion-report.json"), b, 0600)
	}
	if _, err := exportMeshWithOptions(work, "model.obj", "dense.ply", nil, "92", "4", 0.03295, convert); err != nil {
		t.Fatal(err)
	}
	idx := slices.Index(captured, "--pcd-spacing")
	if idx < 0 || idx+1 >= len(captured) || captured[idx+1] != "0.03295" {
		t.Fatalf("missing or wrong --pcd-spacing in %v", captured)
	}
}
