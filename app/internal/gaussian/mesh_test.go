package gaussian

import (
	"archive/zip"
	"context"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/muq9738/jinggou/app/internal/jobs"
)

func createDummyFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0755); err != nil {
		t.Fatal(err)
	}
}

func TestDiscoverMeshAndEngineOrder(t *testing.T) {
	dir := t.TempDir()
	openmvsDir := filepath.Join(dir, "openmvs")
	texDir := filepath.Join(dir, "texrecon")

	// Missing ReconstructMesh -> unavailable
	createDummyFile(t, filepath.Join(openmvsDir, exeName("InterfaceCOLMAP")), []byte("x"))
	createDummyFile(t, filepath.Join(openmvsDir, exeName("DensifyPointCloud")), []byte("x"))
	cfg := RuntimeSettings{OpenMVSBin: openmvsDir}
	if rt, msg := discoverMesh(context.Background(), dir, dir, cfg); rt != nil || msg == "" {
		t.Fatalf("expected error without ReconstructMesh, got rt=%v msg=%q", rt, msg)
	}

	// Add ReconstructMesh + texrecon -> ready
	createDummyFile(t, filepath.Join(openmvsDir, exeName("ReconstructMesh")), []byte("x"))
	texPath := filepath.Join(texDir, exeName("texrecon"))
	createDummyFile(t, texPath, []byte("x"))
	cfg.Texrecon = texPath

	rt, msg := discoverMesh(context.Background(), dir, dir, cfg)
	if rt == nil || msg != "" {
		t.Fatalf("expected mesh runtime ready, got rt=%v msg=%q", rt, msg)
	}
	if rt.openMVSBin != openmvsDir || rt.texrecon != texPath {
		t.Fatalf("unexpected resolved paths: %+v", rt)
	}

	full := Runtime{mesh: rt, brush: "/fake/brush", colmap: "/fake/colmap"}
	if got := full.Engines(); !slices.Equal(got, []string{jobs.GaussianMesh, jobs.GaussianBrush, jobs.GaussianCUDA}) {
		t.Fatalf("expected mesh first in Engines(), got %v", got)
	}
}

func TestInstallOpenMVSAndTexreconFromZip(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses generic zip helper")
	}
	dataDir := t.TempDir()
	mgr := NewRuntimeManager(t.TempDir(), dataDir, nil)

	// Build mock OpenMVS zip
	openmvsZip := filepath.Join(t.TempDir(), "openmvs.zip")
	writeZip(t, openmvsZip, map[string]string{
		"OpenMVS/InterfaceCOLMAP":   "bin",
		"OpenMVS/DensifyPointCloud": "bin",
		"OpenMVS/ReconstructMesh":   "bin",
		"OpenMVS/TextureMesh":       "bin",
	})
	if err := mgr.installOpenMVS(context.Background(), InstallRequest{
		Component: "openmvs",
		Mode:      "import-archive",
		Path:      openmvsZip,
	}); err != nil {
		t.Fatalf("installOpenMVS failed: %v", err)
	}

	// Build mock texrecon zip
	texZip := filepath.Join(t.TempDir(), "texrecon.zip")
	writeZip(t, texZip, map[string]string{
		"texrecon": "bin",
	})
	if err := mgr.installTexrecon(context.Background(), InstallRequest{
		Component: "texrecon",
		Mode:      "import-archive",
		Path:      texZip,
	}); err != nil {
		t.Fatalf("installTexrecon failed: %v", err)
	}

	cfg, err := LoadRuntimeSettings(dataDir)
	if err != nil {
		t.Fatal(err)
	}
	if st := mgr.inspectOpenMVS(cfg); !st.Ready {
		t.Fatalf("expected OpenMVS ready, got %+v", st)
	}
	if st := mgr.inspectTexrecon(cfg); !st.Ready {
		t.Fatalf("expected texrecon ready, got %+v", st)
	}
}

func writeZip(t *testing.T, zipPath string, entries map[string]string) {
	t.Helper()
	f, err := os.Create(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	for name, content := range entries {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
}
