package gaussian

import (
	"archive/zip"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func createTestZip(t *testing.T, path string, files map[string]string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	for name, content := range files {
		hdr := &zip.FileHeader{Name: name, Method: zip.Deflate}
		hdr.SetMode(0755)
		w, err := zw.CreateHeader(hdr)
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

func waitTaskDone(t *testing.T, m *RuntimeManager) InstallTaskStatus {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		st := m.snapshotTask()
		if !st.Active {
			return st
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatal("install task timed out")
	return InstallTaskStatus{}
}

func TestRuntimeSettingsPersistenceAndOrbitBundledResolution(t *testing.T) {
	binDir := t.TempDir()
	dataDir := t.TempDir()
	t.Setenv("JINGGOU_ORBIT_LIBRARY", "")
	t.Setenv("JINGGOU_PYTHON", "")
	t.Setenv("JINGGOU_BRUSH", "")

	bundled := filepath.Join(binDir, "orbit_visibility"+orbitLibraryExt())
	if err := os.WriteFile(bundled, []byte("stub"), 0644); err != nil {
		t.Fatal(err)
	}
	cfg := RuntimeSettings{
		Python:      "  /custom/python3  ",
		Brush:       "/custom/brush_app",
		BrushGuided: true,
		PipIndexURL: DefaultPipIndexURL,
	}
	if err := SaveRuntimeSettings(dataDir, cfg); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadRuntimeSettings(dataDir)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Python != "/custom/python3" || !loaded.BrushGuided {
		t.Fatalf("unexpected loaded settings: %+v", loaded)
	}
	if got := resolveOrbitLibrary(binDir, dataDir, loaded); got != bundled {
		t.Fatalf("expected bundled orbit library %q, got %q", bundled, got)
	}
}

func TestRuntimeManagerBrushImportAndDownloadFallback(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses shell stub executable")
	}
	binDir := t.TempDir()
	dataDir := t.TempDir()
	t.Setenv("JINGGOU_BRUSH", "")
	t.Setenv("JINGGOU_PYTHON", "")

	var reloads atomic.Int32
	mgr := NewRuntimeManager(binDir, dataDir, func() { reloads.Add(1) })
	defer mgr.Close()

	// 1. Offline zip import without any SHA-256 requirement.
	zipPath := filepath.Join(t.TempDir(), "brush-custom.zip")
	stubScript := "#!/bin/sh\necho '--growth-stop-iter --match-alpha-weight'\n"
	createTestZip(t, zipPath, map[string]string{
		"nested/brush_app": stubScript,
	})
	if _, err := mgr.StartInstall(InstallRequest{
		Component: "brush",
		Mode:      "import-file",
		Path:      zipPath,
	}); err != nil {
		t.Fatal(err)
	}
	res := waitTaskDone(t, mgr)
	if !res.Done || res.Error != "" {
		t.Fatalf("expected brush zip import to succeed, got %+v", res)
	}
	if reloads.Load() < 1 {
		t.Fatal("expected hot-reload callback after brush import")
	}
	status := mgr.Inspect(context.Background())
	if !status.Brush.Ready || status.Brush.Path != managedBrushPath(dataDir) {
		t.Fatalf("expected managed brush ready, got %+v", status.Brush)
	}

	// 2. Download via HTTP server with HTML-error mirror fallback (no SHA-256 required).
	badMirror := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte("<html>rate limited</html>"))
	}))
	defer badMirror.Close()
	zipBytes, err := os.ReadFile(zipPath)
	if err != nil {
		t.Fatal(err)
	}
	goodServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/zip")
		_, _ = w.Write(zipBytes)
	}))
	defer goodServer.Close()

	mgr.proxies = []string{badMirror.URL}
	if _, err := mgr.StartInstall(InstallRequest{
		Component: "brush",
		Mode:      "download",
		CustomURL: goodServer.URL + "/brush.zip",
	}); err != nil {
		t.Fatal(err)
	}
	res = waitTaskDone(t, mgr)
	if !res.Done || res.Error != "" {
		t.Fatalf("expected brush download to succeed, got %+v", res)
	}
}

func TestRuntimeManagerRejectsZipSlip(t *testing.T) {
	zipPath := filepath.Join(t.TempDir(), "evil.zip")
	createTestZip(t, zipPath, map[string]string{
		"../escape.txt": "bad",
	})
	err := extractZip(zipPath, t.TempDir())
	if err == nil {
		t.Fatal("expected zip slip path traversal to be rejected")
	}
}

func TestRuntimeManagerOfflineBundleImport(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses shell stub executables")
	}
	binDir := t.TempDir()
	dataDir := t.TempDir()
	t.Setenv("JINGGOU_BRUSH", "")
	t.Setenv("JINGGOU_ORBIT_LIBRARY", "")

	mgr := NewRuntimeManager(binDir, dataDir, nil)
	defer mgr.Close()

	bundleZip := filepath.Join(t.TempDir(), "offline-bundle.zip")
	createTestZip(t, bundleZip, map[string]string{
		"pack/brush/brush_app":                  "#!/bin/sh\necho '--growth-stop-iter --match-alpha-weight'\n",
		"pack/orbit_visibility" + orbitLibraryExt(): "stub-lib",
	})
	if _, err := mgr.StartInstall(InstallRequest{
		Component: "bundle",
		Mode:      "import-archive",
		Path:      bundleZip,
	}); err != nil {
		t.Fatal(err)
	}
	res := waitTaskDone(t, mgr)
	if !res.Done || res.Error != "" {
		t.Fatalf("expected offline bundle import to succeed, got %+v", res)
	}
	status := mgr.Inspect(context.Background())
	if !status.Brush.Ready || !status.Orbit.Ready {
		t.Fatalf("expected brush & orbit ready from bundle, got brush=%+v orbit=%+v", status.Brush, status.Orbit)
	}
}

func TestCustomRuntimeDirRebasesManagedPathsAndInspectsCUDA(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses shell stub executables")
	}
	binDir := t.TempDir()
	dataDir := t.TempDir()
	customDir := filepath.Join(t.TempDir(), "custom-gaussian")
	t.Setenv("JINGGOU_GAUSSIAN_DIR", "")
	t.Setenv("JINGGOU_PYTHON", "")
	t.Setenv("JINGGOU_BRUSH", "")
	t.Setenv("JINGGOU_COLMAP", "")

	mgr := NewRuntimeManager(binDir, dataDir, nil)
	defer mgr.Close()

	// Reject relative runtimeDir.
	if _, err := mgr.SaveSettings(RuntimeSettings{RuntimeDir: "relative/dir"}); err == nil {
		t.Fatal("expected relative runtimeDir to be rejected")
	}

	// Put a stub python & brush in customDir.
	customPy := managedPythonPathIn(customDir)
	if err := os.MkdirAll(filepath.Dir(customPy), 0755); err != nil {
		t.Fatal(err)
	}
	pyStub := `#!/bin/sh
if echo "$*" | grep -q "sys.version_info"; then
  echo "3.10.22"
  exit 0
fi
if echo "$*" | grep -q "cudaAvail"; then
  echo '{"torch":"2.4.1+cu124","cudaVer":"12.4","cudaAvail":true,"gpu":"RTX 4060 Ti","gsplat":"1.5.3","pycolmapFusion":true}'
  exit 0
fi
exit 0
`
	if err := os.WriteFile(customPy, []byte(pyStub), 0755); err != nil {
		t.Fatal(err)
	}
	customBrush := managedBrushPathIn(customDir)
	if err := os.MkdirAll(filepath.Dir(customBrush), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(customBrush, []byte("#!/bin/sh\necho '--growth-stop-iter --match-alpha-weight'\n"), 0755); err != nil {
		t.Fatal(err)
	}

	// Simulate old managed paths inside default dataDir/gaussian-runtime being switched to customDir.
	status, err := mgr.SaveSettings(RuntimeSettings{
		RuntimeDir: customDir,
		Python:     managedPythonPath(dataDir),
		Brush:      managedBrushPath(dataDir),
	})
	if err != nil {
		t.Fatalf("SaveSettings customDir failed: %v", err)
	}
	if status.RuntimeDir != customDir {
		t.Fatalf("expected runtimeDir %q, got %q", customDir, status.RuntimeDir)
	}
	if status.Settings.Python != "" || status.Settings.Brush != "" {
		t.Fatalf("expected old managed paths to be cleared on dir switch, got %+v", status.Settings)
	}
	if !status.Python.Ready || status.Python.Path != customPy || status.Python.Source != "managed" {
		t.Fatalf("expected customDir python ready as managed, got %+v", status.Python)
	}
	if !status.Brush.Ready || status.Brush.Path != customBrush || status.Brush.Source != "managed" {
		t.Fatalf("expected customDir brush ready as managed, got %+v", status.Brush)
	}
	if !status.CUDA.Ready || !strings.Contains(status.CUDA.Detail, "RTX 4060 Ti") {
		t.Fatalf("expected CUDA component ready with GPU detail, got %+v", status.CUDA)
	}
}

func TestRuntimeManagerInstallFailurePreservesRawError(t *testing.T) {
	binDir := t.TempDir()
	dataDir := t.TempDir()
	mgr := NewRuntimeManager(binDir, dataDir, nil)
	defer mgr.Close()

	// 1. HTTP 404 download error must keep raw detail and NOT set generic be.task.failed as ErrorKey.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "upstream missing", http.StatusNotFound)
	}))
	defer srv.Close()

	if _, err := mgr.StartInstall(InstallRequest{
		Component: "brush",
		Mode:      "download",
		CustomURL: srv.URL + "/missing-brush.tar.xz",
	}); err != nil {
		t.Fatal(err)
	}
	res := waitTaskDone(t, mgr)
	if res.Stage != "failed" {
		t.Fatalf("expected failed stage, got %+v", res)
	}
	if !strings.Contains(res.Error, "404") {
		t.Fatalf("expected concrete HTTP 404 detail in task.Error, got %q", res.Error)
	}
	if res.ErrorKey != "" {
		t.Fatalf("expected empty ErrorKey for raw error so UI displays concrete detail, got %q", res.ErrorKey)
	}

	// 2. Corrupt zip import must also preserve raw extraction error.
	badZip := filepath.Join(t.TempDir(), "corrupt.zip")
	if err := os.WriteFile(badZip, []byte("not-a-valid-zip"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.StartInstall(InstallRequest{
		Component: "brush",
		Mode:      "import-file",
		Path:      badZip,
	}); err != nil {
		t.Fatal(err)
	}
	res2 := waitTaskDone(t, mgr)
	if res2.Stage != "failed" || res2.Error == "" {
		t.Fatalf("expected failed stage with non-empty error, got %+v", res2)
	}
	if res2.ErrorKey != "" {
		t.Fatalf("expected empty ErrorKey for corrupt zip error, got %q", res2.ErrorKey)
	}
}
