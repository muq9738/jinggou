package gaussian

import (
	"archive/zip"
	"bytes"
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestComponentDownloadURLTable(t *testing.T) {
	cases := []struct {
		comp, goos, goarch string
		wantNonEmpty       bool
		wantSubstr         string
	}{
		{"brush", "windows", "amd64", true, "brush-app-x86_64-pc-windows-msvc.zip"},
		{"brush", "darwin", "arm64", true, "brush-app-aarch64-apple-darwin.tar.xz"},
		{"brush", "linux", "amd64", true, "brush-app-x86_64-unknown-linux-gnu.tar.xz"},
		{"brush", "darwin", "amd64", false, ""},
		{"colmap", "windows", "amd64", true, "colmap-x64-windows-cuda.zip"},
		{"colmap", "darwin", "arm64", true, "colmap-arm64-macos.zip"},
		{"colmap", "darwin", "amd64", false, ""},
		{"colmap", "linux", "amd64", false, ""},
		{"colmap", "linux", "arm64", false, ""},
		{"openmvs", "windows", "amd64", true, "OpenMVS_Windows_x64_CUDA.7z"},
		{"openmvs", "darwin", "arm64", true, "OpenMVS_macOS_arm64.zip"},
		{"openmvs", "linux", "amd64", true, "OpenMVS_Ubuntu_x64.zip"},
		{"openmvs", "darwin", "amd64", false, ""},
		{"uv", "windows", "amd64", true, "uv-x86_64-pc-windows-msvc.zip"},
		{"uv", "windows", "arm64", true, "uv-aarch64-pc-windows-msvc.zip"},
		{"uv", "darwin", "arm64", true, "uv-aarch64-apple-darwin.tar.gz"},
		{"uv", "darwin", "amd64", true, "uv-x86_64-apple-darwin.tar.gz"},
		{"uv", "linux", "amd64", true, "uv-x86_64-unknown-linux-gnu.tar.gz"},
		{"uv", "linux", "arm64", true, "uv-aarch64-unknown-linux-gnu.tar.gz"},
	}
	for _, tc := range cases {
		got := componentDownloadURLFor(tc.comp, tc.goos, tc.goarch)
		if tc.wantNonEmpty {
			if got == "" || !strings.Contains(got, tc.wantSubstr) {
				t.Errorf("componentDownloadURLFor(%s,%s,%s) = %q, want substring %q", tc.comp, tc.goos, tc.goarch, got, tc.wantSubstr)
			}
		} else if got != "" {
			t.Errorf("componentDownloadURLFor(%s,%s,%s) = %q, want empty", tc.comp, tc.goos, tc.goarch, got)
		}
	}
}

func TestClassifySource(t *testing.T) {
	binDir := t.TempDir()
	rtDir := t.TempDir()
	managed := filepath.Join(rtDir, "colmap", "bin", exeName("colmap"))
	bundled := filepath.Join(binDir, "gaussian", "colmap", exeName("colmap"))
	sys := filepath.Join(t.TempDir(), exeName("colmap"))

	m := NewRuntimeManager(binDir, t.TempDir(), nil)
	if got := m.classifySource("", "", managed, ""); got != "none" {
		t.Fatalf("empty resolved = %q, want none", got)
	}
	if got := m.classifySource("/env/colmap", "", managed, "/env/colmap"); got != "env" {
		t.Fatalf("env = %q, want env", got)
	}
	if got := m.classifySource("", sys, managed, sys); got != "settings" {
		t.Fatalf("settings = %q, want settings", got)
	}
	if got := m.classifySource("", "", managed, managed); got != "managed" {
		t.Fatalf("managed = %q, want managed", got)
	}
	if got := m.classifySource("", "", managed, bundled); got != "bundled" {
		t.Fatalf("bundled = %q, want bundled", got)
	}
	if got := m.classifySource("", "", managed, sys); got != "system" {
		t.Fatalf("system = %q, want system", got)
	}
}

func writeZipBytes(t *testing.T, entries map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, body := range entries {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestRelocateColmapNestedMacAndFlatBin(t *testing.T) {
	// Nested macOS COLMAP-mac.zip -> COLMAP.app/Contents/MacOS/colmap
	inner := writeZipBytes(t, map[string]string{
		"COLMAP.app/Contents/MacOS/" + exeName("colmap"): "#!/bin/sh\necho colmap\n",
		"COLMAP.app/Contents/MacOS/colmap_gui.sh":        "#!/bin/sh\n",
		"COLMAP.app/Contents/Resources/qt.conf":          "[Paths]\n",
	})
	stageNested := t.TempDir()
	if err := os.WriteFile(filepath.Join(stageNested, "COLMAP-mac.zip"), inner, 0644); err != nil {
		t.Fatal(err)
	}
	targetNested := filepath.Join(t.TempDir(), "colmap")
	exePath, err := relocateColmapDir(stageNested, targetNested)
	if err != nil {
		t.Fatalf("relocateColmapDir nested failed: %v", err)
	}
	wantNested := filepath.Join(targetNested, "COLMAP.app", "Contents", "MacOS", exeName("colmap"))
	if exePath != wantNested {
		t.Fatalf("nested exePath = %q, want %q", exePath, wantNested)
	}
	info, err := os.Stat(exePath)
	if err != nil {
		t.Fatalf("nested exe missing: %v", err)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm()&0111 == 0 {
		t.Fatalf("expected executable bit on %q, mode=%v", exePath, info.Mode().Perm())
	}

	// Flat bin/colmap layout
	stageFlat := t.TempDir()
	flatBin := filepath.Join(stageFlat, "colmap-pkg", "bin")
	if err := os.MkdirAll(flatBin, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(flatBin, exeName("colmap")), []byte("stub"), 0644); err != nil {
		t.Fatal(err)
	}
	targetFlat := filepath.Join(t.TempDir(), "colmap-flat")
	gotFlat, err := relocateColmapDir(stageFlat, targetFlat)
	if err != nil {
		t.Fatalf("relocateColmapDir flat failed: %v", err)
	}
	wantFlat := filepath.Join(targetFlat, "bin", exeName("colmap"))
	if gotFlat != wantFlat {
		t.Fatalf("flat exePath = %q, want %q", gotFlat, wantFlat)
	}
}

func TestOpenMVSAutoSelectIgnoresNonCUDAColmap(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX shell stub")
	}
	dir := t.TempDir()
	orbit := filepath.Join(dir, "orbit_visibility"+orbitLibraryExt())
	if err := os.WriteFile(orbit, []byte("stub"), 0644); err != nil {
		t.Fatal(err)
	}
	colmap := filepath.Join(dir, "colmap")
	if err := os.WriteFile(colmap, []byte("#!/bin/sh\necho 'compiled without CUDA'\n"), 0755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("JINGGOU_OPENMVS_BIN", "")
	t.Setenv("JINGGOU_MVS_SOURCE", "")
	t.Setenv("JINGGOU_MVS_TOOL", "")
	t.Setenv("JINGGOU_MVS_BACKEND", "")
	t.Setenv("JINGGOU_OPENMVS_BACKEND", "")
	t.Setenv("JINGGOU_ORBIT_LIBRARY", "")
	t.Setenv("JINGGOU_COLMAP", colmap)

	rt, msg := discoverOpenMVS(context.Background(), dir, t.TempDir(), RuntimeSettings{}, "python3", "--match-alpha-weight")
	if rt != nil || msg != "" {
		t.Fatalf("expected non-CUDA colmap to be ignored by openmvs auto-select, got rt=%+v msg=%q", rt, msg)
	}
}

func TestInspectCUDADarwinNotApplicable(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("darwin-only check")
	}
	m := NewRuntimeManager(t.TempDir(), t.TempDir(), nil)
	st := m.inspectCUDA(context.Background(), RuntimeSettings{}, ComponentStatus{}, ComponentStatus{})
	if !st.NotApplicable || st.Ready {
		t.Fatalf("expected NotApplicable=true, Ready=false on darwin, got %+v", st)
	}
	if st.Device != "metal" {
		t.Fatalf("expected device=metal on darwin, got %q", st.Device)
	}
}

func TestColmapHasCUDA(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX shell stub")
	}
	cases := []struct {
		name string
		out  string
		want bool
	}{
		{"withoutGPU", "COLMAP 4.2.1 (without GPU support)\n--PatchMatchStereo.geom_consistency\n", false},
		{"withoutCUDA", "COLMAP 4.0 (without CUDA)\n--PatchMatchStereo.geom_consistency\n", false},
		{"withCUDA", "COLMAP 4.2.1 (with CUDA)\n--PatchMatchStereo.geom_consistency\n", true},
	}
	dir := t.TempDir()
	for _, tc := range cases {
		p := filepath.Join(dir, tc.name)
		script := "#!/bin/sh\ncat <<'EOF'\n" + tc.out + "EOF\n"
		if err := os.WriteFile(p, []byte(script), 0755); err != nil {
			t.Fatal(err)
		}
		if got := colmapHasCUDA(context.Background(), p); got != tc.want {
			t.Errorf("%s: colmapHasCUDA = %v, want %v", tc.name, got, tc.want)
		}
	}
}
