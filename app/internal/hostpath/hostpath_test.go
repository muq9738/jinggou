package hostpath

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestFindUsesExtraDirsAndRequiresExecutable(t *testing.T) {
	t.Setenv("JINGGOU_NO_SYSTEM_TOOLS", "")
	dir := t.TempDir()
	origExtra := extraDirs
	extraDirs = []string{dir}
	t.Cleanup(func() { extraDirs = origExtra })

	t.Setenv("PATH", t.TempDir())

	name := "jg-test-tool"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	toolPath := filepath.Join(dir, name)
	if err := os.WriteFile(toolPath, []byte("#!/bin/sh\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS != "windows" {
		if got := Find("jg-test-tool"); got != "" {
			t.Fatalf("expected non-executable file to be ignored, got %q", got)
		}
		if err := os.Chmod(toolPath, 0755); err != nil {
			t.Fatal(err)
		}
	}
	if got := Find("jg-test-tool"); got != toolPath {
		t.Fatalf("expected %q, got %q", toolPath, got)
	}
}

func TestFindUsesPATHBeforeExtraDirs(t *testing.T) {
	t.Setenv("JINGGOU_NO_SYSTEM_TOOLS", "")
	pathDir := t.TempDir()
	extraDir := t.TempDir()
	origExtra := extraDirs
	extraDirs = []string{extraDir}
	t.Cleanup(func() { extraDirs = origExtra })

	t.Setenv("PATH", pathDir)
	name := "jg-path-tool"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	p1 := filepath.Join(pathDir, name)
	p2 := filepath.Join(extraDir, name)
	for _, p := range []string{p1, p2} {
		if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0755); err != nil {
			t.Fatal(err)
		}
	}
	if got := Find("jg-path-tool"); got != p1 {
		t.Fatalf("expected PATH hit %q, got %q", p1, got)
	}
}

func TestFindInSubdir(t *testing.T) {
	t.Setenv("JINGGOU_NO_SYSTEM_TOOLS", "")
	dir := t.TempDir()
	sub := filepath.Join(dir, "OpenMVS")
	if err := os.MkdirAll(sub, 0755); err != nil {
		t.Fatal(err)
	}
	origExtra := extraDirs
	extraDirs = []string{dir}
	t.Cleanup(func() { extraDirs = origExtra })

	t.Setenv("PATH", t.TempDir())
	name := "DensifyPointCloud"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	p := filepath.Join(sub, name)
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}
	if got := FindInSubdir("OpenMVS", "DensifyPointCloud"); got != p {
		t.Fatalf("expected %q, got %q", p, got)
	}
}

func TestDirsForOSAndInstallHints(t *testing.T) {
	env := func(k string) string {
		switch k {
		case "HOME":
			return "/home/u"
		case "ProgramFiles":
			return `C:\Program Files`
		case "USERPROFILE":
			return `C:\Users\u`
		case "LOCALAPPDATA":
			return `C:\Users\u\AppData\Local`
		}
		return ""
	}
	if dirs := dirsForOS("darwin", env); len(dirs) == 0 || dirs[0] != "/opt/homebrew/bin" {
		t.Fatalf("unexpected darwin dirs: %v", dirs)
	}
	if dirs := dirsForOS("linux", env); len(dirs) == 0 || dirs[0] != "/usr/local/bin" {
		t.Fatalf("unexpected linux dirs: %v", dirs)
	}
	if dirs := dirsForOS("windows", env); len(dirs) < 4 {
		t.Fatalf("unexpected windows dirs: %v", dirs)
	}
	if got := installHintForOS("darwin", "arm64", "colmap"); got != "brew install colmap" {
		t.Fatalf("unexpected darwin colmap hint: %q", got)
	}
	if got := installHintForOS("linux", "amd64", "ffmpeg"); got != "sudo apt install ffmpeg" {
		t.Fatalf("unexpected linux ffmpeg hint: %q", got)
	}
	if got := installHintForOS("windows", "amd64", "ffmpeg"); got != "winget install Gyan.FFmpeg" {
		t.Fatalf("unexpected windows ffmpeg hint: %q", got)
	}
	if got := installHintForOS("darwin", "arm64", "texrecon"); got != "bash app/scripts/build-texrecon.sh" {
		t.Fatalf("unexpected texrecon hint: %q", got)
	}
}

func TestFindRespectsNoSystemToolsEnv(t *testing.T) {
	pathDir := t.TempDir()
	origExtra := extraDirs
	extraDirs = nil
	t.Cleanup(func() { extraDirs = origExtra })

	t.Setenv("PATH", pathDir)
	t.Setenv("JINGGOU_NO_SYSTEM_TOOLS", "1")
	name := "jg-isolated-tool"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	if err := os.WriteFile(filepath.Join(pathDir, name), []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}
	if got := Find("jg-isolated-tool"); got != "" {
		t.Fatalf("expected empty result under JINGGOU_NO_SYSTEM_TOOLS=1, got %q", got)
	}
}
