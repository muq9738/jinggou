package videoframes

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestLocateFFmpegPriority(t *testing.T) {
	t.Setenv("JINGGOU_NO_SYSTEM_TOOLS", "")
	t.Setenv("JINGGOU_FFMPEG", "")
	binDir := t.TempDir()
	pathDir := t.TempDir()
	t.Setenv("PATH", pathDir)

	name := "ffmpeg"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	sysFF := filepath.Join(pathDir, name)
	if err := os.WriteFile(sysFF, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}
	if got, src := LocateFFmpeg(binDir); got != sysFF || src != "system" {
		t.Fatalf("expected system ffmpeg (%q, system), got (%q, %q)", sysFF, got, src)
	}

	bundledFF := filepath.Join(binDir, name)
	if err := os.WriteFile(bundledFF, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}
	if got, src := LocateFFmpeg(binDir); got != bundledFF || src != "bundled" {
		t.Fatalf("expected bundled ffmpeg (%q, bundled), got (%q, %q)", bundledFF, got, src)
	}

	envFF := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(envFF, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("JINGGOU_FFMPEG", envFF)
	if got, src := LocateFFmpeg(binDir); got != envFF || src != "env" {
		t.Fatalf("expected env ffmpeg (%q, env), got (%q, %q)", envFF, got, src)
	}
}
