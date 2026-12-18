package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRotatingLogWriter(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "logs", "app.log")
	w, err := newRotatingLogWriter(path, 64)
	if err != nil {
		t.Fatalf("newRotatingLogWriter failed: %v", err)
	}
	defer w.Close()

	first := strings.Repeat("a", 40) + "\n"
	second := strings.Repeat("b", 40) + "\n"
	if _, err := w.Write([]byte(first)); err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte(second)); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	cur, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read active log failed: %v", err)
	}
	bak, err := os.ReadFile(path + ".1")
	if err != nil {
		t.Fatalf("read rotated backup log failed: %v", err)
	}
	if string(cur) != second {
		t.Fatalf("active log = %q, want %q", string(cur), second)
	}
	if string(bak) != first {
		t.Fatalf("backup log = %q, want %q", string(bak), first)
	}
}
