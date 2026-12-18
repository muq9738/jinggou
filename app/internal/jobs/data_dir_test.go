package jobs

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestDefaultDirectoryMigration(t *testing.T) {
	base := t.TempDir()
	old := filepath.Join(base, "osgb-tiles-app")
	dest := filepath.Join(base, "jinggou")
	if err := os.MkdirAll(filepath.Join(old, "tls"), 0700); err != nil {
		t.Fatal(err)
	}
	snapshot := func(dir string) []byte {
		data, err := json.Marshal(map[string]string{"output": filepath.Join(dir, "视频抽帧", "1.jpg"), "source": old + "-external"})
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	write := func(path string, data []byte) {
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	read := func(path string) string {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	write(filepath.Join(old, "jobs.json"), snapshot(old))
	write(filepath.Join(old, "tls", "cert.pem"), []byte("service cert"))
	unlock, err := acquireLock(old)
	if err != nil {
		t.Fatal(err)
	}
	_, err = migrateDataDir(base)
	unlock()
	if err == nil {
		t.Fatal("copied a live store")
	}
	got, err := migrateDataDir(base)
	if err != nil || got != dest {
		t.Fatalf("%s: %v", got, err)
	}
	if read(filepath.Join(dest, "jobs.json")) != string(snapshot(dest)) || read(filepath.Join(old, "jobs.json")) != string(snapshot(old)) {
		t.Fatal("incorrect migrated index or modified backup")
	}
	if read(filepath.Join(dest, "tls", "cert.pem")) != "service cert" {
		t.Fatal("lost certificate")
	}
	write(filepath.Join(dest, "jobs.json"), []byte(`{"jobs":[]}`))
	if _, err := migrateDataDir(base); err != nil {
		t.Fatal(err)
	}
	if read(filepath.Join(dest, "jobs.json")) != `{"jobs":[]}` {
		t.Fatal("overwrote existing history")
	}
}
