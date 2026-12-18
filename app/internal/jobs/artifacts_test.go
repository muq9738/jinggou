package jobs

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestArtifactRetentionAndManualCleanup(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	m, err := New(Config{DataDir: filepath.Join(dir, "state"), Runner: &fakeRunner{}, Now: func() time.Time { return now }})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	output := filepath.Join(dir, "photos")
	if err = os.Mkdir(output, 0700); err != nil {
		t.Fatal(err)
	}
	write := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(output, name), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	exists := func(name string, want bool) {
		t.Helper()
		_, err := os.Stat(filepath.Join(output, name))
		if (err == nil) != want || err != nil && !os.IsNotExist(err) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	write("frame.jpg", "frame")
	write("original.jpg", "source")
	write("edited.jpg", "old")
	spec := Spec{Type: VideoFrames, Output: output, Input: filepath.Join(dir, "input.mp4")}
	finished := now.Add(-retention)
	job := Job{ID: "video", State: StateSucceeded, FinishedAt: &finished, Spec: spec}
	m.records[job.ID] = &record{job: job}
	m.order = append(m.order, job.ID)
	if err = m.recordArtifacts(job.ID, spec, []string{"frame.jpg", "edited.jpg"}); err != nil {
		t.Fatal(err)
	}
	write("edited.jpg", "updated")
	clean := func(expired bool, want int) {
		t.Helper()
		result, err := m.CleanupArtifacts(expired)
		if err != nil || result.Files != want {
			t.Fatalf("result=%+v err=%v", result, err)
		}
	}
	clean(true, 0)
	now = now.Add(time.Second)
	m.records["consumer"] = &record{job: Job{ID: "consumer", State: StatePaused, Spec: Spec{Input: output, Output: filepath.Join(dir, "other")}}}
	clean(true, 0)
	exists("frame.jpg", true)
	delete(m.records, "consumer")
	clean(true, 1)
	exists("frame.jpg", false)
	exists("original.jpg", true)
	exists("edited.jpg", true)
	clean(true, 0)
	write("recent.jpg", "new")
	finished = now
	if err = m.recordArtifacts(job.ID, spec, []string{"recent.jpg"}); err != nil {
		t.Fatal(err)
	}
	clean(true, 0)
	clean(false, 1)
	exists("recent.jpg", false)
	exists("original.jpg", true)
}
