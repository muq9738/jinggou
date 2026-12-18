package jobs

import (
	"errors"
	"fmt"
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
	finished := now.Add(-7 * 24 * time.Hour)
	job := Job{ID: "video", State: StateSucceeded, FinishedAt: &finished, Spec: spec}
	m.records[job.ID] = &record{job: job}
	m.order = append(m.order, job.ID)
	if err = m.recordArtifacts(job.ID, spec, []string{"frame.jpg", "edited.jpg"}); err != nil {
		t.Fatal(err)
	}
	write("edited.jpg", "updated")
	clean := func(days, want int) {
		t.Helper()
		result, err := m.CleanupArtifacts(days)
		if err != nil || result.Files != want {
			t.Fatalf("result=%+v err=%v", result, err)
		}
	}
	clean(7, 0)
	now = now.Add(time.Second)
	m.records["consumer"] = &record{job: Job{ID: "consumer", State: StatePaused, Spec: Spec{Input: output, Output: filepath.Join(dir, "other")}}}
	clean(0, 0)
	exists("frame.jpg", true)
	delete(m.records, "consumer")
	clean(7, 1)
	exists("frame.jpg", false)
	exists("original.jpg", true)
	exists("edited.jpg", true)
	clean(0, 0)
	write("recent.jpg", "new")
	finished = now
	if err = m.recordArtifacts(job.ID, spec, []string{"recent.jpg"}); err != nil {
		t.Fatal(err)
	}
	clean(7, 0)
	now = now.Add(2 * 24 * time.Hour)
	for _, days := range []int{30, 7, 1} {
		if err := m.SetArtifactSettings(ArtifactSettings{RetentionDays: days}); err != nil {
			t.Fatal(err)
		}
		if days == 1 {
			if _, err := m.CleanupArtifacts(7); !errors.Is(err, ErrRetentionChanged) {
				t.Fatalf("stale confirmation: %v", err)
			}
			exists("recent.jpg", true)
			clean(days, 1)
		} else {
			clean(days, 0)
		}
	}
	exists("recent.jpg", false)
	exists("original.jpg", true)
}

func TestRetentionPoliciesCoverEveryTool(t *testing.T) {
	for _, days := range []int{1, 7, 30} {
		for _, confirmed := range []int{0, days} {
			t.Run(fmt.Sprintf("keep-%d-confirm-%d", days, confirmed), func(t *testing.T) {
				root := t.TempDir()
				now := time.Now()
				cfg := Config{DataDir: filepath.Join(root, "state"), Runner: &fakeRunner{}, Now: func() time.Time { return now }}
				m, err := New(cfg)
				if err != nil {
					t.Fatal(err)
				}
				if m.ArtifactSettings().RetentionDays != 7 {
					t.Fatal("default period")
				}
				if err = m.SetArtifactSettings(ArtifactSettings{RetentionDays: days}); err != nil {
					t.Fatal(err)
				}
				m.Close()
				m, err = New(cfg)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				if m.ArtifactSettings().RetentionDays != days {
					t.Fatal("period lost on restart")
				}
				expected := map[string]bool{}
				removed := 0
				for _, tool := range []string{"", VideoFrames, PhotoParams} {
					for _, age := range []int{0, 2, 8, 31} {
						id := fmt.Sprintf("%s-%d", tool, age)
						output := filepath.Join(root, id)
						if err = os.Mkdir(output, 0700); err != nil {
							t.Fatal(err)
						}
						file := filepath.Join(output, "product")
						if err = os.WriteFile(file, []byte(id), 0600); err != nil {
							t.Fatal(err)
						}
						finished := now.Add(-time.Duration(age) * 24 * time.Hour)
						spec := Spec{Type: tool, Output: output, Input: filepath.Join(root, "source")}
						m.records[id] = &record{job: Job{ID: id, State: StateSucceeded, FinishedAt: &finished, Spec: spec}}
						m.order = append(m.order, id)
						if err = m.recordArtifacts(id, spec, []string{"product"}); err != nil {
							t.Fatal(err)
						}
						expected[file] = age <= days
						if age > days {
							removed++
						}
					}
				}
				result, err := m.CleanupArtifacts(confirmed)
				if err != nil || result.Files != removed {
					t.Fatalf("%+v %v", result, err)
				}
				for file, want := range expected {
					_, err := os.Stat(file)
					if (err == nil) != want {
						t.Errorf("%s retained=%v, want %v", file, err == nil, want)
					}
				}
			})
		}
	}
}
