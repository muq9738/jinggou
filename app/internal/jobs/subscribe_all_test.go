package jobs

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

type eventTestRunner struct{}

func (eventTestRunner) Convert(_ context.Context, _ Spec, _ Control, sink Sink) (Result, error) {
	sink.Log("info", "should not reach SubscribeAll")
	sink.Progress(Progress{Stage: "convert", Done: 1, Total: 2, Unit: "files"})
	return Result{ExitCode: 0, Report: json.RawMessage(`{"files":2}`)}, nil
}

func TestSubscribeAllReceivesStateAndProgressOnly(t *testing.T) {
	m, err := New(Config{Runner: eventTestRunner{}})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	events, off := m.SubscribeAll()
	defer off()

	in := filepath.Join(t.TempDir(), "scene.osgb")
	if err := os.WriteFile(in, []byte("osgb"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "tiles")
	job, err := m.Submit(Spec{Input: in, Output: out})
	if err != nil {
		t.Fatal(err)
	}

	var sawProgress, sawSucceeded bool
	deadline := time.After(5 * time.Second)
	for !sawSucceeded {
		select {
		case note := <-events:
			if note.Job.ID != job.ID {
				continue
			}
			if note.Kind == "log" {
				t.Fatalf("SubscribeAll unexpectedly received log notification: %+v", note)
			}
			if note.Kind == "progress" {
				sawProgress = true
			}
			if note.Kind == "state" && note.Job.State == StateSucceeded {
				sawSucceeded = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for job completion on SubscribeAll")
		}
	}
	if !sawProgress {
		t.Fatal("expected at least one progress notification on SubscribeAll")
	}
}
