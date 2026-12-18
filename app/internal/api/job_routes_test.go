package api

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/runner"
)

func TestMissingGaussianRuntimeDoesNotQueueTraining(t *testing.T) {
	server, manager := newTestServer(t, Options{Runner: stubFeatures{runner.Features{
		Available: true, GaussianError: "缺少 Brush",
	}}})
	for _, path := range []string{"/api/gaussian/jobs", "/api/jobs"} {
		status, payload := postJSON(t, server.URL+path, map[string]string{
			"type": jobs.Gaussian, "input": sampleInput(t), "output": t.TempDir(),
		})
		if status != 400 || payload["error"] != "照片建模不可用：缺少 Brush" {
			t.Fatalf("%s: %d %v", path, status, payload)
		}
	}
	if len(manager.List()) != 0 {
		t.Fatal("job queued despite unavailable engine")
	}
}

// Hold all workers at a barrier. Each queue must admit its own first job
// and keep its second job waiting, even with a single conversion slot.
func TestIndependentToolQueues(t *testing.T) {
	gate := make(chan struct{})
	manager, err := jobs.New(jobs.Config{Runner: &stubRunner{release: gate}, MaxParallel: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(manager.Close)
	server, _ := newTestServer(t, Options{Manager: manager, Runner: stubFeatures{runner.Features{PhotoParams: true, GaussianAvailable: true, Available: true}}, FFmpeg: "ffmpeg"})
	source := sampleInput(t)
	video := filepath.Join(t.TempDir(), "input.mp4")
	if err := os.WriteFile(video, nil, 0600); err != nil {
		t.Fatal(err)
	}
	var queued []string
	for _, test := range []struct{ queue, input string }{{jobs.Conversions, source}, {jobs.VideoFrames, video}, {jobs.PhotoParams, source}, {jobs.Gaussian, source}} {
		url := server.URL + "/api/" + test.queue + "/jobs"
		for i := 0; i < 2; i++ {
			status, payload := postJSON(t, url, map[string]any{"input": test.input, "output": filepath.Join(t.TempDir(), "out")})
			if status != 201 {
				t.Fatalf("%s: %d %v", url, status, payload)
			}
			if test.queue == jobs.Gaussian && payload["spec"].(map[string]any)["quality"] != "standard" {
				t.Fatalf("unexpected default quality: %v", payload["spec"])
			}
			path := url + "/" + payload["id"].(string)
			if i == 0 {
				deadline := time.Now().Add(3 * time.Second)
				for {
					_, job := getJSON(t, path)
					if job["state"] == "running" {
						break
					}
					if time.Now().After(deadline) {
						t.Fatalf("%s did not start: %v", path, job)
					}
					time.Sleep(time.Millisecond * 5)
				}
			} else {
				queued = append(queued, path)
			}
			if test.queue != jobs.Conversions {
				wrong := server.URL + "/api/conversions/jobs/" + payload["id"].(string)
				for _, suffix := range []string{"", "/logs", "/events", "/tiles/tileset.json"} {
					if code, _ := getJSON(t, wrong+suffix); code != 404 {
						t.Fatalf("cross-queue %s returned %d", suffix, code)
					}
				}
				for _, action := range []string{"/cancel", "/resume", "/pause", "/reveal"} {
					if code, _ := postJSON(t, wrong+action, nil); code != 404 {
						t.Fatalf("cross-queue %s returned %d", action, code)
					}
				}
			}
		}
		_, list := getJSON(t, url)
		if len(list["jobs"].([]any)) != 2 {
			t.Fatalf("mixed queue list %v", list)
		}
	}
	for _, path := range queued {
		_, job := getJSON(t, path)
		if job["state"] != "queued" {
			t.Fatalf("second job should wait: %v", job)
		}
	}
	if code, _ := postJSON(t, server.URL+"/api/photo-params/jobs", map[string]string{"type": jobs.VideoFrames, "input": video, "output": t.TempDir()}); code != 400 {
		t.Fatalf("wrong type: %d", code)
	}
	_, all := getJSON(t, server.URL+"/api/jobs")
	if len(all["jobs"].([]any)) != 8 {
		t.Fatalf("workbench list: %v", all)
	}
	close(gate)
	for _, path := range queued {
		deadline := time.Now().Add(3 * time.Second)
		for {
			_, job := getJSON(t, path)
			if job["state"] == "succeeded" {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("waiting job did not finish: %v", job)
			}
			time.Sleep(time.Millisecond * 5)
		}
	}
}
