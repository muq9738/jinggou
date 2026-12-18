package videoframes

import (
	"bytes"
	"context"
	"errors"
	"image/jpeg"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestFit4KSize(t *testing.T) {
	for _, dims := range [][4]int{
		{1280, 720, 3840, 2160}, {1920, 1080, 3840, 2160}, {2560, 1440, 3840, 2160},
		{1440, 2560, 2160, 3840}, {2048, 1080, 3840, 2025}, {1600, 1200, 2880, 2160},
		{3840, 2160, 3840, 2160}, {5120, 2880, 5120, 2880},
	} {
		w, h := fit4KSize(dims[0], dims[1])
		if w != dims[2] || h != dims[3] {
			t.Errorf("fit4KSize(%d,%d) = %d×%d, want %d×%d", dims[0], dims[1], w, h, dims[2], dims[3])
		}
	}
}

func TestExtractionWithTimedGPS(t *testing.T) {
	ff, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("FFmpeg unavailable")
	}
	// The test runs multiple complete extractions, including a resumed fusion pass under -race.
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	dir := t.TempDir()
	sub := filepath.Join(dir, "position.srt")
	if err = os.WriteFile(sub, []byte("1\n00:00:00,000 --> 00:00:01,000\nGPS (120.0044, 30.2407, 22), H 35.10m\n"), 0600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "flight.mp4")
	if b, err := exec.CommandContext(ctx, ff, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1024x576:rate=24:duration=2", "-i", sub, "-c:v", "mpeg4", "-c:s", "mov_text", path).CombinedOutput(); err != nil {
		t.Fatalf("fixture: %v %s", err, b)
	}
	preview, err := Preview(ctx, ff, path)
	if err != nil {
		t.Fatal(err)
	}
	if preview.Width != 1024 || preview.Height != 576 {
		t.Fatalf("source dimensions: %d × %d", preview.Width, preview.Height)
	}
	thumbnail, err := jpeg.DecodeConfig(bytes.NewReader(preview.JPEG))
	if err != nil {
		t.Fatal(err)
	}
	if thumbnail.Width != 960 || thumbnail.Height != 540 {
		t.Fatalf("thumbnail dimensions: %d × %d", thumbnail.Width, thumbnail.Height)
	}
	roi := Region{.2, .25, .4, .4}
	photos := filepath.Join(dir, "选中的照片目录")
	result, err := Extract(ctx, ff, path, photos, &roi, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result.Width != preview.Width || result.Height != preview.Height || result.Count < 2 || result.Tracked == 0 || result.Positioned == 0 || result.Positioned == result.Count || result.Relative != result.Positioned {
		t.Fatalf("unexpected selection: %+v", result)
	}
	if result.Photos != photos {
		t.Fatalf("saved to %q, want %q", result.Photos, photos)
	}
	control := Control{PauseFile: filepath.Join(dir, "pause"), CheckpointDir: filepath.Join(dir, "checkpoint")}
	_, err = ExtractControlled(ctx, ff, path, photos, Options{Region: &roi}, control, func(p Progress) {
		if p.Phase == "select" && p.Seconds > 0.6 {
			if err := os.WriteFile(control.PauseFile, nil, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	if !errors.Is(err, ErrPaused) {
		t.Fatalf("expected pause, got %v", err)
	}
	if err := os.Remove(control.PauseFile); err != nil {
		t.Fatal(err)
	}
	control.Resume = true
	// Reusing the complete run's output checks image bytes as well as frame times.
	repeated, err := ExtractControlled(ctx, ff, path, photos, Options{Region: &roi}, control, nil)
	if len(result.Files) != result.Count || len(repeated.Files) != 0 {
		t.Fatal("仅应登记本次新建的帧文件")
	}
	result.Files = nil
	if err != nil || !reflect.DeepEqual(repeated, result) {
		t.Fatalf("repeat: %+v %v", repeated, err)
	}
	files, err := os.ReadDir(photos)
	if err != nil || len(files) != result.Count {
		t.Fatalf("published directory: %v %v", files, err)
	}
	for _, f := range files {
		data, err := os.ReadFile(filepath.Join(result.Photos, f.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := jpeg.Decode(bytes.NewReader(data)); err != nil {
			t.Fatal(err)
		}
		if !bytes.Contains(data, []byte("FrameTimeMilliseconds")) {
			t.Fatal("missing original timestamp")
		}
	}
	control.Resume = false
	options := Options{Region: &roi, SuperResolution: true}
	_, err = ExtractControlled(ctx, ff, path, photos, options, control, func(p Progress) {
		if p.Phase == "super-resolution" && p.Count == 1 {
			if err := os.WriteFile(control.PauseFile, nil, 0600); err != nil {
				t.Fatal(err)
			}
		}
	})
	if !errors.Is(err, ErrPaused) {
		t.Fatalf("pause during fusion: %v", err)
	}
	if err = os.Remove(control.PauseFile); err != nil {
		t.Fatal(err)
	}
	control.Resume = true
	sr, err := ExtractControlled(ctx, ff, path, photos, options, control, nil)
	if err != nil || !sr.SuperResolution || sr.Width != 2*result.Width || sr.Height != 2*result.Height || sr.Count != result.Count || sr.Positioned != result.Positioned || sr.Tracked != result.Tracked {
		t.Fatalf("super-resolution: %+v %v", sr, err)
	}
	for _, f := range files {
		name := strings.Replace(f.Name(), "_frame_", "_sr2x_frame_", 1)
		data, err := os.ReadFile(filepath.Join(photos, name))
		if err != nil {
			t.Fatal(err)
		}
		cfg, err := jpeg.DecodeConfig(bytes.NewReader(data))
		if err != nil || cfg.Width != sr.Width || cfg.Height != sr.Height || !bytes.Contains(data, []byte("FrameTimeMilliseconds")) {
			t.Fatalf("super-resolution file %s: %+v %v", name, cfg, err)
		}
	}
}

func TestExtractionRejectsMissingPosition(t *testing.T) {
	ff, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("FFmpeg unavailable")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "without-telemetry.mp4")
	if data, err := exec.CommandContext(t.Context(), ff, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=2", "-c:v", "mpeg4", path).CombinedOutput(); err != nil {
		t.Fatalf("fixture: %v %s", err, data)
	}
	photos := filepath.Join(dir, "photos")
	_, err = Extract(t.Context(), ff, path, photos, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "经纬度和高度") {
		t.Fatalf("expected missing metric position error, got %v", err)
	}
	entries, readErr := os.ReadDir(photos)
	if readErr != nil || len(entries) != 0 {
		t.Fatalf("unpositioned extraction published files: %v %v", entries, readErr)
	}
}

func TestPublishConflictPreservesExistingFiles(t *testing.T) {
	stage, photos := t.TempDir(), t.TempDir()
	names := []string{"a.jpg", "b.jpg", "c.jpg"}
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(stage, name), []byte("frame"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	for name, data := range map[string]string{"a.jpg": "frame", "c.jpg": "other"} {
		if err := os.WriteFile(filepath.Join(photos, name), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := publishFrames(context.Background(), stage, photos, names); err == nil {
		t.Fatal("missing conflict")
	}
	for name, want := range map[string]string{"a.jpg": "frame", "c.jpg": "other"} {
		data, err := os.ReadFile(filepath.Join(photos, name))
		if err != nil || string(data) != want {
			t.Fatalf("%s: %s %v", name, data, err)
		}
	}
	if _, err := os.Stat(filepath.Join(photos, "b.jpg")); !os.IsNotExist(err) {
		t.Fatal("partial import", err)
	}
}

func TestStillViewDoesNotAccumulatePhotos(t *testing.T) {
	s := selector{}
	plane := make([]byte, 160*90)
	for i := range 45 {
		s.add(plane, 160, 90, candidate{Index: i, MS: int64(i * 50)})
	}
	s.flush()
	if len(s.Selected) != 1 {
		t.Fatalf("static view retained %d times", len(s.Selected))
	}
}

func TestTimedSubtitleFormats(t *testing.T) {
	s := "1\n00:00:00,100 --> 00:00:00,600\n[latitude: -30.1] [longitude: 120.5] [rel_alt: 10.5 abs_alt: 23.7]\n\n2\n00:00:00,700 --> 00:00:01,000\nGPS (-, -, 3), H 8m\n"
	c := parseCues(s)
	if len(c) != 1 || c[0].start != 100 || c[0].end != 600 || c[0].lat != -30.1 ||
		c[0].absoluteAltitude == nil || *c[0].absoluteAltitude != 23.7 || c[0].relativeAltitude == nil || *c[0].relativeAltitude != 10.5 {
		t.Fatalf("%+v", c)
	}
}
