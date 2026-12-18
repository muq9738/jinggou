package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
)

// Opt in only on an NVIDIA workstation. The test preserves successful output
// in the requested empty directory for visual inspection and measurement QA.
func TestCUDAHardware(t *testing.T) {
	source := os.Getenv("JINGGOU_CUDA_PHOTOS")
	if source == "" {
		t.Skip("no hardware test photos configured")
	}
	target := os.Getenv("JINGGOU_CUDA_OUTPUT")
	if !filepath.IsAbs(source) || !filepath.IsAbs(target) {
		t.Fatal("set absolute JINGGOU_CUDA_PHOTOS and JINGGOU_CUDA_OUTPUT paths")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Hour)
	defer cancel()
	if err := run(ctx, jobs.Spec{Type: jobs.Gaussian, Input: source, Output: target, Quality: "balanced", GaussianEngine: jobs.GaussianCUDA}); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(target, "conversion-report.json"))
	if err != nil {
		t.Fatal(err)
	}
	var report struct {
		Engine   string
		Training struct{ Steps, SupervisedViews int }
	}
	if json.Unmarshal(raw, &report) != nil || report.Engine != "cuda" || report.Training.Steps != 4200 || report.Training.SupervisedViews < 3 {
		t.Fatal("incomplete CUDA training")
	}
}
