// Command gaussian-reconstruct runs the product photo pipeline without a GUI,
// HTTP server or OSGB converter. Intended for local engine comparisons.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"time"

	"github.com/muq9738/jinggou/app/internal/gaussian"
	"github.com/muq9738/jinggou/app/internal/jobs"
)

type local struct{ gaussian.Runtime }

func (r local) Convert(ctx context.Context, spec jobs.Spec, _ jobs.Control, sink jobs.Sink) (jobs.Result, error) {
	return r.Reconstruct(ctx, spec, sink)
}

func run(ctx context.Context, spec jobs.Spec) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	r, err := gaussian.Discover(filepath.Dir(exe))
	if err != nil {
		return err
	}
	if spec.GaussianEngine == "" {
		spec.GaussianEngine = jobs.GaussianBrush
		if slices.Contains(r.Engines(), jobs.GaussianOpenMVS) && (spec.Quality == "" || spec.Quality == "full") {
			spec.GaussianEngine = jobs.GaussianOpenMVS
		}
	}
	if spec.Quality == "" && spec.GaussianEngine != jobs.GaussianOpenMVS {
		spec.Quality = "balanced"
	}
	if !slices.Contains(r.Engines(), spec.GaussianEngine) {
		if spec.GaussianEngine == jobs.GaussianOpenMVS && r.OpenMVSError() != "" {
			return errors.New(r.OpenMVSError())
		}
		if spec.GaussianEngine == jobs.GaussianCUDA && r.CUDAError() != "" {
			return errors.New(r.CUDAError())
		}
		return fmt.Errorf("未安装引擎 %s，本机可用 %v", spec.GaussianEngine, r.Engines())
	}
	manager, err := jobs.New(jobs.Config{Runner: local{r}, MaxParallel: 1})
	if err != nil {
		return err
	}
	defer manager.Close()
	if err := ctx.Err(); err != nil {
		return err
	}
	job, err := manager.Submit(spec)
	if err != nil {
		return err
	}
	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()
	for !job.State.Terminal() {
		select {
		case <-ctx.Done():
			_ = manager.Cancel(job.ID)
			return ctx.Err()
		case <-ticker.C:
			prev := job.Progress
			job, err = manager.Get(job.ID)
			if err != nil {
				return err
			}
			p := job.Progress
			if p != prev {
				if p.Total > 0 {
					fmt.Fprintf(os.Stderr, "%s %d/%d\n", p.Stage, p.Done, p.Total)
				} else {
					fmt.Fprintln(os.Stderr, p.Stage)
				}
			}
		}
	}
	if job.State != jobs.StateSucceeded {
		return fmt.Errorf("重建结束 %s %s", job.State, job.Error)
	}
	fmt.Println(filepath.Join(job.Spec.Output, "conversion-report.json"))
	return nil
}

func main() {
	spec := jobs.Spec{Type: jobs.Gaussian}
	flag.StringVar(&spec.GaussianEngine, "engine", "", "openmvs、brush 或 cuda，默认优先已配置的 OpenMVS，其次 Brush")
	flag.StringVar(&spec.Quality, "quality", "", "OpenMVS 用 full，其他引擎用 quick、balanced（默认）、standard 或 high")
	flag.StringVar(&spec.Input, "input", "", "照片目录")
	flag.StringVar(&spec.Output, "output", "", "独立的空输出目录")
	flag.Parse()
	if flag.NArg() != 0 || spec.Input == "" || spec.Output == "" {
		flag.Usage()
		os.Exit(2)
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	err := run(ctx, spec)
	cancel()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
