package gaussian

import (
	"slices"
	"strconv"
	"testing"
)

func TestBrushEnvIsolatesPhotoJobs(t *testing.T) {
	input := []string{
		"PATH=/bin", "BRUSH_PHOTO_TARGETS=another-job", "brush_photo_weight=1", "BRUSH_VIEW_RECORD=a.tsv",
		"Brush_View_Replay=b.tsv", "BRUSH_VIEW_SINGLE=1", "BRUSH_GROWTH_SEED=1", "BRUSH_SORT_PARENTS=1",
		"BRUSH_CUBE_SEED=1", "BRUSH_CUBE_STEP=1", "RAYON_NUM_THREADS=17", "RUST_LOG=debug",
		"=D:=D:\\cache", "WGPU_BACKEND=metal", "OTHER=BRUSH_PHOTO_TARGETS=kept",
	}
	want := []string{"PATH=/bin", "=D:=D:\\cache", "WGPU_BACKEND=metal", "OTHER=BRUSH_PHOTO_TARGETS=kept",
		"RUST_LOG=brush_cli=info,brush_dataset=warn", "RAYON_NUM_THREADS=2"}
	original := slices.Clone(input)
	if got := brushEnv(input); !slices.Equal(got, want) || !slices.Equal(input, original) {
		t.Fatalf("unexpected child or parent environment %v / %v", got, input)
	}
}

func TestGrowthStopsBeforeFinalRefinement(t *testing.T) {
	for name, p := range presets {
		t.Run(name, func(t *testing.T) {
			args := p.brushArgs(t.TempDir())
			value := func(key string) int {
				t.Helper()
				i := slices.Index(args, key)
				if i < 0 || i+1 >= len(args) {
					t.Fatalf("missing %s", key)
				}
				n, err := strconv.Atoi(args[i+1])
				if err != nil {
					t.Fatal(err)
				}
				return n
			}
			stop := value("--growth-stop-iter")
			steps := value("--total-steps")
			if stop < steps*55/100 || stop > steps*65/100 {
				t.Fatalf("growth stops at %d of %d", stop, steps)
			}
			if value("--export-every") != steps {
				t.Fatal("only the finished model should be exported")
			}
		})
	}
}

func TestFusionRefinementDoesNotDensify(t *testing.T) {
	for name, p := range presets {
		if name == "quick" {
			if p.refineSteps != 0 {
				t.Fatal("quick preview should skip the extra GPU pass")
			}
			continue
		}
		t.Run(name, func(t *testing.T) {
			args := p.refineArgs(t.TempDir())
			for key, value := range map[string]string{
				"--total-steps":       strconv.Itoa(p.refineSteps),
				"--export-every":      strconv.Itoa(p.refineSteps),
				"--refine-every":      strconv.Itoa(p.refineSteps + 1),
				"--mean-noise-weight": "0",
				"--sh-degree":         strconv.Itoa(p.degree),
				"--export-name":       "refined.ply",
			} {
				i := slices.Index(args, key)
				if i < 0 || i+1 >= len(args) || args[i+1] != value {
					t.Errorf("expected %s %s, got %v", key, value, args)
				}
			}
		})
	}
}

func TestAppearanceTrainingKeepsTopology(t *testing.T) {
	p := presets["balanced"]
	args := p.appearanceArgs(t.TempDir())
	for k, want := range map[string]string{
		"--total-steps":  strconv.Itoa(appearanceSteps),
		"--export-every": strconv.Itoa(appearanceSteps),
		"--refine-every": strconv.Itoa(appearanceSteps + 1),
		"--lr-opac":      "0", "--lr-rotation": "0", "--mean-noise-weight": "0",
		"--export-name": "radiance.ply", "--sh-degree": strconv.Itoa(p.degree),
	} {
		if i := slices.Index(args, k); i < 0 || i+1 >= len(args) || args[i+1] != want {
			t.Fatalf("%s must have value %s in %v", k, want, args)
		}
	}
}
