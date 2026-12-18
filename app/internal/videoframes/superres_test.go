package videoframes

import (
	"bytes"
	"context"
	"image"
	"math"
	"testing"
)

func TestBackProjectionAgainstBoxSampledScene(t *testing.T) {
	const w, h = 39, 31
	scene := func(x, y int) float64 {
		return 128 + 42*math.Sin(0.83*float64(x)+0.3*float64(y)) + 33*math.Cos(0.92*float64(y))
	}
	ref := image.NewYCbCr(image.Rect(0, 0, w, h), image.YCbCrSubsampleRatio420)
	for y := range h {
		for x := range w {
			sum := scene(2*x, 2*y) + scene(2*x+1, 2*y) + scene(2*x, 2*y+1) + scene(2*x+1, 2*y+1)
			ref.Y[y*ref.YStride+x] = byte(math.Round(sum / 4))
		}
	}
	out, used, err := fuse2x(context.Background(), ref, nil)
	if err != nil || used {
		t.Fatalf("reference-only reconstruction: neighbor used=%t, err=%v", used, err)
	}
	base := make([]byte, len(out.Y))
	doublePlane(ref.Y, ref.YStride, w, h, base, out.YStride)
	var before, after float64
	for y := range 2 * h {
		for x := range 2 * w {
			p := y*out.YStride + x
			before += math.Pow(float64(base[p])-scene(x, y), 2)
			after += math.Pow(float64(out.Y[p])-scene(x, y), 2)
		}
	}
	t.Logf("2x luminance RMSE: interpolation %.2f, refined %.2f", math.Sqrt(before/float64(len(base))), math.Sqrt(after/float64(len(base))))
	if after >= before/2 {
		t.Fatal("reference-frame refinement did not recover the box-sampled scene")
	}
}

func TestSubpixelFusionAgainstKnownScene(t *testing.T) {
	const w, h = 161, 123
	// Band-limited detail with independent texture in both directions. Render
	// each observation at a known displacement, then compare to the 2× truth.
	scene := func(x, y float64) float64 {
		return 124 + 18*math.Cos(.31*x+.09*y) + 20*math.Sin(.57*y-.19*x) + 17*math.Cos(2.3*x+.13*y) + 12*math.Sin(1.78*y+.27*x) + 10*math.Sin(.08*x+.04*y)
	}
	frame := func(dx, dy float64) *image.YCbCr {
		f := image.NewYCbCr(image.Rect(0, 0, w, h), image.YCbCrSubsampleRatio420)
		for y := range h {
			for x := range w {
				f.Y[y*w+x] = byte(math.Round(scene(float64(x)-dx, float64(y)-dy)))
			}
		}
		return f
	}
	ref := frame(0, 0)
	base, _, err := fuse2x(context.Background(), ref, nil)
	if err != nil {
		t.Fatal(err)
	}
	out, used, err := fuse2x(context.Background(), ref, []*image.YCbCr{frame(.5, 0), frame(0, .5), frame(.5, .5), frame(-.5, .5)})
	if err != nil || !used {
		t.Fatalf("missing fusion: %v", err)
	}
	var single, multi float64
	var n int
	for y := 16; y < 2*h-16; y++ {
		for x := 16; x < 2*w-16; x++ {
			truth := scene(float64(x)/2-.25, float64(y)/2-.25)
			i := y*out.YStride + x
			single += math.Pow(float64(base.Y[i])-truth, 2)
			multi += math.Pow(float64(out.Y[i])-truth, 2)
			n++
		}
	}
	t.Logf("luminance RMSE: single %.3f, multi %.3f", math.Sqrt(single/float64(n)), math.Sqrt(multi/float64(n)))
	if multi >= single*.98 {
		t.Fatal("registered observations did not improve reconstruction")
	}
	blank := image.NewYCbCr(ref.Rect, ref.SubsampleRatio)
	fallback, used, err := fuse2x(context.Background(), ref, []*image.YCbCr{blank})
	if err != nil || used || !bytes.Equal(base.Y, fallback.Y) {
		t.Fatalf("scene cut must fall back to centre frame: %v", err)
	}
}

func TestSubpixelFusionWithLargeMotion(t *testing.T) {
	const w, h = 240, 160
	scene := func(x, y float64) float64 {
		return 124 + 22*math.Cos(.17*x+.09*y) + 24*math.Sin(.23*y-.13*x) + 18*math.Cos(1.7*x+.11*y) + 14*math.Sin(1.5*y+.19*x)
	}
	frame := func(dx, dy float64) *image.YCbCr {
		f := image.NewYCbCr(image.Rect(0, 0, w, h), image.YCbCrSubsampleRatio420)
		for y := range h {
			for x := range w {
				f.Y[y*w+x] = byte(math.Round(scene(float64(x)-dx, float64(y)-dy)))
			}
		}
		return f
	}
	ref := frame(0, 0)
	base, _, err := fuse2x(context.Background(), ref, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Shifts of +/-7.5 to +/-10.5 px exceed the +/-5 px local window and require coarse global alignment.
	out, used, err := fuse2x(context.Background(), ref, []*image.YCbCr{frame(7.5, -2.5), frame(-8.5, 3.5), frame(10.5, -4.5)})
	if err != nil || !used {
		t.Fatalf("large-motion fusion did not register: used=%v err=%v", used, err)
	}
	var single, multi float64
	var n int
	for y := 48; y < 2*h-48; y++ {
		for x := 48; x < 2*w-48; x++ {
			truth := scene(float64(x)/2-.25, float64(y)/2-.25)
			i := y*out.YStride + x
			single += math.Pow(float64(base.Y[i])-truth, 2)
			multi += math.Pow(float64(out.Y[i])-truth, 2)
			n++
		}
	}
	t.Logf("large-motion RMSE: single %.3f, multi %.3f", math.Sqrt(single/float64(n)), math.Sqrt(multi/float64(n)))
	if multi >= single*.98 {
		t.Fatal("coarse-to-fine large-motion fusion did not improve reconstruction")
	}
}
