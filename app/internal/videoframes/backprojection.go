package videoframes

import (
	"context"
	"image"
)

// Catmull-Rom at 3/4 of the interval from b to c. Reversing the taps
// gives the other phase, at 1/4, as in doublePlane.
func threeQuarter(a, b, c, d float32) float32 {
	return (-3*a + 29*b + 111*c - 9*d) / 128
}

// Refine the fused luminance against the measured centre frame. Each source
// pixel observes the average of its 2x2 output footprint. Keep intermediate
// estimates in floating point so signed corrections survive all three passes.
func refineLuminance(ctx context.Context, ref, dst *image.YCbCr) error {
	w, h := ref.Rect.Dx(), ref.Rect.Dy()
	pitch := 2 * w
	estimate := make([]float32, len(dst.Y)) // fuse2x owns a tightly packed output
	for i, v := range dst.Y {
		estimate[i] = float32(v)
	}
	residual := make([]float32, w)
	var rows [5][]float32
	for i := range rows {
		rows[i] = make([]float32, pitch)
	}
	for range 3 {
		next := 0
		for y := range h {
			if err := ctx.Err(); err != nil {
				return err
			}
			// Capture the residual rows before applying this pass's corrections.
			for ; next <= min(h-1, y+2); next++ {
				top := estimate[2*next*pitch:]
				bottom := top[pitch:]
				source := ref.Y[next*ref.YStride:]
				for x := range w {
					i := 2 * x
					residual[x] = float32(source[x]) - (top[i]+top[i+1]+bottom[i]+bottom[i+1])/4
				}
				row := rows[next%5]
				for x, c := range residual {
					a, b := residual[max(0, x-2)], residual[max(0, x-1)]
					d, e := residual[min(w-1, x+1)], residual[min(w-1, x+2)]
					row[2*x] = threeQuarter(a, b, c, d)
					row[2*x+1] = threeQuarter(e, d, c, b)
				}
			}
			a, b, c := rows[max(0, y-2)%5], rows[max(0, y-1)%5], rows[y%5]
			d, e := rows[min(h-1, y+1)%5], rows[min(h-1, y+2)%5]
			top := estimate[2*y*pitch:]
			bottom := top[pitch:]
			for x := range pitch {
				top[x] += threeQuarter(a[x], b[x], c[x], d[x])
				bottom[x] += threeQuarter(e[x], d[x], c[x], b[x])
			}
		}
	}
	for i, v := range estimate {
		dst.Y[i] = byte(max(0, min(255, v+.5)))
	}
	return nil
}
