package videoframes

import (
	"context"
	"image"
	"math"
)

// Double a plane with a separable Catmull-Rom kernel. Source pixel centres
// land between output pixels (the same field of view as the selected frame).
func doublePlane(src []byte, stride, w, h int, dst []byte, pitch int) {
	rows := make([]int16, 5*2*w)
	last := -1
	for y := 0; y < h; y++ {
		for last < min(h-1, y+2) {
			last++
			r := rows[(last%5)*2*w:]
			line := src[last*stride:][:w]
			for x, b := range line {
				a, c := int(line[max(0, x-1)]), int(line[min(w-1, x+1)])
				r[2*x] = int16((-3*int(line[max(0, x-2)]) + 29*a + 111*int(b) - 9*c + 64) >> 7)
				r[2*x+1] = int16((-9*a + 111*int(b) + 29*c - 3*int(line[min(w-1, x+2)]) + 64) >> 7)
			}
		}
		// Five horizontal rows are needed for a pair of output rows.
		// Each individual output row uses only four.
		for phase := 0; phase < 2; phase++ {
			if 2*y+phase >= len(dst)/pitch {
				break
			}
			base := y - 2 + phase
			var a [4][]int16
			for k := range a {
				a[k] = rows[(min(h-1, max(0, base+k))%5)*2*w:]
			}
			line := dst[(2*y+phase)*pitch:]
			for x := 0; x < 2*w && x < pitch; x++ {
				v := -3*int(a[0][x]) + 29*int(a[1][x]) + 111*int(a[2][x]) - 9*int(a[3][x])
				if phase == 1 {
					v = -9*int(a[0][x]) + 111*int(a[1][x]) + 29*int(a[2][x]) - 3*int(a[3][x])
				}
				line[x] = byte(min(255, max(0, (v+64)>>7)))
			}
		}
	}
}

const fusionTile = 40
const tileMargin = 3 // neighbouring patches overlap at depth and motion boundaries

func edgeWeight(i, start, end, limit int) float32 {
	const ramp = 4 * tileMargin
	if start > 0 && i < ramp {
		return (float32(i) + .5) / ramp
	}
	if end < limit && end-start-i <= ramp {
		return (float32(end-start-i) - .5) / ramp
	}
	return 1
}

// Low-pass only the registration input: fine aliases can otherwise favour a
// wrong displacement on repetitive tiles and roof lines.
func registrationPlane(f *image.YCbCr) *image.Gray {
	g := image.NewGray(f.Rect)
	w, h := g.Rect.Dx(), g.Rect.Dy()
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			p := y*f.YStride + x
			s := f.YStride
			g.Pix[y*g.Stride+x] = byte((int(f.Y[p-s-1]) + 2*int(f.Y[p-s]) + int(f.Y[p-s+1]) + 2*int(f.Y[p-1]) + 4*int(f.Y[p]) + 2*int(f.Y[p+1]) + int(f.Y[p+s-1]) + 2*int(f.Y[p+s]) + int(f.Y[p+s+1]) + 8) >> 4)
		}
	}
	return g
}

// Estimate translation from a sparse patch around a coarse global prior
// (initDX, initDY), then refine the integer minimum of squared error in both
// axes. Reject weak, repeated, and out-of-range matches.
func registerPatch(ref, other *image.Gray, x, y int, initDX, initDY float64) (dx, dy float64, ok bool) {
	const radius, patch = 5, 9
	w, h := ref.Rect.Dx(), ref.Rect.Dy()
	baseX, baseY := int(math.Round(initDX)), int(math.Round(initDY))
	if x < patch+1 || x >= w-patch-1 || y < patch+1 || y >= h-patch-1 {
		return
	}
	ox, oy := x+baseX, y+baseY
	if ox < radius+patch || ox >= w-radius-patch || oy < radius+patch || oy >= h-radius-patch {
		return
	}
	var sample [49]int
	var offsets [49]int
	var n, sum, squares int
	for py := -patch; py <= patch; py += 3 {
		for px := -patch; px <= patch; px += 3 {
			i := (y+py)*ref.Stride + x + px
			v := int(ref.Pix[i])
			sample[n] = v
			offsets[n] = i
			n++
			sum += v
			squares += v * v
		}
	}
	if squares*n-sum*sum < n*n*20 {
		return
	}
	var costs [2*radius + 1][2*radius + 1]int
	best, bx, by := math.MaxInt, 0, 0
	for sy := -radius; sy <= radius; sy++ {
		for sx := -radius; sx <= radius; sx++ {
			offset := (baseY+sy)*other.Stride + (baseX + sx)
			cost := 0
			for k, v := range sample {
				d := v - int(other.Pix[offsets[k]+offset])
				cost += d * d
			}
			costs[sy+radius][sx+radius] = cost
			if cost < best {
				best, bx, by = cost, sx, sy
			}
		}
	}
	if abs(bx) == radius || abs(by) == radius || best > n*20*20 {
		return
	}
	for iy, row := range costs {
		for ix, cost := range row {
			if (abs(ix-radius-bx) > 1 || abs(iy-radius-by) > 1) && cost <= best+max(n*2, best/8) {
				return
			}
		}
	}
	refine := func(a, b int) float64 {
		curvature := a + b - 2*best
		if curvature <= 0 {
			return 0
		}
		return max(-.5, min(.5, float64(a-b)/(2*float64(curvature))))
	}
	ix, iy := bx+radius, by+radius
	fx := refine(costs[iy][ix-1], costs[iy][ix+1])
	fy := refine(costs[iy-1][ix], costs[iy+1][ix])
	dx, dy = float64(baseX+bx)+fx, float64(baseY+by)+fy
	// Joint Lucas–Kanade refinement accounts for correlation between x and y
	// gradients (particularly important for a diagonal edge).
	for iter := 0; iter < 4; iter++ {
		ix, iy := int(math.Floor(dx)), int(math.Floor(dy))
		fx, fy := dx-float64(ix), dy-float64(iy)
		var xx, xy, yy, xt, yt float64
		for k, p := range offsets {
			q := p + iy*other.Stride + ix
			a, b := float64(other.Pix[q]), float64(other.Pix[q+1])
			c, d := float64(other.Pix[q+other.Stride]), float64(other.Pix[q+other.Stride+1])
			value := (1-fy)*(a+(b-a)*fx) + fy*(c+(d-c)*fx)
			gx := .5*((1-fy)*(b-a)+fy*(d-c)) + .25*(float64(ref.Pix[p+1])-float64(ref.Pix[p-1]))
			gy := .5*((1-fx)*(c-a)+fx*(d-b)) + .25*(float64(ref.Pix[p+ref.Stride])-float64(ref.Pix[p-ref.Stride]))
			res := float64(sample[k]) - value
			xx += gx * gx
			xy += gx * gy
			yy += gy * gy
			xt += gx * res
			yt += gy * res
		}
		det := xx*yy - xy*xy
		if det < .002*(xx+yy)*(xx+yy) || det < 1 {
			return 0, 0, false
		}
		stepX, stepY := (yy*xt-xy*yt)/det, (xx*yt-xy*xt)/det
		dx += min(.5, max(-.5, stepX))
		dy += min(.5, max(-.5, stepY))
		if math.Abs(dx-float64(baseX)) >= radius || math.Abs(dy-float64(baseY)) >= radius {
			return 0, 0, false
		}
		if math.Abs(stepX)+math.Abs(stepY) < .015 {
			break
		}
	}
	if math.Abs(dx-math.Round(dx))+math.Abs(dy-math.Round(dy)) < .05 {
		return 0, 0, false
	}
	return dx, dy, true
}

type tileAccumulator struct {
	residual, weight [4 * (fusionTile + 2*tileMargin) * (fusionTile + 2*tileMargin)]float32
}

// Scatter each observation into the four high-resolution pixels around its measured position.
func (tile *tileAccumulator) project(base []byte, stride int, other *image.YCbCr, rect image.Rectangle, dx, dy float64) bool {
	w, h := other.Rect.Dx(), other.Rect.Dy()
	x, y := rect.Min.X, rect.Min.Y
	tw, th := rect.Dx(), rect.Dy()
	matched := false
	// ref(x,y) corresponds to other(x+dx,y+dy).
	ox, oy := .5-2*dx, .5-2*dy
	ix, iy := int(math.Floor(ox)), int(math.Floor(oy))
	fx, fy := float32(ox-float64(ix)), float32(oy-float64(iy))
	weights := [4]float32{(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy}
	for sy := max(0, y+int(math.Floor(dy))-1); sy < min(h, y+th+int(math.Ceil(dy))+1); sy++ {
		hy := 2*sy + iy
		if hy < 0 || hy+1 >= 2*h || hy+1 < 2*y || hy >= 2*(y+th) {
			continue
		}
		for sx := max(0, x+int(math.Floor(dx))-1); sx < min(w, x+tw+int(math.Ceil(dx))+1); sx++ {
			hx := 2*sx + ix
			if hx < 0 || hx+1 >= 2*w || hx+1 < 2*x || hx >= 2*(x+tw) {
				continue
			}
			p := hy*stride + hx
			pred := weights[0]*float32(base[p]) + weights[1]*float32(base[p+1]) + weights[2]*float32(base[p+stride]) + weights[3]*float32(base[p+stride+1])
			diff := float32(other.Y[sy*other.YStride+sx]) - pred
			confidence := 1 - float32(math.Abs(float64(diff)))/36
			if confidence <= 0 {
				continue
			} // occlusion, reflection or inconsistent local motion
			for k, weightK := range weights {
				lx, ly := hx+(k&1)-2*x, hy+(k>>1)-2*y
				if lx < 0 || lx >= 2*tw || ly < 0 || ly >= 2*th {
					continue
				}
				i := ly*2*tw + lx
				wt := weightK * confidence
				tile.weight[i] += wt
				tile.residual[i] += wt * diff
			}
			matched = true
		}
	}
	return matched
}

// Back-project neighbouring luminance samples onto the doubled reference grid.
// The residual is measured at each sample's actual subpixel position. Chroma
// and unmatched areas derive exclusively from the centre frame.
func fuse2x(ctx context.Context, ref *image.YCbCr, neighbors []*image.YCbCr) (*image.YCbCr, bool, error) {
	w, h := ref.Rect.Dx(), ref.Rect.Dy()
	dst := image.NewYCbCr(image.Rect(0, 0, 2*w, 2*h), image.YCbCrSubsampleRatio420)
	doublePlane(ref.Y, ref.YStride, w, h, dst.Y, dst.YStride)
	cw, ch := (w+1)/2, (h+1)/2
	doublePlane(ref.Cb, ref.CStride, cw, ch, dst.Cb, dst.CStride)
	doublePlane(ref.Cr, ref.CStride, cw, ch, dst.Cr, dst.CStride)
	base := append([]byte(nil), dst.Y...)
	used := false
	refGray := registrationPlane(ref)
	refThumb := thumbnailStrided(ref.Y, ref.YStride, w, h)
	gray := make([]*image.Gray, len(neighbors))
	initShifts := make([]shift, len(neighbors))
	for i, f := range neighbors {
		gray[i] = registrationPlane(f)
		otherThumb := thumbnailStrided(f.Y, f.YStride, w, h)
		if gShift, _, ok := motion(refThumb, otherThumb, whole); ok {
			gx, gy := gShift.dx*float64(w), gShift.dy*float64(h)
			if math.Abs(gx) <= float64(w)/6 && math.Abs(gy) <= float64(h)/6 {
				initShifts[i] = shift{dx: gx, dy: gy}
			}
		}
	}
	for y := 0; y < h; y += fusionTile {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		for x := 0; x < w; x += fusionTile {
			tw, th := min(w-x, fusionTile), min(h-y, fusionTile)
			rect := image.Rect(x-tileMargin, y-tileMargin, x+tw+tileMargin, y+th+tileMargin).Intersect(ref.Rect)
			var tile tileAccumulator
			matched := false
			for j, other := range neighbors {
				dx, dy, ok := registerPatch(refGray, gray[j], x+tw/2, y+th/2, initShifts[j].dx, initShifts[j].dy)
				if !ok {
					continue
				}
				if tile.project(base, dst.YStride, other, rect, dx, dy) {
					matched = true
				}
			}
			if !matched {
				continue
			}
			used = true
			for ly := 0; ly < 2*rect.Dy(); ly++ {
				wy := edgeWeight(ly, 2*rect.Min.Y, 2*rect.Max.Y, 2*h)
				for lx := 0; lx < 2*rect.Dx(); lx++ {
					i := ly*2*rect.Dx() + lx
					p := (2*rect.Min.Y+ly)*dst.YStride + 2*rect.Min.X + lx
					blend := wy * edgeWeight(lx, 2*rect.Min.X, 2*rect.Max.X, 2*w)
					v := float32(dst.Y[p]) + blend*tile.residual[i]/(.45+tile.weight[i])
					dst.Y[p] = byte(min(255, max(0, v+.5)))
				}
			}
		}
	}
	if err := refineLuminance(ctx, ref, dst); err != nil {
		return nil, false, err
	}
	return dst, used, nil
}
