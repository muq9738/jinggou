// Package videoframes selects full-resolution photographs from a local video.
package videoframes

import (
	"image"
	"math"
	"sort"
)

// Region uses fractions of the first displayed frame (after display rotation).
type Region struct{ X, Y, W, H float64 }

func (r Region) Valid() bool {
	return r.X >= 0 && r.Y >= 0 && r.W >= 0.02 && r.H >= 0.02 && r.X+r.W <= 1.000001 && r.Y+r.H <= 1.000001
}

// Motion is measured on a small luminance image. Sharpness is always measured
// on the original luminance plane, so a downscaled preview cannot hide blur.
func thumbnail(p []byte, w, h int) *image.Gray {
	tw := min(256, w)
	th := max(1, h*tw/w)
	im := image.NewGray(image.Rect(0, 0, tw, th))
	for y := 0; y < th; y++ {
		for x := 0; x < tw; x++ {
			sx, sy := x*w/tw, y*h/th
			dx, dy := min(w-1, sx+w/tw/2), min(h-1, sy+h/th/2)
			im.Pix[y*tw+x] = byte((int(p[sy*w+sx]) + int(p[sy*w+dx]) + int(p[dy*w+sx]) + int(p[dy*w+dx])) / 4)
		}
	}
	return im
}

type shift struct{ dx, dy float64 }

func median(a []float64) float64 { sort.Float64s(a); return a[len(a)/2] }
func motion(a, b *image.Gray, r Region) (shift, float64, bool) {
	if a.Rect != b.Rect {
		return shift{}, 0, false
	}
	w, h := a.Stride, a.Rect.Dy()
	var xs, ys, lengths []float64
	const radius = 9
	const margin = radius + 3
	for j := 0; j < 4; j++ {
		for i := 0; i < 5; i++ {
			x := int((r.X + r.W*(float64(i)+0.5)/5) * float64(w))
			y := int((r.Y + r.H*(float64(j)+0.5)/4) * float64(h))
			if x < margin || y < margin || x >= w-margin || y >= h-margin {
				continue
			}
			var sum, sum2 int
			for yy := -2; yy <= 2; yy++ {
				for xx := -2; xx <= 2; xx++ {
					v := int(a.Pix[(y+yy)*w+x+xx])
					sum += v
					sum2 += v * v
				}
			}
			if 25*sum2-sum*sum < 25*25*36 {
				continue
			}
			best, bx, by := 1<<30, 0, 0
			var costs [2*radius + 1][2*radius + 1]int
			for dy := -radius; dy <= radius; dy++ {
				for dx := -radius; dx <= radius; dx++ {
					cost := 0
					for yy := -2; yy <= 2; yy++ {
						p := (y+yy)*w + x - 2
						q := p + dy*w + dx
						for k := 0; k < 5; k++ {
							d := int(a.Pix[p+k]) - int(b.Pix[q+k])
							if d < 0 {
								d = -d
							}
							cost += d
						}
					}
					costs[dy+radius][dx+radius] = cost
					if cost < best {
						best, bx, by = cost, dx, dy
					}
				}
			}
			if best > 25*20 || bx == radius || bx == -radius || by == radius || by == -radius {
				continue
			}
			ambiguous := false
			for yy, row := range costs {
				for xx, c := range row {
					if (abs(xx-radius-bx) > 1 || abs(yy-radius-by) > 1) && c <= best+20 {
						ambiguous = true
					}
				}
			}
			if ambiguous {
				continue
			}
			// Parabolic interpolation reduces cumulative rounding drift during slow pans.
			offset := func(l, c, r int) float64 {
				d := l + r - 2*c
				if d <= 0 {
					return 0
				}
				return float64(l-r) / (2 * float64(d))
			}
			iy, ix := by+radius, bx+radius
			dx := float64(bx) + offset(costs[iy][ix-1], best, costs[iy][ix+1])
			dy := float64(by) + offset(costs[iy-1][ix], best, costs[iy+1][ix])
			xs = append(xs, dx)
			ys = append(ys, dy)
			lengths = append(lengths, math.Hypot(dx, dy))
		}
	}
	if len(xs) < 4 {
		// A motionless low-texture wall may have no unambiguous patches.
		if r == whole {
			var difference int
			for i, value := range a.Pix {
				difference += abs(int(value) - int(b.Pix[i]))
			}
			if difference < 2*len(a.Pix) {
				return shift{}, 0, true
			}
		}
		return shift{}, 0, false
	}
	return shift{median(xs) / float64(w), median(ys) / float64(h)}, median(lengths) / float64(w), true
}
func abs(i int) int {
	if i < 0 {
		return -i
	}
	return i
}

var whole = Region{0, 0, 1, 1}

func detail(p []byte, w, h int, r Region) float64 {
	var scores []float64
	for _, point := range [][2]float64{{.28, .28}, {.72, .28}, {.5, .5}, {.28, .72}, {.72, .72}} {
		cx := int((r.X + r.W*point[0]) * float64(w))
		cy := int((r.Y + r.H*point[1]) * float64(h))
		rad := min(32, max(3, int(math.Min(r.W*float64(w), r.H*float64(h))*.12)))
		var lap, grad float64
		var clipped, n int
		for y := max(1, cy-rad); y < min(h-1, cy+rad); y++ {
			for x := max(1, cx-rad); x < min(w-1, cx+rad); x++ {
				i := y*w + x
				c := int(p[i])
				dx := int(p[i+1]) - c
				dy := int(p[i+w]) - c
				l := dx + dy + int(p[i-1]) + int(p[i-w]) - 2*c
				lap += float64(l * l)
				grad += float64(dx*dx + dy*dy)
				if c >= 249 || c <= 5 {
					clipped++
				}
				n++
			}
		}
		if n > 0 {
			scores = append(scores, lap/(grad+float64(n)*12)*(1-float64(clipped)/float64(n)))
		}
	}
	if len(scores) == 0 {
		return 0
	}
	return median(scores)
}

type candidate struct {
	Index   int
	MS      int64
	Score   float64
	View    *image.Gray
	Tracked bool
}
type selector struct {
	Region   Region
	Tracking bool
	Previous *image.Gray
	Window   []candidate
	Selected []candidate
	Started  int64
}

func (s *selector) add(p []byte, w, h int, c candidate) {
	c.View = thumbnail(p, w, h)
	r := whole
	if s.Tracking && s.Previous != nil {
		delta, _, ok := motion(s.Previous, c.View, s.Region)
		if ok {
			s.Region.X += delta.dx
			s.Region.Y += delta.dy
		}
		s.Tracking = ok && s.Region.Valid()
	}
	if s.Tracking {
		r = s.Region
		c.Tracked = true
	}
	c.Score = detail(p, w, h, r)
	s.Previous = c.View
	if len(s.Window) > 0 {
		_, distance, ok := motion(s.Window[0].View, c.View, whole)
		if c.MS-s.Started >= 500 || !ok || distance > .027 {
			s.flush()
		}
	}
	if len(s.Window) == 0 {
		s.Started = c.MS
	}
	s.Window = append(s.Window, c)
}
func (s *selector) flush() {
	if len(s.Window) == 0 {
		return
	}
	best := s.Window[0]
	for _, v := range s.Window[1:] {
		if v.Tracked == best.Tracked && v.Score > best.Score || v.Tracked && !best.Tracked {
			best = v
		}
	}
	s.Window = s.Window[:0]
	if n := len(s.Selected); n > 0 {
		prev := &s.Selected[n-1]
		_, d, ok := motion(prev.View, best.View, whole)
		if ok && d < .008 {
			return
		}
		prev.View = nil
	}
	s.Selected = append(s.Selected, best)
}
