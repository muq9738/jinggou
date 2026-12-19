package desktop

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"sync"
)

var (
	trayIconOnce sync.Once
	trayIconData []byte
)

// trayIconPNG generates a 32×32 (16pt @2x Retina) monochrome template icon
// depicting the JingGou 3D stepped architectural monolith.
// With TrayOptions.IconIsTemplate=true, macOS & Windows automatically adapt it
// for light/dark menu bars while preserving the three-tier relief shading.
func trayIconPNG() []byte {
	trayIconOnce.Do(func() {
		trayIconData = renderTrayIconPNG(32)
	})
	return trayIconData
}

type pt2D struct {
	x, y float64
}

type face2D struct {
	pts   []pt2D
	alpha float64
}

func renderTrayIconPNG(size int) []byte {
	// Normalized 36×36 isometric canvas matching the 3D sculptural logo silhouette,
	// slightly inset so menu bar rendering has generous optical padding.
	const (
		cx    = 18.0
		cy    = 18.2
		unit  = 3.85
		cos30 = 0.8660254037844386
		sin30 = 0.5
	)
	proj := func(x, y, z float64) pt2D {
		return pt2D{
			x: cx + (x-y)*unit*cos30,
			y: cy + (x+y)*unit*sin30 - z*unit,
		}
	}
	// Shift so bounding box centers cleanly around (18, 18).
	type box struct {
		x0, x1, y0, y1, z0, z1 float64
	}
	volumes := []box{
		{0.00, 4.00, 0.00, 4.00, 0.00, 0.78}, // base plinth
		{0.00, 1.82, 0.00, 1.82, 0.78, 3.88}, // rear tall tower
		{1.96, 4.00, 0.00, 1.72, 0.78, 2.68}, // right wing
		{0.00, 1.72, 1.96, 4.00, 0.78, 1.98}, // front-left terrace
		{2.18, 3.58, 2.18, 3.58, 1.38, 2.78}, // elevated core prism
	}
	minX, maxX := math.Inf(1), math.Inf(-1)
	minY, maxY := math.Inf(1), math.Inf(-1)
	for _, b := range volumes {
		for _, x := range []float64{b.x0, b.x1} {
			for _, y := range []float64{b.y0, b.y1} {
				for _, z := range []float64{b.z0, b.z1} {
					p := proj(x, y, z)
					if p.x < minX {
						minX = p.x
					}
					if p.x > maxX {
						maxX = p.x
					}
					if p.y < minY {
						minY = p.y
					}
					if p.y > maxY {
						maxY = p.y
					}
				}
			}
		}
	}
	ox := 18.0 - (minX+maxX)*0.5
	oy := 18.0 - (minY+maxY)*0.5
	scale := float64(size) / 36.0
	pScaled := func(x, y, z float64) pt2D {
		p := proj(x, y, z)
		return pt2D{x: (p.x + ox) * scale, y: (p.y + oy) * scale}
	}

	// Build painter-ordered faces (top sunlit, left midtone, right deep shadow).
	// Subtle gap seams are naturally created by the 0.14 world-unit separation
	// between blocks plus a crisp 0.7px inner seam clearance along edges.
	var faces []face2D
	for i, b := range volumes {
		topAlpha, leftAlpha, rightAlpha := 0.96, 0.62, 0.34
		if i == 0 {
			topAlpha, leftAlpha, rightAlpha = 0.76, 0.50, 0.28
		} else if i == len(volumes)-1 {
			topAlpha, leftAlpha, rightAlpha = 1.0, 0.72, 0.42
		}
		top := []pt2D{
			pScaled(b.x0, b.y0, b.z1),
			pScaled(b.x1, b.y0, b.z1),
			pScaled(b.x1, b.y1, b.z1),
			pScaled(b.x0, b.y1, b.z1),
		}
		left := []pt2D{
			pScaled(b.x0, b.y1, b.z1),
			pScaled(b.x1, b.y1, b.z1),
			pScaled(b.x1, b.y1, b.z0),
			pScaled(b.x0, b.y1, b.z0),
		}
		right := []pt2D{
			pScaled(b.x1, b.y0, b.z1),
			pScaled(b.x1, b.y1, b.z1),
			pScaled(b.x1, b.y1, b.z0),
			pScaled(b.x1, b.y0, b.z0),
		}
		faces = append(faces,
			face2D{pts: shrinkPoly(top, 0.08*scale), alpha: topAlpha},
			face2D{pts: shrinkPoly(left, 0.08*scale), alpha: leftAlpha},
			face2D{pts: shrinkPoly(right, 0.08*scale), alpha: rightAlpha},
		)
	}

	img := image.NewNRGBA(image.Rect(0, 0, size, size))
	const samples = 4
	const invSamples = 1.0 / float64(samples)
	const invTotal = 1.0 / float64(samples*samples)

	for y := 0; y < size; y++ {
		for x := 0; x < size; x++ {
			var acc float64
			for sy := 0; sy < samples; sy++ {
				py := float64(y) + (float64(sy)+0.5)*invSamples
				for sx := 0; sx < samples; sx++ {
					px := float64(x) + (float64(sx)+0.5)*invSamples
					var cov float64
					// Back-to-front painter overwrite so foreground blocks occlude rear ones.
					for _, f := range faces {
						if pointInPoly(px, py, f.pts) {
							cov = f.alpha
						}
					}
					acc += cov
				}
			}
			a := uint8(math.Round(acc * invTotal * 255.0))
			if a > 0 {
				img.SetNRGBA(x, y, color.NRGBA{R: 0, G: 0, B: 0, A: a})
			}
		}
	}

	var buf bytes.Buffer
	_ = png.Encode(&buf, img)
	return buf.Bytes()
}

func shrinkPoly(pts []pt2D, amount float64) []pt2D {
	if len(pts) == 0 || amount <= 0 {
		return pts
	}
	var cx, cy float64
	for _, p := range pts {
		cx += p.x
		cy += p.y
	}
	cx /= float64(len(pts))
	cy /= float64(len(pts))
	out := make([]pt2D, len(pts))
	for i, p := range pts {
		dx, dy := p.x-cx, p.y-cy
		d := math.Hypot(dx, dy)
		if d <= amount {
			out[i] = pt2D{x: cx, y: cy}
		} else {
			ratio := (d - amount) / d
			out[i] = pt2D{x: cx + dx*ratio, y: cy + dy*ratio}
		}
	}
	return out
}

func pointInPoly(px, py float64, pts []pt2D) bool {
	inside := false
	j := len(pts) - 1
	for i := 0; i < len(pts); i++ {
		xi, yi := pts[i].x, pts[i].y
		xj, yj := pts[j].x, pts[j].y
		if ((yi > py) != (yj > py)) && (px < (xj-xi)*(py-yi)/(yj-yi+1e-12)+xi) {
			inside = !inside
		}
		j = i
	}
	return inside
}
