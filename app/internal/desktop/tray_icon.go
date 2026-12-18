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

// trayIconPNG 生成 32×32（16pt @2x Retina）单色透明模板图标，
// 与侧边栏「景构」等轴立方体标志保持一致。
// 配合 TrayOptions.IconIsTemplate=true：macOS 自动适配深浅菜单栏，Windows 自动适配深浅任务栏。
func trayIconPNG() []byte {
	trayIconOnce.Do(func() {
		trayIconData = renderTrayIconPNG(32)
	})
	return trayIconData
}

type seg2D struct {
	x1, y1, x2, y2 float64
	width          float64
	alpha          float64
}

func renderTrayIconPNG(size int) []byte {
	// 坐标定义在 36×36 画布上（与 web/index.html 的 brand-mark 一致），等比缩放到 size×size。
	scale := float64(size) / 36.0
	const (
		cx, cy = 18.0, 18.0
	)
	// 等轴六边形外轮廓 + 内部 Y 轴三条棱线
	segments := []seg2D{
		// 外六边形（顶 -> 右上 -> 右下 -> 底 -> 左下 -> 左上 -> 顶）
		{18, 4.5, 30.5, 11.7, 2.7, 1.0},
		{30.5, 11.7, 30.5, 24.3, 2.7, 1.0},
		{30.5, 24.3, 18, 31.5, 2.7, 1.0},
		{18, 31.5, 5.5, 24.3, 2.7, 1.0},
		{5.5, 24.3, 5.5, 11.7, 2.7, 1.0},
		{5.5, 11.7, 18, 4.5, 2.7, 1.0},
		// 中心 Y 棱线
		{5.5, 11.7, cx, 18.8, 2.4, 1.0},
		{30.5, 11.7, cx, 18.8, 2.4, 1.0},
		{cx, 18.8, cx, 31.5, 2.4, 1.0},
		// 内部层次折线（景构立体分层特征）
		{11.8, 8.2, 24.2, 15.3, 1.9, 0.72},
		{24.2, 15.3, 24.2, 21.8, 1.9, 0.72},
	}
	for i := range segments {
		segments[i].x1 *= scale
		segments[i].y1 *= scale
		segments[i].x2 *= scale
		segments[i].y2 *= scale
		segments[i].width *= scale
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
					for _, s := range segments {
						d := distPointToSegment(px, py, s.x1, s.y1, s.x2, s.y2)
						if d <= s.width*0.5 {
							if s.alpha > cov {
								cov = s.alpha
							}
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

func distPointToSegment(px, py, x1, y1, x2, y2 float64) float64 {
	dx, dy := x2-x1, y2-y1
	lenSq := dx*dx + dy*dy
	if lenSq == 0 {
		return math.Hypot(px-x1, py-y1)
	}
	t := ((px-x1)*dx + (py-y1)*dy) / lenSq
	if t < 0 {
		t = 0
	} else if t > 1 {
		t = 1
	}
	return math.Hypot(px-(x1+t*dx), py-(y1+t*dy))
}
