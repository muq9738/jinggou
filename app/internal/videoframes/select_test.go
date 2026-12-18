package videoframes

import (
	"image"
	"math/rand"
	"testing"
)

func TestSelectIntermediateMatchingBothViews(t *testing.T) {
	const w, h = 256, 144
	texture := make([]byte, (w+12)*h)
	rand.New(rand.NewSource(7)).Read(texture)
	view := func(offset int) *image.Gray {
		im := image.NewGray(image.Rect(0, 0, w, h))
		for y := range h {
			start := y*(w+12) + offset
			copy(im.Pix[y*w:(y+1)*w], texture[start:start+w])
		}
		return im
	}
	prev := candidate{Index: 1, MS: 100, View: view(0), Tracked: true}
	next := candidate{Index: 9, MS: 900, View: view(12), Tracked: true, Score: 8}
	bridge := candidate{Index: 5, MS: 500, View: view(6), Tracked: true, Score: 5}
	untracked := candidate{Index: 4, MS: 400, View: bridge.View, Score: 10}
	duplicate := candidate{Index: 6, MS: 600, View: prev.View, Tracked: true, Score: 7}
	s := selector{Selected: []candidate{prev}, Tail: []candidate{untracked, bridge}, Window: []candidate{duplicate, next}}
	s.flush()
	if len(s.Selected) != 3 || s.Selected[1].Index != bridge.Index || s.Selected[2].Index != next.Index {
		t.Fatalf("unexpected views after a fast pan: %+v", s.Selected)
	}
	if s.Selected[0].View != nil || s.Selected[1].View != nil || s.Selected[2].View == nil {
		t.Fatal("only the latest selected thumbnail is needed for the next overlap check")
	}
	next.View = image.NewGray(prev.View.Rect)
	s = selector{Selected: []candidate{prev}, Window: []candidate{bridge, next}}
	s.flush()
	if len(s.Selected) != 2 || s.Selected[1].Index != next.Index {
		t.Fatal("a frame from the preceding scene cannot bridge a cut")
	}
}

func TestDetailRejectsFlatNoiseAndPrefersSharpEdges(t *testing.T) {
	const w, h = 256, 144
	sharp := make([]byte, w*h)
	blurred := make([]byte, w*h)
	noisyFlat := make([]byte, w*h)
	rng := rand.New(rand.NewSource(42))
	for y := range h {
		for x := range w {
			// Crisp architectural checkerboard / window grid
			if (x/16+y/16)%2 == 0 {
				sharp[y*w+x] = 200
			} else {
				sharp[y*w+x] = 60
			}
			// Low-contrast noisy flat sky/wall (variance < 16)
			noisyFlat[y*w+x] = byte(128 + rng.Intn(7) - 3)
		}
	}
	// Horizontal 7-px motion blur of sharp
	for y := range h {
		for x := range w {
			sum := 0
			for dx := -3; dx <= 3; dx++ {
				sx := min(w-1, max(0, x+dx))
				sum += int(sharp[y*w+sx])
			}
			blurred[y*w+x] = byte(sum / 7)
		}
	}
	sSharp := detail(sharp, w, h, whole)
	sBlur := detail(blurred, w, h, whole)
	sNoise := detail(noisyFlat, w, h, whole)
	if sSharp <= sBlur*1.5 || sNoise != 0 {
		t.Fatalf("unexpected detail scores: sharp=%.2f blurred=%.2f noisyFlat=%.2f", sSharp, sBlur, sNoise)
	}
}
