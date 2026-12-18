package gaussian

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/photoset/photofixture"
)

type logSink struct{ logs []string }

func (*logSink) Progress(jobs.Progress) {}
func (s *logSink) Log(_, text string)   { s.logs = append(s.logs, text) }
func (s *logSink) last() string         { return s.logs[len(s.logs)-1] }
func (s *logSink) has(prefix string) bool {
	return len(s.logs) > 0 && strings.HasPrefix(s.last(), prefix)
}

func TestFlightPhotos(t *testing.T) {
	flight := func(extra map[string]photofixture.Shot) string {
		dir := t.TempDir()
		files := map[string]photofixture.Shot{}
		for i := range 5 {
			files[fmt.Sprintf("DJI_%04d.JPG", i)] = photofixture.Drone
		}
		for k, v := range extra {
			files[k] = v
		}
		photofixture.Write(t, dir, files)
		return dir
	}
	t.Run("a screenshot would remove GPS alignment", func(t *testing.T) {
		input, work, sink := flight(map[string]photofixture.Shot{"wechat.jpg": photofixture.Screenshot}), t.TempDir(), &logSink{}
		got, err := flightPhotos(input, work, sink)
		if err != nil || got != filepath.Join(work, "flight-photos") || !sink.has("选用 DJI FC7703 的 5 张照片，排除 1 张：1 张没有 EXIF") {
			t.Fatalf("%q %v %v", got, err, sink.logs)
		}
		if linked, _ := filepath.Glob(filepath.Join(got, "*")); len(linked) != 5 {
			t.Fatalf("linked %v", linked)
		}
	})
	t.Run("a clean flight is read in place", func(t *testing.T) {
		input, sink := flight(nil), &logSink{}
		if got, err := flightPhotos(input, t.TempDir(), sink); err != nil || got != input || len(sink.logs) != 0 {
			t.Fatalf("%q %v %v", got, err, sink.logs)
		}
	})
	t.Run("a phone capture is reconstructed as it is", func(t *testing.T) {
		input, sink := t.TempDir(), &logSink{}
		photofixture.Write(t, input, map[string]photofixture.Shot{"1.jpg": photofixture.Phone, "2.jpg": photofixture.Phone, "3.jpg": photofixture.Screenshot})
		if got, err := flightPhotos(input, t.TempDir(), sink); err != nil || got != input || !sink.has("照片中没有可用的带定位无人机航拍批次") {
			t.Fatalf("%q %v %v", got, err, sink.logs)
		}
	})
	t.Run("a video file", func(t *testing.T) {
		video := filepath.Join(t.TempDir(), "flight.mp4")
		if got, err := flightPhotos(video, t.TempDir(), &logSink{}); err != nil || got != video {
			t.Fatalf("%q %v", got, err)
		}
	})
}
