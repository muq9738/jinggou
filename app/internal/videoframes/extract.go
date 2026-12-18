package videoframes

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"image/jpeg"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"

	"github.com/muq9738/jinggou/app/internal/process"
)

var showFrame = regexp.MustCompile(`\bn:\s*(\d+)\s+pts:\s*[-\d]+\s+pts_time:([^\s]+).*?\bs:(\d+)x(\d+)`)

func codecThreads() string {
	n := runtime.NumCPU() / 2
	if n < 1 {
		n = 1
	}
	if n > 4 {
		n = 4
	}
	return strconv.Itoa(n)
}

func inputArgs(path string) []string {
	return []string{"-hide_banner", "-nostdin", "-nostats", "-threads", codecThreads(), "-filter_threads", "2", "-protocol_whitelist", "file,pipe", "-f", "mov", "-i", path, "-map", "0:V:0"}
}
func ValidInput(path string) bool {
	if !filepath.IsAbs(path) || !strings.EqualFold(filepath.Ext(path), ".mp4") {
		return false
	}
	s, e := os.Stat(path)
	return e == nil && s.Mode().IsRegular()
}

type FramePreview struct {
	JPEG          []byte
	Width, Height int
}

func Preview(ctx context.Context, ff, path string) (FramePreview, error) {
	args := append(inputArgs(path), "-frames:v", "1", "-vf", "showinfo=checksum=0,scale=w='min(960,iw)':h=-2", "-c:v", "mjpeg", "-threads", "1", "-q:v", "3", "-f", "image2pipe", "pipe:1")
	cmd := process.CommandContext(ctx, ff, args...)
	var log bytes.Buffer
	cmd.Stderr = &log
	b, err := cmd.Output()
	if err != nil || len(b) == 0 {
		return FramePreview{}, fmt.Errorf("无法解码所选 MP4 的首帧")
	}
	frame := showFrame.FindStringSubmatch(log.String())
	if frame == nil {
		return FramePreview{}, fmt.Errorf("无法读取所选 MP4 的首帧尺寸")
	}
	width, _ := strconv.Atoi(frame[3])
	height, _ := strconv.Atoi(frame[4])
	return FramePreview{JPEG: b, Width: width, Height: height}, nil
}

type Progress struct {
	Phase   string  `json:"phase"`
	Seconds float64 `json:"seconds,omitempty"`
	Count   int     `json:"count,omitempty"`
	Total   int     `json:"total,omitempty"`
}
type Result struct {
	Fit4K           bool     `json:"fit4K,omitempty"`
	SuperResolution bool     `json:"superResolution,omitempty"`
	Fused           int      `json:"fused,omitempty"`
	Files           []string `json:"-"`
	Photos          string   `json:"photos"`
	Count           int      `json:"count"`
	Positioned      int      `json:"positioned"`
	Tracked         int      `json:"tracked"`
	Relative        int      `json:"relative"`
	Width           int      `json:"width"`
	Height          int      `json:"height"`
}
type frameInfo struct {
	index, w, h int
	ms          int64
}

func scan(ctx context.Context, ff, path string, state *selectionCheckpoint, control Control, progress func(Progress)) error {
	s := &state.Selector
	first := state.NextFrame
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	filter := "format=gray,showinfo=checksum=0"
	if first > 0 {
		filter = fmt.Sprintf("trim=start_frame=%d,%s", first, filter)
	}
	args := append(inputArgs(path), "-vf", filter, "-fps_mode", "passthrough", "-threads", "1", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1")
	cmd := process.CommandContext(ctx, ff, args...)
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	log, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	if err = cmd.Start(); err != nil {
		return err
	}
	frames := make(chan frameInfo, 8)
	go func() {
		defer close(frames)
		lines := bufio.NewScanner(log)
		for lines.Scan() {
			m := showFrame.FindStringSubmatch(lines.Text())
			if m == nil {
				continue
			}
			i, _ := strconv.Atoi(m[1])
			t, _ := strconv.ParseFloat(m[2], 64)
			w, _ := strconv.Atoi(m[3])
			h, _ := strconv.Atoi(m[4])
			select {
			case frames <- frameInfo{i, w, h, int64(math.Round(t * 1000))}:
			case <-ctx.Done():
				return
			}
		}
	}()
	var pixels []byte
	var readErr error
	for f := range frames {
		if f.w <= 0 || f.h <= 0 || int64(f.w)*int64(f.h) > 100_000_000 {
			readErr = fmt.Errorf("无效的帧尺寸")
			break
		}
		if len(pixels) != f.w*f.h {
			pixels = make([]byte, f.w*f.h)
		}
		if _, readErr = io.ReadFull(out, pixels); readErr != nil {
			break
		}
		s.add(pixels, f.w, f.h, candidate{Index: first + f.index, MS: f.ms})
		state.NextFrame = first + f.index + 1
		state.Width, state.Height = f.w, f.h
		if f.index%10 == 0 {
			progress(Progress{Phase: "select", Seconds: float64(f.ms) / 1000, Count: len(s.Selected)})
			if readErr = control.pause(state); readErr != nil {
				break
			}
		}
	}
	if readErr != nil {
		cancel()
	}
	err = cmd.Wait()
	if readErr != nil {
		return readErr
	}
	if err != nil {
		return fmt.Errorf("视频解码失败：%w", err)
	}
	s.flush()
	s.Tail = nil
	if len(s.Selected) == 0 {
		return fmt.Errorf("未读到可建模的视频帧")
	}
	return nil
}

// Use a balanced expression so long videos stay within libavfilter's nesting
// limit. A filter script also avoids the Windows command-line length limit.
func indices(frames []candidate) string {
	if len(frames) == 1 {
		return fmt.Sprintf("eq(n,%d)", frames[0].Index)
	}
	m := len(frames) / 2
	return fmt.Sprintf("if(lt(n,%d),%s,%s)", frames[m].Index, indices(frames[:m]), indices(frames[m:]))
}
func exportOriginal(ctx context.Context, ff, path, dir string, selected []candidate) error {
	script := filepath.Join(dir, "selection.txt")
	// Convert broadcast TV-range BT.709 video explicitly to full-range BT.601
	// so standard JPEG decoders (including DJI Terra) match the true colors and tone.
	chain := "select='" + indices(selected) + "',scale=out_range=full:out_color_matrix=bt601,format=yuvj420p"
	if err := os.WriteFile(script, []byte(chain), 0600); err != nil {
		return err
	}
	args := append(inputArgs(path), "-v", "error", "-/filter:v", script, "-fps_mode", "passthrough", "-threads", codecThreads(), "-qmin", "1", "-q:v", "1", "-huffman", "default", "-f", "image2", "-start_number", "0", "%08d.jpg")
	cmd := process.CommandContext(ctx, ff, args...)
	cmd.Dir = dir
	if data, e := cmd.CombinedOutput(); e != nil {
		return fmt.Errorf("JPEG 导出失败：%w %s", e, strings.TrimSpace(string(data)))
	}
	return os.Remove(script)
}

type Options struct {
	Region          *Region
	SuperResolution bool
	Fit4K           bool
}

func Extract(ctx context.Context, ff, path, parent string, roi *Region, progress func(Progress)) (Result, error) {
	return ExtractControlled(ctx, ff, path, parent, Options{Region: roi}, Control{}, progress)
}

func hasMetricPosition(cues []position) bool {
	for _, cue := range cues {
		if cue.absoluteAltitude != nil || cue.relativeAltitude != nil {
			return true
		}
	}
	return false
}

func ExtractControlled(ctx context.Context, ff, path, parent string, options Options, control Control, progress func(Progress)) (result Result, err error) {
	roi := options.Region
	if !ValidInput(path) {
		return result, fmt.Errorf("请选择本机 MP4 文件")
	}
	if roi != nil && !roi.Valid() {
		return result, fmt.Errorf("目标框超出首帧范围或过小")
	}
	if !filepath.IsAbs(parent) {
		return result, fmt.Errorf("请选择照片保存目录")
	}
	if err = os.MkdirAll(parent, 0755); err != nil {
		return
	}
	dir, err := os.MkdirTemp(parent, ".frames-")
	if err != nil {
		return result, err
	}
	defer os.RemoveAll(dir)
	if progress == nil {
		progress = func(Progress) {}
	}
	state, err := control.load(path)
	if err != nil {
		return result, err
	}
	s := &state.Selector
	if !control.Resume && roi != nil {
		s.Region = *roi
		s.Tracking = true
	}
	if !state.ScanComplete {
		if err = scan(ctx, ff, path, &state, control, progress); err != nil {
			return
		}
		state.ScanComplete = true
	}
	if err = control.pause(&state); err != nil {
		return
	}
	if len(s.Selected) < 2 {
		return result, fmt.Errorf("只有一个有效视角，无法用于多视角建模")
	}
	meta := videoMeta{
		model:     cameraModel(path),
		createdAt: videoCreationTime(path),
	}
	cues := subtitles(ctx, ff, path)
	if !hasMetricPosition(cues) {
		dataCues, dataModel, dataProduct := dataTrackPositions(ctx, ff, path)
		if len(dataCues) > 0 {
			cues = dataCues
			if meta.model == "" {
				meta.model = dataModel
			}
			if meta.productName == "" {
				meta.productName = dataProduct
			}
		}
	}
	framePositions := make([]*position, len(s.Selected))
	positioned, ci := 0, 0
	for i, f := range s.Selected {
		for ci < len(cues) && cues[ci].end <= f.MS {
			ci++
		}
		if ci < len(cues) && cues[ci].start <= f.MS && (cues[ci].absoluteAltitude != nil || cues[ci].relativeAltitude != nil) {
			framePositions[i] = &cues[ci]
			positioned++
		}
	}
	if positioned == 0 {
		return result, fmt.Errorf("选中帧没有可读取的逐时经纬度和高度，无法保证米制尺度；请使用包含 DJI 字幕或 djmd 飞行记录的原始视频")
	}
	var targetW, targetH int
	upscale := options.SuperResolution
	if options.Fit4K {
		targetW, targetH = fit4KSize(state.Width, state.Height)
		upscale = targetW > state.Width || targetH > state.Height
		result.Fit4K = true
	}
	if upscale {
		progress(Progress{Phase: "super-resolution", Total: len(s.Selected)})
		result.Fused, err = exportSuperResolved(ctx, ff, path, dir, &state, control, progress, targetW, targetH)
		result.SuperResolution = true
	} else {
		progress(Progress{Phase: "export", Total: len(s.Selected)})
		err = exportOriginal(ctx, ff, path, dir, s.Selected)
	}
	if err != nil {
		return result, err
	}
	stem := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	if options.Fit4K && upscale {
		stem += "_4k"
	} else if upscale {
		stem += "_sr2x"
	}
	names := make([]string, 0, len(s.Selected))
	for i, f := range s.Selected {
		if err = ctx.Err(); err != nil {
			return
		}
		original := filepath.Join(dir, fmt.Sprintf("%08d.jpg", i))
		data, e := os.ReadFile(original)
		if e != nil {
			return result, e
		}
		config, e := jpeg.DecodeConfig(bytes.NewReader(data))
		if e != nil {
			return result, e
		}
		result.Width, result.Height = config.Width, config.Height
		pos := framePositions[i]
		if pos != nil {
			result.Positioned++
			if pos.absoluteAltitude == nil {
				result.Relative++
			}
		}
		segments := frameMetadata(meta, pos, config.Width, config.Height, f.MS)
		filename := fmt.Sprintf("%s_frame_%09d.jpg", stem, f.MS)
		names = append(names, filename)
		name := filepath.Join(dir, filename)
		dest, e := os.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
		if e != nil {
			return result, e
		}
		_, e = io.Copy(dest, io.MultiReader(bytes.NewReader(data[:2]), bytes.NewReader(segments), bytes.NewReader(data[2:])))
		closeErr := dest.Close()
		if e != nil {
			return result, e
		}
		if closeErr != nil {
			return result, closeErr
		}
		if err = os.Remove(original); err != nil {
			return
		}
		if f.Tracked {
			result.Tracked++
		}
		result.Count++
		if i%10 == 0 {
			progress(Progress{Phase: "export", Count: i + 1, Total: len(s.Selected)})
			if err = control.pause(&state); err != nil {
				return
			}
		}
	}
	if err = ctx.Err(); err != nil {
		return
	}
	if result.Files, err = publishFrames(ctx, dir, parent, names); err != nil {
		return
	}
	result.Photos = parent
	return
}
