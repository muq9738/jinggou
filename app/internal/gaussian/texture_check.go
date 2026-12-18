package gaussian

import (
	"bytes"
	"compress/zlib"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

// Texture atlases are validated before export. A single damaged byte in a PNG
// IDAT stream only surfaces later inside osgb-tiles as libpng's
// "IDAT: incorrect data check" and fails the whole job after the expensive
// dense, mesh and texture stages, so catch it right after texturing instead.

type textureFault struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
	Reason string `json:"reason"`
}

func (f textureFault) String() string { return f.Name + "（" + f.Reason + "）" }

func describeTextureFaults(faults []textureFault) string {
	parts := make([]string, len(faults))
	for i, f := range faults {
		parts[i] = f.String()
	}
	return strings.Join(parts, "；")
}

// checkTextureAtlases fully validates every PNG and JPEG directly inside dir.
// PNG checks cover chunk CRC32, the zlib Adler-32 trailer and the inflated
// scanline size, which is exactly what libpng verifies when osgb-tiles reads
// the atlas. Files are checked concurrently; each worker holds one file.
func checkTextureAtlases(dir string, workers int) ([]textureFault, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, e := range entries {
		switch strings.ToLower(filepath.Ext(e.Name())) {
		case ".png", ".jpg", ".jpeg":
			if e.Type().IsRegular() {
				names = append(names, e.Name())
			}
		}
	}
	// Bound memory: an atlas is up to ~50 MB, so never hold more than four.
	workers = max(1, min(workers, 4, len(names)))
	var (
		mu     sync.Mutex
		faults []textureFault
		wg     sync.WaitGroup
		next   = make(chan string)
	)
	for range workers {
		wg.Go(func() {
			for name := range next {
				if fault, bad := checkTextureFile(filepath.Join(dir, name)); bad {
					mu.Lock()
					faults = append(faults, fault)
					mu.Unlock()
				}
			}
		})
	}
	for _, name := range names {
		next <- name
	}
	close(next)
	wg.Wait()
	slices.SortFunc(faults, func(a, b textureFault) int { return strings.Compare(a.Name, b.Name) })
	return faults, nil
}

func checkTextureFile(path string) (textureFault, bool) {
	fault := textureFault{Name: filepath.Base(path)}
	data, err := os.ReadFile(path)
	if err != nil {
		fault.Reason = err.Error()
		return fault, true
	}
	if strings.EqualFold(filepath.Ext(path), ".png") {
		err = checkPNG(data)
	} else {
		err = checkJPEG(data)
	}
	if err == nil {
		return fault, false
	}
	sum := sha256.Sum256(data)
	fault.Size = int64(len(data))
	fault.SHA256 = hex.EncodeToString(sum[:])
	fault.Reason = err.Error()
	return fault, true
}

var pngSignature = []byte("\x89PNG\r\n\x1a\n")

func checkPNG(data []byte) error {
	if !bytes.HasPrefix(data, pngSignature) {
		return errors.New("缺少 PNG 文件头")
	}
	data = data[len(pngSignature):]
	var (
		idat               []io.Reader
		width, height      uint64
		depth, color, lace byte
		header, end        bool
	)
	for len(data) > 0 && !end {
		if len(data) < 12 {
			return errors.New("PNG 数据块被截断")
		}
		n := uint64(binary.BigEndian.Uint32(data))
		if n > uint64(len(data)-12) {
			return errors.New("PNG 数据块被截断")
		}
		kind, body := string(data[4:8]), data[8:8+n]
		if crc32.ChecksumIEEE(data[4:8+n]) != binary.BigEndian.Uint32(data[8+n:]) {
			return fmt.Errorf("%s 数据块 CRC 校验失败", kind)
		}
		switch kind {
		case "IHDR":
			if n != 13 || header {
				return errors.New("IHDR 无效")
			}
			header = true
			width, height = uint64(binary.BigEndian.Uint32(body)), uint64(binary.BigEndian.Uint32(body[4:]))
			depth, color, lace = body[8], body[9], body[12]
		case "IDAT":
			idat = append(idat, bytes.NewReader(body))
		case "IEND":
			end = true
		}
		data = data[12+n:]
	}
	if !header || len(idat) == 0 || !end {
		return errors.New("PNG 缺少 IHDR/IDAT/IEND")
	}
	zr, err := zlib.NewReader(io.MultiReader(idat...))
	if err != nil {
		return fmt.Errorf("IDAT 压缩流无效: %w", err)
	}
	got, err := io.Copy(io.Discard, zr)
	if err != nil {
		// zlib.ErrChecksum is libpng's "IDAT: incorrect data check".
		return fmt.Errorf("IDAT 解压失败: %w", err)
	}
	channels := map[byte]uint64{0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
	if lace == 0 && channels > 0 {
		if want := height * (1 + (width*channels*uint64(depth)+7)/8); uint64(got) != want {
			return fmt.Errorf("IDAT 像素数据长度 %d，应为 %d", got, want)
		}
	}
	return nil
}

func checkJPEG(data []byte) error {
	if len(data) < 4 || data[0] != 0xFF || data[1] != 0xD8 {
		return errors.New("缺少 JPEG 文件头")
	}
	if !bytes.Contains(data[max(2, len(data)-4096):], []byte{0xFF, 0xD9}) {
		return errors.New("JPEG 缺少结束标记")
	}
	return nil
}

const keptTextureDiagnostics = 5

// preserveTextureFaults copies the damaged atlases next to the job output
// before the temporary workspace is removed, so a failure leaves evidence for
// byte-level comparison. Only the newest few diagnostics are kept.
func preserveTextureFaults(work, dir string, faults []textureFault) (string, error) {
	root := filepath.Join(filepath.Dir(work), ".mesh-diagnostics")
	if err := os.MkdirAll(root, 0o755); err != nil {
		return "", err
	}
	dest, err := os.MkdirTemp(root, time.Now().Format("20060102-150405.000")+"-")
	if err != nil {
		return "", err
	}
	for _, f := range faults {
		if err := copyFile(filepath.Join(dir, f.Name), filepath.Join(dest, f.Name), 0o644); err != nil && !errors.Is(err, os.ErrNotExist) {
			return dest, err
		}
	}
	data, err := json.MarshalIndent(map[string]any{"workspace": filepath.Base(work), "directory": dir, "faults": faults}, "", "  ")
	if err != nil {
		return dest, err
	}
	if err := os.WriteFile(filepath.Join(dest, "texture-faults.json"), data, 0o644); err != nil {
		return dest, err
	}
	if entries, err := os.ReadDir(root); err == nil && len(entries) > keptTextureDiagnostics {
		// Names start with a timestamp, so lexical order is chronological.
		for _, e := range entries[:len(entries)-keptTextureDiagnostics] {
			_ = os.RemoveAll(filepath.Join(root, e.Name()))
		}
	}
	return dest, nil
}
