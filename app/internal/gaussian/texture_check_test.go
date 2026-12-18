package gaussian

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func testAtlasPNG(t *testing.T) []byte {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, 97, 61))
	for i := range img.Pix {
		img.Pix[i] = byte(i*31 + i/7)
	}
	img.Set(3, 4, color.NRGBA{1, 2, 3, 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// mutateIDAT edits the first IDAT payload and re-signs the chunk CRC, so only
// zlib-level checks can notice, like the libpng "incorrect data check" failure.
func mutateIDAT(t *testing.T, data []byte, edit func([]byte)) []byte {
	t.Helper()
	out := bytes.Clone(data)
	for off := 8; off+12 <= len(out); {
		n := int(binary.BigEndian.Uint32(out[off:]))
		if string(out[off+4:off+8]) == "IDAT" {
			edit(out[off+8 : off+8+n])
			binary.BigEndian.PutUint32(out[off+8+n:], crc32.ChecksumIEEE(out[off+4:off+8+n]))
			return out
		}
		off += 12 + n
	}
	t.Fatal("no IDAT")
	return nil
}

func TestCheckPNG(t *testing.T) {
	good := testAtlasPNG(t)
	iend := good[len(good)-12:]
	cases := map[string]struct {
		data []byte
		want string
	}{
		"valid":       {good, ""},
		"double IEND": {append(bytes.Clone(good), iend...), ""},
		"adler32":     {mutateIDAT(t, good, func(b []byte) { b[len(b)-1] ^= 0x40 }), "IDAT 解压失败"},
		"payload":     {mutateIDAT(t, good, func(b []byte) { b[len(b)/2] ^= 0xFF }), "IDAT"},
		"crc": {func() []byte {
			b := bytes.Clone(good)
			b[40] ^= 1
			return b
		}(), "CRC"},
		"truncated": {good[:len(good)/2], "截断"},
		"signature": {good[1:], "文件头"},
	}
	for name, c := range cases {
		err := checkPNG(c.data)
		if c.want == "" && err != nil || c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s: err = %v, want %q", name, err, c.want)
		}
	}
	if err := checkJPEG([]byte{0xFF, 0xD8, 0xFF, 0xE0, 0, 0, 0xFF, 0xD9}); err != nil {
		t.Fatal(err)
	}
	if err := checkJPEG([]byte{0xFF, 0xD8, 0xFF, 0xE0, 0, 0}); err == nil {
		t.Fatal("expected missing EOI")
	}
}

func TestCheckAndPreserveTextureAtlases(t *testing.T) {
	parent := t.TempDir()
	work := filepath.Join(parent, ".gaussian-1")
	dir := filepath.Join(work, "mvs", "textured")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	good := testAtlasPNG(t)
	bad := mutateIDAT(t, good, func(b []byte) { b[len(b)-2] ^= 1 })
	files := map[string][]byte{
		"model_material0000_map_Kd.png": good,
		"model_material0001_map_Kd.png": bad,
		"model_material0002_map_Kd.png": good,
		"model.mtl":                     []byte("garbage is ignored"),
	}
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	faults, err := checkTextureAtlases(dir, 8)
	if err != nil || len(faults) != 1 || faults[0].Name != "model_material0001_map_Kd.png" || faults[0].SHA256 == "" {
		t.Fatalf("faults = %+v, err = %v", faults, err)
	}
	for i := range keptTextureDiagnostics + 2 {
		dest, err := preserveTextureFaults(work, dir, faults)
		if err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			if got, _ := os.ReadFile(filepath.Join(dest, faults[0].Name)); !bytes.Equal(got, bad) {
				t.Fatal("damaged atlas not preserved byte for byte")
			}
			if _, err := os.Stat(filepath.Join(dest, "texture-faults.json")); err != nil {
				t.Fatal(err)
			}
		}
	}
	entries, _ := os.ReadDir(filepath.Join(parent, ".mesh-diagnostics"))
	if len(entries) != keptTextureDiagnostics {
		t.Fatalf("kept %d diagnostics, want %d", len(entries), keptTextureDiagnostics)
	}
}

func TestMeshBuildTextureRetries(t *testing.T) {
	parent := t.TempDir()
	work := filepath.Join(parent, ".gaussian-1")
	dir := filepath.Join(work, "mvs", "textured")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	good := testAtlasPNG(t)
	bad := mutateIDAT(t, good, func(b []byte) { b[len(b)-2] ^= 1 })
	atlas := filepath.Join(dir, "model_material0000_map_Kd.png")
	obj := filepath.Join(dir, "model.obj")
	runs := 0
	tx := meshTexturing{name: "texrecon", dir: dir, obj: obj, run: func() error {
		runs++
		data := good
		if runs == 1 {
			data = bad
		}
		if err := os.WriteFile(obj, nil, 0o644); err != nil {
			return err
		}
		return os.WriteFile(atlas, data, 0o644)
	}}
	b := &meshBuild{ctx: t.Context(), workers: 2, timings: map[string]float64{}, sink: &recordingSink{}}
	if err := b.texture(tx, work); err != nil || runs != 2 {
		t.Fatalf("texture: err = %v, runs = %d", err, runs)
	}

	// An export read failure on intact atlases retries the export only.
	exports := 0
	report, err := b.export(tx, work, func() (map[string]any, error) {
		exports++
		if exports == 1 {
			return nil, errors.New("转换失败: exit status 1 无法读取贴图文件: x.png")
		}
		return map[string]any{"ok": true}, nil
	})
	if err != nil || exports != 2 || runs != 2 || report["ok"] != true {
		t.Fatalf("export: err = %v, exports = %d, runs = %d", err, exports, runs)
	}

	// Persistently damaged atlases fail after one rerun.
	runs = 0
	tx.run = func() error {
		runs++
		return os.WriteFile(atlas, bad, 0o644)
	}
	if err := b.texture(tx, work); err == nil || runs != 2 || !strings.Contains(err.Error(), "连续两次") {
		t.Fatalf("texture: err = %v, runs = %d", err, runs)
	}
}
