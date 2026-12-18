package photoset

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"strings"
)

// Photo is the metadata that decides whether a file belongs to the flight.
type Photo struct {
	Name          string // slash-separated path relative to the folder
	Width, Height int
	HasEXIF       bool
	Make, Model   string
	FocalLength   float64 // millimetres
	GPS           bool    // EXIF carries a usable latitude and longitude
	Lat, Lon      float64 // signed degrees, set when GPS is true
	DroneXMP      bool    // DJI drone-dji XMP namespace, also written to Jinggou video frames
	Err           string  // why the file could not be read as a JPEG photo
}

var errNotJPEG = errors.New("不是有效的 JPEG 文件")

// Inspect reads the JPEG header of path without decoding the image.
func Inspect(path string) Photo {
	var p Photo
	f, err := os.Open(path)
	if err != nil {
		p.Err = "无法打开文件"
		return p
	}
	defer f.Close()
	if err := readJPEG(bufio.NewReaderSize(f, 64<<10), &p); err != nil {
		p.Err = err.Error()
	}
	return p
}

func readJPEG(r *bufio.Reader, p *Photo) error {
	var soi [2]byte
	if _, err := io.ReadFull(r, soi[:]); err != nil || soi != [2]byte{0xff, 0xd8} {
		return errNotJPEG
	}
	for {
		c, err := r.ReadByte()
		if err != nil {
			break
		}
		if c != 0xff {
			continue
		}
		m, err := r.ReadByte()
		for err == nil && m == 0xff {
			m, err = r.ReadByte()
		}
		if err != nil {
			break
		}
		switch {
		case m == 0xd8 || m == 0x01 || (m >= 0xd0 && m <= 0xd7):
			continue
		case m == 0xd9 || m == 0xda:
			return frameError(p)
		}
		var size [2]byte
		if _, err := io.ReadFull(r, size[:]); err != nil {
			break
		}
		n := int(binary.BigEndian.Uint16(size[:])) - 2
		if n < 0 {
			break
		}
		if m >= 0xc0 && m <= 0xcf && m != 0xc4 && m != 0xc8 && m != 0xcc {
			var sof [5]byte
			if n < len(sof) {
				break
			}
			if _, err := io.ReadFull(r, sof[:]); err != nil {
				break
			}
			p.Height, p.Width = int(binary.BigEndian.Uint16(sof[1:3])), int(binary.BigEndian.Uint16(sof[3:5]))
			return frameError(p)
		}
		if m != 0xe1 {
			if _, err := r.Discard(n); err != nil {
				break
			}
			continue
		}
		seg := make([]byte, n)
		if _, err := io.ReadFull(r, seg); err != nil {
			break
		}
		if exif, ok := bytes.CutPrefix(seg, []byte("Exif\x00\x00")); ok && !p.HasEXIF {
			p.HasEXIF = true
			readTIFF(exif, p)
		} else if bytes.HasPrefix(seg, []byte("http://ns.adobe.com/xap/1.0/")) && bytes.Contains(seg, []byte("drone-dji")) {
			p.DroneXMP = true
		}
	}
	return frameError(p)
}

func frameError(p *Photo) error {
	if p.Width <= 0 || p.Height <= 0 {
		return errors.New("缺少图像尺寸，文件可能已损坏")
	}
	return nil
}

// readTIFF reads the camera, focal length and GPS position from an EXIF TIFF block.
func readTIFF(d []byte, p *Photo) {
	if len(d) < 8 {
		return
	}
	var order binary.ByteOrder
	switch string(d[:2]) {
	case "II":
		order = binary.LittleEndian
	case "MM":
		order = binary.BigEndian
	default:
		return
	}
	root := readIFD(d, order, order.Uint32(d[4:8]))
	p.Make, p.Model = root.text(271), root.text(272)
	if exif, ok := root.offset(34665); ok {
		if f := readIFD(d, order, exif).rationals(37386); len(f) == 1 {
			p.FocalLength = f[0]
		}
	}
	if gps, ok := root.offset(34853); ok {
		g := readIFD(d, order, gps)
		lat, latOK := coordinate(g.rationals(2), 90)
		lon, lonOK := coordinate(g.rationals(4), 180)
		if p.GPS = latOK && lonOK; p.GPS {
			p.Lat, p.Lon = lat, lon
			if strings.EqualFold(g.text(1), "S") {
				p.Lat = -lat
			}
			if strings.EqualFold(g.text(3), "W") {
				p.Lon = -lon
			}
		}
	}
}

// coordinate converts a degrees/minutes/seconds triple; ok is false when it is out of range or
// the 0,0 placeholder.
func coordinate(v []float64, limit float64) (deg float64, ok bool) {
	if len(v) != 3 {
		return 0, false
	}
	deg = v[0] + v[1]/60 + v[2]/3600
	return deg, !math.IsNaN(deg) && deg > 0 && deg <= limit
}

type ifdEntry struct {
	kind  uint16
	count uint32
	value []byte
}

type ifd struct {
	order   binary.ByteOrder
	entries map[uint16]ifdEntry
}

var typeSizes = map[uint16]uint32{1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 13: 4}

func readIFD(d []byte, order binary.ByteOrder, at uint32) ifd {
	t := ifd{order: order, entries: map[uint16]ifdEntry{}}
	if at < 8 || uint64(at)+2 > uint64(len(d)) {
		return t
	}
	n := int(order.Uint16(d[at:]))
	for i := range min(n, 512) {
		e := uint64(at) + 2 + uint64(i)*12
		if e+12 > uint64(len(d)) {
			break
		}
		entry := d[e : e+12]
		kind, count := order.Uint16(entry[2:]), order.Uint32(entry[4:])
		size, ok := typeSizes[kind]
		if !ok || uint64(size)*uint64(count) > uint64(len(d)) {
			continue
		}
		total := size * count
		value := entry[8 : 8+min(total, 4)]
		if total > 4 {
			off := uint64(order.Uint32(entry[8:]))
			if off+uint64(total) > uint64(len(d)) {
				continue
			}
			value = d[off : off+uint64(total)]
		}
		t.entries[order.Uint16(entry)] = ifdEntry{kind, count, value}
	}
	return t
}

func (t ifd) text(tag uint16) string {
	e, ok := t.entries[tag]
	if !ok || e.kind != 2 {
		return ""
	}
	s, _, _ := bytes.Cut(e.value, []byte{0})
	return strings.TrimSpace(strings.ToValidUTF8(string(s), ""))
}

func (t ifd) offset(tag uint16) (uint32, bool) {
	e, ok := t.entries[tag]
	if !ok || e.count != 1 || (e.kind != 4 && e.kind != 13) || len(e.value) < 4 {
		return 0, false
	}
	return t.order.Uint32(e.value), true
}

func (t ifd) rationals(tag uint16) []float64 {
	e, ok := t.entries[tag]
	if !ok || e.kind != 5 {
		return nil
	}
	out := make([]float64, 0, e.count)
	for i := uint32(0); i < e.count; i++ {
		num, den := t.order.Uint32(e.value[8*i:]), t.order.Uint32(e.value[8*i+4:])
		if den == 0 {
			return nil
		}
		out = append(out, float64(num)/float64(den))
	}
	return out
}
