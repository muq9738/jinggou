// Package photofixture writes header-only JPEG photos with chosen EXIF, GPS and XMP for tests.
package photofixture

import (
	"bytes"
	"encoding/binary"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Shot describes the header of a synthetic JPEG.
type Shot struct {
	W, H        int
	Make, Model string
	Focal       float64
	Lat, Lon    float64 // both zero leave the GPS IFD out
	XMP         bool    // DJI drone-dji XMP
	NoEXIF      bool
}

// Photos found in the folder of task 11803 and in other workstation uploads.
var (
	Drone         = Shot{W: 4000, H: 2250, Make: "DJI", Model: "FC7703", Focal: 4.49, Lat: 23.5, Lon: 116.3}
	Phone         = Shot{W: 4000, H: 3000, Make: "HONOR", Model: "MAG-AN00", Focal: 1.96, Lat: 23.5, Lon: 116.3}
	PhoneNoCamera = Shot{W: 3120, H: 4160, Lat: 23.5, Lon: 116.3}
	Screenshot    = Shot{W: 1080, H: 1920, NoEXIF: true}
	VideoFrame    = Shot{W: 3840, H: 2160, XMP: true, Lat: 30.1, Lon: 120.2}
)

var le = binary.LittleEndian

type entry struct {
	tag, kind uint16
	count     uint32
	data      []byte
}

func rational(v float64) []byte {
	b := make([]byte, 8)
	le.PutUint32(b, uint32(v*10000+0.5))
	le.PutUint32(b[4:], 10000)
	return b
}

func ascii(tag uint16, v string) entry {
	return entry{tag, 2, uint32(len(v) + 1), append([]byte(v), 0)}
}

// ifd encodes entries at offset base of the TIFF block, with values that do not fit after the table.
func ifd(base int, entries []entry) []byte {
	table := make([]byte, 2+12*len(entries)+4)
	le.PutUint16(table, uint16(len(entries)))
	var extra []byte
	for i, e := range entries {
		at := table[2+12*i:]
		le.PutUint16(at, e.tag)
		le.PutUint16(at[2:], e.kind)
		le.PutUint32(at[4:], e.count)
		if len(e.data) <= 4 {
			copy(at[8:12], e.data)
		} else {
			le.PutUint32(at[8:], uint32(base+len(table)+len(extra)))
			extra = append(extra, e.data...)
		}
	}
	return append(table, extra...)
}

// JPEG returns SOI, the EXIF and XMP APP1 segments, SOF0 and EOI.
func (s Shot) JPEG() []byte {
	var out bytes.Buffer
	out.Write([]byte{0xff, 0xd8})
	segment := func(marker byte, payload []byte) {
		out.Write([]byte{0xff, marker, byte((len(payload) + 2) >> 8), byte(len(payload) + 2)})
		out.Write(payload)
	}
	if !s.NoEXIF {
		positioned := s.Lat != 0 || s.Lon != 0
		var root []entry
		if s.Make != "" {
			root = append(root, ascii(271, s.Make))
		}
		if s.Model != "" {
			root = append(root, ascii(272, s.Model))
		}
		exifPtr := entry{34665, 4, 1, make([]byte, 4)}
		gpsPtr := entry{34853, 4, 1, make([]byte, 4)}
		root = append(root, exifPtr)
		if positioned {
			root = append(root, gpsPtr)
		}
		exifAt := 8 + len(ifd(8, root))
		var exifEntries []entry
		if s.Focal > 0 {
			exifEntries = append(exifEntries, entry{37386, 5, 1, rational(s.Focal)})
		}
		exif := ifd(exifAt, exifEntries)
		le.PutUint32(exifPtr.data, uint32(exifAt))
		var gps []byte
		if positioned {
			gpsAt := exifAt + len(exif)
			le.PutUint32(gpsPtr.data, uint32(gpsAt))
			dms := func(v float64) []byte {
				d := float64(int(v))
				return slices.Concat(rational(d), rational(0), rational((v-d)*3600))
			}
			gps = ifd(gpsAt, []entry{ascii(1, "N"), {2, 5, 3, dms(s.Lat)}, ascii(3, "E"), {4, 5, 3, dms(s.Lon)}})
		}
		tiff := slices.Concat([]byte("II*\x00\x08\x00\x00\x00"), ifd(8, root), exif, gps)
		segment(0xe1, append([]byte("Exif\x00\x00"), tiff...))
	}
	if s.XMP {
		segment(0xe1, []byte("http://ns.adobe.com/xap/1.0/\x00"+`<x:xmpmeta><rdf:Description drone-dji:Version="1.6"/></x:xmpmeta>`))
	}
	segment(0xc0, []byte{8, byte(s.H >> 8), byte(s.H), byte(s.W >> 8), byte(s.W), 3})
	out.Write([]byte{0xff, 0xd9})
	return out.Bytes()
}

// At moves a positioned shot i×11 m north, as consecutive photos along a flight line.
func (s Shot) At(i int) Shot {
	if s.Lat != 0 || s.Lon != 0 {
		s.Lat += float64(i) * 0.0001
	}
	return s
}

// Write creates each named photo under dir; names are slash-separated relative paths.
// Positioned shots are laid along a flight line in name order (see At), so a folder of
// identical shots is still a flight that photoset accepts.
func Write(t testing.TB, dir string, files map[string]Shot) {
	t.Helper()
	names := slices.Sorted(maps.Keys(files))
	for i, name := range names {
		s := files[name].At(i)
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, s.JPEG(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
