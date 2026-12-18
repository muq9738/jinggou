package videoframes

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
)

type position struct {
	start, end       int64
	lat, lon, height float64
	relative         bool
}

var cueClock = regexp.MustCompile(`(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)`)
var legacyGPS = regexp.MustCompile(`(?i)\bGPS\s*\(\s*([-+\d.]+)\s*,\s*([-+\d.]+)`)
var legacyHeight = regexp.MustCompile(`(?i)\bH\s+([-+\d.]+)\s*m`)
var namedValue = regexp.MustCompile(`(?i)\b(latitude|longitude|abs_alt|rel_alt)\s*:\s*([-+\d.]+)`)

func parseCues(s string) []position {
	var result []position
	for _, block := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n\n") {
		t := cueClock.FindStringSubmatch(block)
		if t == nil {
			continue
		}
		clock := func(v []string) int64 {
			var n [4]int64
			for i := range n {
				n[i], _ = strconv.ParseInt(v[i], 10, 64)
			}
			return ((n[0]*60+n[1])*60+n[2])*1000 + n[3]
		}
		values := map[string]float64{}
		set := func(k, s string) {
			if n, e := strconv.ParseFloat(s, 64); e == nil {
				values[k] = n
			}
		}
		if m := legacyGPS.FindStringSubmatch(block); m != nil {
			set("longitude", m[1])
			set("latitude", m[2])
		}
		if m := legacyHeight.FindStringSubmatch(block); m != nil {
			set("rel_alt", m[1])
		}
		for _, m := range namedValue.FindAllStringSubmatch(block, -1) {
			set(strings.ToLower(m[1]), m[2])
		}
		lat, a := values["latitude"]
		lon, b := values["longitude"]
		h, absolute := values["abs_alt"]
		if !absolute {
			var ok bool
			h, ok = values["rel_alt"]
			if !ok {
				continue
			}
		}
		if a && b && (lat != 0 || lon != 0) && math.Abs(lat) <= 90 && math.Abs(lon) <= 180 && math.Abs(h) < 100000 {
			result = append(result, position{clock(t[1:5]), clock(t[5:]), lat, lon, h, !absolute})
		}
	}
	return result
}
func subtitles(ctx context.Context, ff, path string) []position {
	cmd := exec.CommandContext(ctx, ff, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", path, "-map", "0:s:0", "-f", "srt", "pipe:1")
	data, err := cmd.Output()
	if err != nil {
		return nil
	}
	return parseCues(string(data))
}

// DJI stores the camera model in moov/udta/©mdl. Skip media data by box size.
func cameraModel(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return ""
	}
	start, end := int64(0), info.Size()
	for _, tag := range []string{"moov", "udta", "\xa9mdl"} {
		found := false
		for start+8 <= end {
			var header [16]byte
			if _, err = f.ReadAt(header[:8], start); err != nil {
				return ""
			}
			size := int64(binary.BigEndian.Uint32(header[:]))
			prefix := int64(8)
			if size == 1 {
				if _, err = f.ReadAt(header[8:], start+8); err != nil {
					return ""
				}
				size = int64(binary.BigEndian.Uint64(header[8:]))
				prefix = 16
			}
			if size == 0 {
				size = end - start
			}
			if size < prefix || size > end-start {
				return ""
			}
			if string(header[4:8]) == tag {
				end = start + size
				start += prefix
				found = true
				break
			}
			start += size
		}
		if !found {
			return ""
		}
	}
	if end-start > 128 {
		return ""
	}
	data := make([]byte, end-start)
	if _, err = f.ReadAt(data, start); err != nil {
		return ""
	}
	name := strings.TrimSpace(strings.SplitN(string(data), "\x00", 2)[0])
	for _, c := range name {
		if c < 32 || c > 126 {
			return ""
		}
	}
	return name
}

// Build little-endian TIFF IFDs with offsets relative to the TIFF header.
type field struct {
	tag, kind uint16
	count     uint32
	data      []byte
}

var le = binary.LittleEndian

func u32(v uint32) []byte { b := make([]byte, 4); le.PutUint32(b, v); return b }
func ascii(tag uint16, s string) field {
	data := append([]byte(s), 0)
	return field{tag, 2, uint32(len(data)), data}
}
func rational(n, d uint32) []byte { return append(u32(n), u32(d)...) }
func coordinate(v float64) []byte {
	a := uint64(math.Round(math.Abs(v) * 3600e6))
	return bytes.Join([][]byte{rational(uint32(a/3600000000), 1), rational(uint32(a/60000000%60), 1), rational(uint32(a%60000000), 1000000)}, nil)
}
func ifd(base int, fields []field) []byte {
	table := make([]byte, 6+12*len(fields))
	le.PutUint16(table, uint16(len(fields)))
	for i, f := range fields {
		e := table[2+12*i:]
		le.PutUint16(e, f.tag)
		le.PutUint16(e[2:], f.kind)
		le.PutUint32(e[4:], f.count)
		if len(f.data) <= 4 {
			copy(e[8:12], f.data)
		} else {
			le.PutUint32(e[8:], uint32(base+len(table)))
			table = append(table, f.data...)
			if len(table)%2 != 0 {
				table = append(table, 0)
			}
		}
	}
	return table
}
func app1(payload []byte) []byte {
	n := len(payload) + 2
	return append([]byte{255, 225, byte(n >> 8), byte(n)}, payload...)
}
func metadata(model string, p *position, w, h int, ms int64) []byte {
	var root []field
	if model != "" {
		root = append(root, ascii(271, "DJI"), ascii(272, model))
	}
	root = append(root, field{531, 3, 1, []byte{1, 0}}) // centered YCbCr
	photo := []field{{36864, 7, 4, []byte("0230")}, {37121, 7, 4, []byte{1, 2, 3, 0}}}
	focal := map[string]uint32{"FC7303": 449, "FC9313": 867}[model]
	if focal != 0 {
		photo = append(photo, field{37386, 5, 1, rational(focal, 100)})
	}
	photo = append(photo, field{40960, 7, 4, []byte("0100")}, field{40961, 3, 1, []byte{255, 255}}, field{40962, 4, 1, u32(uint32(w))}, field{40963, 4, 1, u32(uint32(h))})
	ptr := len(root)
	root = append(root, field{34665, 4, 1, u32(0)})
	if p != nil {
		root = append(root, field{34853, 4, 1, u32(0)})
	}
	photoStart := 8 + len(ifd(8, root))
	exif := ifd(photoStart, photo)
	root[ptr].data = u32(uint32(photoStart))
	var gps []byte
	attrs := ""
	if p != nil {
		gpsStart := photoStart + len(exif)
		root[ptr+1].data = u32(uint32(gpsStart))
		ns, ew := "N", "E"
		if p.lat < 0 {
			ns = "S"
		}
		if p.lon < 0 {
			ew = "W"
		}
		sign := byte(0)
		if p.height < 0 {
			sign = 1
		}
		gps = ifd(gpsStart, []field{{0, 1, 4, []byte{2, 3, 0, 0}}, ascii(1, ns), {2, 5, 3, coordinate(p.lat)}, ascii(3, ew), {4, 5, 3, coordinate(p.lon)}, {5, 1, 1, []byte{sign}}, {6, 5, 1, rational(uint32(math.Round(math.Abs(p.height)*1000)), 1000)}})
		heightTag := "AbsoluteAltitude"
		if p.relative {
			heightTag = "RelativeAltitude"
		}
		attrs = fmt.Sprintf(` drone-dji:GpsLatitude="%.8f" drone-dji:GpsLongitude="%.8f" drone-dji:%s="%+.3f"`, p.lat, p.lon, heightTag, p.height)
	}
	tiff := bytes.Join([][]byte{[]byte("Exif\x00\x00II\x2a\x00\x08\x00\x00\x00"), ifd(8, root), exif, gps}, nil)
	xmp := fmt.Sprintf(`<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" xmlns:uav-video="urn:aioutputchart:uav-video:1.0" uav-video:FrameTimeMilliseconds="%d"%s/></rdf:RDF></x:xmpmeta>`, ms, attrs)
	packet := "<?xpacket begin=\"\ufeff\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>" + xmp + `<?xpacket end="w"?>`
	return append(app1(tiff), app1(append([]byte("http://ns.adobe.com/xap/1.0/\x00"), packet...))...)
}
