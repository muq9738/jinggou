package videoframes

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/muq9738/jinggou/app/internal/process"
)

type attitude struct {
	pitch, roll, yaw float64
}

type position struct {
	start, end                         int64
	lat, lon                           float64
	absoluteAltitude, relativeAltitude *float64
	flight                             *attitude
	gimbal                             *attitude
	iso                                uint16
	exposureNum, exposureDen           uint32
	fNumberNum, fNumberDen             uint32
	focalNum, focalDen                 uint32
	digitalZoom                        float64
	sensorWidthUM                      uint32
}

type videoMeta struct {
	model       string
	productName string
	createdAt   time.Time
}

var cueClock = regexp.MustCompile(`(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)`)
var legacyGPS = regexp.MustCompile(`(?i)\bGPS\s*\(\s*([-+\d.]+)\s*,\s*([-+\d.]+)`)
var legacyHeight = regexp.MustCompile(`(?i)\bH\s+([-+\d.]+)\s*m`)
var namedValue = regexp.MustCompile(`(?i)\b(latitude|longitude|abs_alt|rel_alt|iso|fnum|focal_len|dzoom)\s*:\s*([-+\d.]+)`)
var legacyFNum = regexp.MustCompile(`(?i)\bF/(\d+(?:\.\d+)?)`)
var legacyShutter = regexp.MustCompile(`(?i)\bSS\s+(\d+(?:\.\d+)?)`)
var namedShutter = regexp.MustCompile(`(?i)\bshutter\s*:\s*(\d+)\s*/\s*(\d+(?:\.\d+)?)`)
var legacyISO = regexp.MustCompile(`(?i)\bISO\s+(\d+)`)
var legacyDZoom = regexp.MustCompile(`(?i)\bDZOOM\s+(\d+(?:\.\d+)?)`)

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
		if m := legacyFNum.FindStringSubmatch(block); m != nil {
			set("fnum", m[1])
		}
		if m := legacyISO.FindStringSubmatch(block); m != nil {
			set("iso", m[1])
		}
		if m := legacyDZoom.FindStringSubmatch(block); m != nil {
			set("dzoom", m[1])
		}
		for _, m := range namedValue.FindAllStringSubmatch(block, -1) {
			set(strings.ToLower(m[1]), m[2])
		}
		lat, a := values["latitude"]
		lon, b := values["longitude"]
		if !a || !b || (lat == 0 && lon == 0) || math.Abs(lat) > 90 || math.Abs(lon) > 180 {
			continue
		}
		p := position{start: clock(t[1:5]), end: clock(t[5:]), lat: lat, lon: lon}
		if h, ok := values["abs_alt"]; ok && math.Abs(h) < 100000 {
			p.absoluteAltitude = &h
		}
		if h, ok := values["rel_alt"]; ok && math.Abs(h) < 100000 {
			p.relativeAltitude = &h
		}
		if iso, ok := values["iso"]; ok && iso >= 1 && iso <= 65535 {
			p.iso = uint16(math.Round(iso))
		}
		if fn, ok := values["fnum"]; ok && fn > 0 && fn < 100 {
			p.fNumberNum, p.fNumberDen = uint32(math.Round(fn*100)), 100
		}
		if dz, ok := values["dzoom"]; ok && dz >= 1 && dz <= 100 {
			p.digitalZoom = dz
		}
		if m := namedShutter.FindStringSubmatch(block); m != nil {
			num, e1 := strconv.ParseUint(m[1], 10, 32)
			den, e2 := strconv.ParseFloat(m[2], 64)
			if e1 == nil && e2 == nil && num > 0 && den > 0 {
				p.exposureNum, p.exposureDen = uint32(num*10), uint32(math.Round(den*10))
			}
		} else if m := legacyShutter.FindStringSubmatch(block); m != nil {
			if ss, e := strconv.ParseFloat(m[1], 64); e == nil && ss > 0 && ss < 1e6 {
				p.exposureNum, p.exposureDen = 100, uint32(math.Round(ss*100))
			}
		}
		result = append(result, p)
	}
	return result
}
func subtitles(ctx context.Context, ff, path string) []position {
	cmd := process.CommandContext(ctx, ff, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", path, "-map", "0:s:0", "-f", "srt", "pipe:1")
	data, err := cmd.Output()
	if err != nil {
		return nil
	}
	return parseCues(string(data))
}

func mp4BoxData(path string, tags []string, maxBytes int64) []byte {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil
	}
	start, end := int64(0), info.Size()
	for _, tag := range tags {
		found := false
		for start+8 <= end {
			var header [16]byte
			if _, err = f.ReadAt(header[:8], start); err != nil {
				return nil
			}
			size := int64(binary.BigEndian.Uint32(header[:]))
			prefix := int64(8)
			if size == 1 {
				if _, err = f.ReadAt(header[8:], start+8); err != nil {
					return nil
				}
				size = int64(binary.BigEndian.Uint64(header[8:]))
				prefix = 16
			}
			if size == 0 {
				size = end - start
			}
			if size < prefix || size > end-start {
				return nil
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
			return nil
		}
	}
	if end-start <= 0 || end-start > maxBytes {
		return nil
	}
	data := make([]byte, end-start)
	if _, err = f.ReadAt(data, start); err != nil {
		return nil
	}
	return data
}

// DJI stores the camera model in moov/udta/©mdl. Skip media data by box size.
func cameraModel(path string) string {
	data := mp4BoxData(path, []string{"moov", "udta", "\xa9mdl"}, 128)
	if len(data) == 0 {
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

// Read MP4 moov/mvhd creation_time (seconds since 1904-01-01 UTC).
func videoCreationTime(path string) time.Time {
	data := mp4BoxData(path, []string{"moov", "mvhd"}, 256)
	if len(data) < 12 {
		return time.Time{}
	}
	const macEpochOffset = 2082844800 // seconds from 1904-01-01 to 1970-01-01
	var secs uint64
	switch data[0] {
	case 0:
		secs = uint64(binary.BigEndian.Uint32(data[4:8]))
	case 1:
		if len(data) < 20 {
			return time.Time{}
		}
		secs = binary.BigEndian.Uint64(data[4:12])
	default:
		return time.Time{}
	}
	// Reject unset (0) or pre-2000 placeholder timestamps from synthetic videos.
	if secs < macEpochOffset+946684800 {
		return time.Time{}
	}
	return time.Unix(int64(secs-macEpochOffset), 0)
}

type cameraSpec struct {
	make       string
	model      string
	focalMM100 uint32
	focal35mm  uint16
}

// Verified DJI camera optical focal lengths (1/100 mm) and 35 mm equivalents.
var cameraSpecs = map[string]cameraSpec{
	"FC7303":   {focalMM100: 449, focal35mm: 24},                                                  // Mini 2 / Mini 2 SE
	"FC7703":   {focalMM100: 449, focal35mm: 24},                                                  // Mini 4K
	"FC3582":   {focalMM100: 672, focal35mm: 24},                                                  // Mini 3 Pro
	"FC3682":   {focalMM100: 672, focal35mm: 24},                                                  // Mini 3
	"FC8482":   {focalMM100: 672, focal35mm: 24},                                                  // Mini 4 Pro
	"FC9313":   {focalMM100: 867, focal35mm: 24},                                                  // Mini 5 Pro
	"FC9589":   {focalMM100: 672, focal35mm: 24},                                                  // Lito X1 / Flip
	"FC8282":   {focalMM100: 672, focal35mm: 24},                                                  // Air 3 wide
	"FC9113":   {focalMM100: 867, focal35mm: 24},                                                  // Air 3S wide
	"FC3411":   {focalMM100: 838, focal35mm: 22},                                                  // Air 2S
	"FC3170":   {focalMM100: 450, focal35mm: 24},                                                  // Mavic Air 2
	"L2D-20C":  {make: "Hasselblad", model: "L2D-20c", focalMM100: 1229, focal35mm: 24},           // Mavic 3 Hasselblad
	"L3D-100C": {make: "Hasselblad", model: "L3D-100c", focalMM100: 1445, focal35mm: 28},          // Mavic 4 Pro Hasselblad
	"FC4382":   {focalMM100: 1229, focal35mm: 24},                                                 // Mavic 3 Pro / Classic
	"M3E":      {focalMM100: 1229, focal35mm: 24},                                                 // Mavic 3 Enterprise
	"FC9182":   {focalMM100: 248, focal35mm: 14},                                                  // DJI Neo
	"FC8671":   {focalMM100: 248, focal35mm: 12},                                                  // Avata 2
}

func canonicalCamera(model string) (camMake, camModel string, spec cameraSpec) {
	model = strings.TrimSpace(model)
	if model == "" {
		return "", "", cameraSpec{}
	}
	spec = cameraSpecs[strings.ToUpper(model)]
	camMake = spec.make
	if camMake == "" {
		camMake = "DJI"
	}
	camModel = spec.model
	if camModel == "" {
		camModel = model
	}
	return camMake, camModel, spec
}

// Build little-endian TIFF IFDs with offsets relative to the TIFF header.
type field struct {
	tag, kind uint16
	count     uint32
	data      []byte
}

var le = binary.LittleEndian

func u16(v uint16) []byte { b := make([]byte, 2); le.PutUint16(b, v); return b }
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
	sorted := append([]field(nil), fields...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].tag < sorted[j].tag })
	table := make([]byte, 6+12*len(sorted))
	le.PutUint16(table, uint16(len(sorted)))
	for i, f := range sorted {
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
func xmlAttrEscape(s string) string {
	r := strings.NewReplacer("&", "&amp;", "\"", "&quot;", "<", "&lt;", ">", "&gt;")
	return r.Replace(s)
}
func metadata(model string, p *position, w, h int, ms int64) []byte {
	return frameMetadata(videoMeta{model: model}, p, w, h, ms)
}
func frameMetadata(meta videoMeta, p *position, w, h int, ms int64) []byte {
	camMake, model, spec := canonicalCamera(meta.model)
	var frameTime time.Time
	if !meta.createdAt.IsZero() {
		frameTime = meta.createdAt.Add(time.Duration(ms) * time.Millisecond).Local()
	}
	var root []field
	if model != "" {
		root = append(root, ascii(271, camMake), ascii(272, model))
	}
	root = append(root, field{274, 3, 1, u16(1)}) // Orientation: horizontal (normal)
	if !frameTime.IsZero() {
		root = append(root, ascii(306, frameTime.Format("2006:01:02 15:04:05")))
	}
	root = append(root, field{531, 3, 1, u16(1)}) // centered YCbCr
	photo := []field{
		{36864, 7, 4, []byte("0230")},
		{37121, 7, 4, []byte{1, 2, 3, 0}},
		{40960, 7, 4, []byte("0100")},
		{40961, 3, 1, u16(1)}, // ColorSpace: sRGB
		{40962, 4, 1, u32(uint32(w))},
		{40963, 4, 1, u32(uint32(h))},
	}
	if !frameTime.IsZero() {
		stamp := frameTime.Format("2006:01:02 15:04:05")
		photo = append(photo, ascii(36867, stamp), ascii(36868, stamp))
	}
	if p != nil {
		if p.exposureNum > 0 && p.exposureDen > 0 {
			photo = append(photo, field{33434, 5, 1, rational(p.exposureNum, p.exposureDen)})
		}
		if p.fNumberNum > 0 && p.fNumberDen > 0 {
			photo = append(photo, field{33437, 5, 1, rational(p.fNumberNum, p.fNumberDen)})
		}
		if p.iso > 0 {
			photo = append(photo, field{34855, 3, 1, u16(p.iso)})
		}
	}
	if p != nil && p.focalNum > 0 && p.focalDen > 0 {
		photo = append(photo, field{37386, 5, 1, rational(p.focalNum, p.focalDen)})
	} else if spec.focalMM100 != 0 {
		photo = append(photo, field{37386, 5, 1, rational(spec.focalMM100, 100)})
	}
	zoom := 1.0
	if p != nil && p.digitalZoom >= 1 && p.digitalZoom <= 100 {
		zoom = p.digitalZoom
	}
	if spec.focal35mm != 0 {
		// Only pair static 35mm spec when live focal length matches (or is absent),
		// so telephoto lenses on multi-camera drones don't get the wide 35mm tag.
		focalMatches := p == nil || p.focalNum == 0 || p.focalDen == 0 || spec.focalMM100 == 0 ||
			math.Abs(float64(p.focalNum)/float64(p.focalDen)-float64(spec.focalMM100)/100) <= 1.5
		if focalMatches {
			f35 := uint16(math.Round(float64(spec.focal35mm) * zoom))
			if f35 > 0 {
				photo = append(photo, field{41988, 5, 1, rational(uint32(math.Round(zoom*100)), 100)})
				photo = append(photo, field{41989, 3, 1, u16(f35)})
			}
		}
	}
	ptr := len(root)
	root = append(root, field{34665, 4, 1, u32(0)})
	if p != nil {
		root = append(root, field{34853, 4, 1, u32(0)})
	}
	photoStart := 8 + len(ifd(8, root))
	exif := ifd(photoStart, photo)
	root[ptr].data = u32(uint32(photoStart))
	var gps []byte
	var xmpAttrs strings.Builder
	xmpAttrs.WriteString(` dc:format="image/jpeg"`)
	if !frameTime.IsZero() {
		isoStamp := frameTime.Format("2006-01-02T15:04:05-07:00")
		fmt.Fprintf(&xmpAttrs, ` xmp:CreateDate="%s" xmp:ModifyDate="%s"`, isoStamp, isoStamp)
	}
	if model != "" {
		fmt.Fprintf(&xmpAttrs, ` tiff:Make="%s" tiff:Model="%s"`, xmlAttrEscape(camMake), xmlAttrEscape(model))
	}
	xmpAttrs.WriteString(` drone-dji:Version="1.6" drone-dji:CamReverse="0" drone-dji:GimbalReverse="0" drone-dji:ShutterType="Electronic"`)
	if meta.productName != "" {
		fmt.Fprintf(&xmpAttrs, ` drone-dji:ProductName="%s"`, xmlAttrEscape(meta.productName))
	}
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
		fields := []field{
			{0, 1, 4, []byte{2, 3, 0, 0}},
			ascii(1, ns),
			{2, 5, 3, coordinate(p.lat)},
			ascii(3, ew),
			{4, 5, 3, coordinate(p.lon)},
			ascii(18, "WGS-84"),
		}
		fmt.Fprintf(&xmpAttrs, ` drone-dji:GpsStatus="Normal" drone-dji:GpsLatitude="%+.9f" drone-dji:GpsLongitude="%+.9f"`, p.lat, p.lon)
		// Terra needs an EXIF altitude for georeferenced output. XMP keeps the telemetry's vertical reference.
		altitude := p.relativeAltitude
		if p.absoluteAltitude != nil {
			altitude = p.absoluteAltitude
			fmt.Fprintf(&xmpAttrs, ` drone-dji:AltitudeType="GpsFusionAlt" drone-dji:AbsoluteAltitude="%+.3f"`, *altitude)
		}
		if altitude != nil {
			h := *altitude
			sign := byte(0)
			if h < 0 {
				sign = 1
			}
			fields = append(fields, field{5, 1, 1, []byte{sign}}, field{6, 5, 1, rational(uint32(math.Round(math.Abs(h)*1000)), 1000)})
		}
		if p.relativeAltitude != nil {
			fmt.Fprintf(&xmpAttrs, ` drone-dji:RelativeAltitude="%+.3f"`, *p.relativeAltitude)
		}
		if p.gimbal != nil {
			fmt.Fprintf(&xmpAttrs, ` drone-dji:GimbalRollDegree="%+.2f" drone-dji:GimbalYawDegree="%+.2f" drone-dji:GimbalPitchDegree="%+.2f"`,
				p.gimbal.roll, p.gimbal.yaw, p.gimbal.pitch)
		}
		if p.flight != nil {
			fmt.Fprintf(&xmpAttrs, ` drone-dji:FlightRollDegree="%+.2f" drone-dji:FlightYawDegree="%+.2f" drone-dji:FlightPitchDegree="%+.2f"`,
				p.flight.roll, p.flight.yaw, p.flight.pitch)
		}
		gps = ifd(gpsStart, fields)
	}
	tiff := bytes.Join([][]byte{[]byte("Exif\x00\x00II\x2a\x00\x08\x00\x00\x00"), ifd(8, root), exif, gps}, nil)
	xmp := fmt.Sprintf(`<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="DJI Meta Data" xmlns:tiff="http://ns.adobe.com/tiff/1.0/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" xmlns:uav-video="urn:aioutputchart:uav-video:1.0" uav-video:FrameTimeMilliseconds="%d"%s/></rdf:RDF></x:xmpmeta>`, ms, xmpAttrs.String())
	packet := "<?xpacket begin=\"\ufeff\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>" + xmp + `<?xpacket end="w"?>`
	return append(app1(tiff), app1(append([]byte("http://ns.adobe.com/xap/1.0/\x00"), packet...))...)
}
