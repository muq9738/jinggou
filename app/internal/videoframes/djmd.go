package videoframes

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/muq9738/jinggou/app/internal/process"
)

var degreesByDefault = map[string]bool{
	"dvtm_Mavic4.proto": true, "dvtm_Mini5Pro.proto": true,
	"dvtm_NEO2.proto": true, "dvtm_Lito_X1.proto": true,
}
var radiansByDefault = map[string]bool{
	"dvtm_AVATA2.proto": true, "dvtm_wm265e.proto": true,
	"dvtm_Mini4_Pro.proto": true, "dvtm_dji_neo.proto": true,
	"dvtm_Air3.proto": true, "dvtm_Air3s.proto": true,
	"dvtm_wa345e.proto": true, "dvtm_wm261.proto": true, "dvtm_wm260.proto": true,
}
var djmdCameraModel = regexp.MustCompile(`(?i)^(?:(?:DJI|Hasselblad)\s+)?((?:FC\d+|L\d+D-|M\d+[A-Z])[A-Z0-9-]*)$`)
var djmdStream = regexp.MustCompile(`(?im)^\s*Stream #0:(\d+)[^\n]*\bData:[^\n]*\(djmd\s*/`)

// protoField returns a length-delimited value in bytes or a varint in number.
func protoField(data []byte, id, wire int) (value []byte, number uint64, ok bool) {
	varint := func() (uint64, bool) {
		var v uint64
		for shift := uint(0); shift < 70 && len(data) > 0; shift += 7 {
			b := data[0]
			data = data[1:]
			if shift == 63 && b > 1 {
				return 0, false
			}
			v |= uint64(b&0x7f) << shift
			if b < 0x80 {
				return v, true
			}
		}
		return 0, false
	}
	for len(data) > 0 {
		key, valid := varint()
		if !valid {
			return nil, 0, false
		}
		fieldID, fieldWire := int(key>>3), int(key&7)
		if fieldID == 0 {
			return nil, 0, false
		}
		if fieldID == id && fieldWire == wire {
			switch wire {
			case 0:
				n, valid := varint()
				return nil, n, valid
			case 1:
				if len(data) < 8 {
					return nil, 0, false
				}
				return data[:8], 0, true
			case 2:
				n, valid := varint()
				if !valid || n > uint64(len(data)) {
					return nil, 0, false
				}
				return data[:int(n)], 0, true
			case 5:
				if len(data) < 4 {
					return nil, 0, false
				}
				return data[:4], 0, true
			default:
				return nil, 0, false
			}
		}
		switch fieldWire {
		case 0:
			if _, valid := varint(); !valid {
				return nil, 0, false
			}
		case 1:
			if len(data) < 8 {
				return nil, 0, false
			}
			data = data[8:]
		case 2:
			n, valid := varint()
			if !valid || n > uint64(len(data)) {
				return nil, 0, false
			}
			data = data[n:]
		case 5:
			if len(data) < 4 {
				return nil, 0, false
			}
			data = data[4:]
		default:
			return nil, 0, false
		}
	}
	return nil, 0, false
}

func protoChild(data []byte, id int) []byte {
	value, _, ok := protoField(data, id, 2)
	if !ok {
		return nil
	}
	return value
}

func protoString(data []byte, id int) string {
	value := protoChild(data, id)
	if value == nil {
		return ""
	}
	return string(value)
}

func protoFloat32(data []byte, id int) (float64, bool) {
	raw, _, ok := protoField(data, id, 5)
	if !ok || len(raw) != 4 {
		return 0, false
	}
	v := float64(math.Float32frombits(binary.LittleEndian.Uint32(raw)))
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

func protoPackedVarints(data []byte) ([]uint64, bool) {
	if len(data) == 0 {
		return nil, false
	}
	var out []uint64
	for len(data) > 0 {
		var v uint64
		done := false
		for shift := uint(0); shift < 70 && len(data) > 0; shift += 7 {
			b := data[0]
			data = data[1:]
			if shift == 63 && b > 1 {
				return nil, false
			}
			v |= uint64(b&0x7f) << shift
			if b < 0x80 {
				done = true
				break
			}
		}
		if !done {
			return nil, false
		}
		out = append(out, v)
	}
	return out, len(out) > 0
}

func protoEulerAttitude(node []byte, rollFirst bool) *attitude {
	if len(node) == 0 {
		return nil
	}
	_, raw1, has1 := protoField(node, 1, 0)
	_, raw2, has2 := protoField(node, 2, 0)
	_, rawYaw, hasYaw := protoField(node, 3, 0)
	if !has1 && !has2 && !hasYaw {
		return nil
	}
	v1 := float64(int64(raw1)) / 10
	v2 := float64(int64(raw2)) / 10
	a := attitude{
		pitch: v1,
		roll:  v2,
		yaw:   float64(int64(rawYaw)) / 10,
	}
	if rollFirst {
		a.roll, a.pitch = v1, v2
	}
	if math.Abs(a.pitch) > 180 || math.Abs(a.roll) > 180 || math.Abs(a.yaw) > 360 {
		return nil
	}
	return &a
}

func protoQuatAttitude(node []byte) *attitude {
	if len(node) == 0 {
		return nil
	}
	w, okW := protoFloat32(node, 1)
	x, okX := protoFloat32(node, 2)
	y, okY := protoFloat32(node, 3)
	z, okZ := protoFloat32(node, 4)
	if !okW && !okX && !okY && !okZ {
		return nil
	}
	norm := w*w + x*x + y*y + z*z
	if norm < 0.8 || norm > 1.25 {
		return nil
	}
	inv := 1 / math.Sqrt(norm)
	w, x, y, z = w*inv, x*inv, y*inv, z*inv
	sinp := 2 * (w*y - z*x)
	if sinp > 1 {
		sinp = 1
	} else if sinp < -1 {
		sinp = -1
	}
	a := attitude{
		pitch: math.Asin(sinp) * 180 / math.Pi,
		roll:  math.Atan2(2*(w*x+y*z), 1-2*(x*x+y*y)) * 180 / math.Pi,
		yaw:   math.Atan2(2*(w*z+x*y), 1-2*(y*y+z*z)) * 180 / math.Pi,
	}
	return &a
}

func djmdRelativeAltitude(droneMsg []byte) *float64 {
	relNode := protoChild(droneMsg, 5)
	if len(relNode) == 0 {
		return nil
	}
	var meters float64
	if mm, ok := protoFloat32(relNode, 1); ok {
		meters = mm / 1000
	} else if _, rawMM, ok := protoField(relNode, 1, 0); ok {
		meters = float64(int64(rawMM)) / 1000
	} else {
		return nil
	}
	if math.IsNaN(meters) || math.Abs(meters) >= 100000 {
		return nil
	}
	return &meters
}

func djmdGimbalAttitude(root3 []byte, droneBranch int) *attitude {
	// Prefer a sibling branch explicitly marked as gimbal (device_type == 3 in header .1.3).
	for _, b := range []int{4, 3, 5} {
		if b == droneBranch {
			continue
		}
		gMsg := protoChild(root3, b)
		if len(gMsg) == 0 {
			continue
		}
		_, devType, hasType := protoField(protoChild(gMsg, 1), 3, 0)
		if hasType && devType == 3 {
			if a := protoEulerAttitude(protoChild(gMsg, 3), false); a != nil {
				return a
			}
			if a := protoQuatAttitude(protoChild(gMsg, 4)); a != nil {
				return a
			}
		}
	}
	// Fallback when header device_type is omitted: check branch 4 if drone is branch 3 and a valid quaternion or Euler node is present.
	if droneBranch == 3 {
		if gMsg := protoChild(root3, 4); len(gMsg) > 0 {
			if q := protoQuatAttitude(protoChild(gMsg, 4)); q != nil {
				if a := protoEulerAttitude(protoChild(gMsg, 3), false); a != nil {
					return a
				}
				return q
			}
		}
	}
	return nil
}

func protoISO(node []byte) (uint16, bool) {
	if len(node) == 0 {
		return 0, false
	}
	if iso, ok := protoFloat32(node, 1); ok && iso >= 1 && iso <= 65535 {
		return uint16(math.Round(iso)), true
	}
	if _, raw, ok := protoField(node, 1, 0); ok && raw >= 1 && raw <= 65535 {
		return uint16(raw), true
	}
	return 0, false
}

func protoRational(node []byte) (uint32, uint32, bool) {
	vals, ok := protoPackedVarints(protoChild(node, 1))
	if !ok || len(vals) != 2 || vals[0] == 0 || vals[1] == 0 || vals[0] > math.MaxUint32 || vals[1] > math.MaxUint32 {
		return 0, 0, false
	}
	return uint32(vals[0]), uint32(vals[1]), true
}

func djmdCameraFields(root3 []byte, protocol string, p *position) {
	cam := protoChild(root3, 2)
	if len(cam) == 0 {
		return
	}
	setExposure := func(fieldID int) {
		if num, den, ok := protoRational(protoChild(cam, fieldID)); ok {
			if secs := float64(num) / float64(den); secs > 0 && secs <= 30 {
				p.exposureNum, p.exposureDen = num, den
			}
		}
	}
	setFNumber := func(fieldID int) {
		if num, den, ok := protoRational(protoChild(cam, fieldID)); ok {
			// Guard against protocols that store focal length (e.g. 14.45 mm) in this slot.
			if fn := float64(num) / float64(den); fn >= 1.0 && fn <= 11.0 {
				p.fNumberNum, p.fNumberDen = num, den
			}
		}
	}
	switch protocol {
	case "dvtm_AVATA2.proto", "dvtm_dji_neo.proto", "dvtm_NEO2.proto":
		if iso, ok := protoISO(protoChild(cam, 2)); ok {
			p.iso = iso
		}
		setExposure(4)
		setFNumber(10)
	case "dvtm_Mini4_Pro.proto", "dvtm_Air3.proto", "dvtm_Air3s.proto", "dvtm_Lito_X1.proto":
		if iso, ok := protoISO(protoChild(cam, 7)); ok {
			p.iso = iso
		} else if iso, ok := protoISO(protoChild(cam, 9)); ok {
			p.iso = iso
		}
		setExposure(10)
		setFNumber(11)
	case "dvtm_Mavic4.proto":
		if iso, ok := protoISO(protoChild(cam, 9)); ok {
			p.iso = iso
		}
		setExposure(10)
		// In dvtm_Mavic4.proto, cam.11.1 stores physical focal length (e.g. 1445/100 = 14.45 mm), not FNumber.
		if num, den, ok := protoRational(protoChild(cam, 11)); ok {
			if mm := float64(num) / float64(den); mm >= 1.0 && mm <= 200.0 {
				p.focalNum, p.focalDen = num, den
			}
		}
	default:
		if iso, ok := protoISO(protoChild(cam, 9)); ok {
			p.iso = iso
		}
		setExposure(10)
		setFNumber(11)
	}
	if zoom, ok := protoFloat32(protoChild(cam, 23), 1); ok && zoom >= 1 && zoom <= 100 {
		p.digitalZoom = zoom
	}
	if _, sw, ok := protoField(protoChild(cam, 38), 1, 0); ok && sw >= 1000 && sw <= 50000 {
		p.sensorWidthUM = uint32(sw)
	}
}

func djmdPosition(data []byte, protocol string) (position, bool) {
	root3 := protoChild(data, 3)
	for _, branch := range []int{3, 4} {
		droneMsg := protoChild(root3, branch)
		message := protoChild(droneMsg, 4)
		gps := protoChild(message, 1)
		latBytes, _, latOK := protoField(gps, 2, 1)
		lonBytes, _, lonOK := protoField(gps, 3, 1)
		_, altitudeMM, altitudeOK := protoField(message, 2, 0)
		if !latOK || !lonOK || !altitudeOK {
			continue
		}
		rawLat := math.Float64frombits(binary.LittleEndian.Uint64(latBytes))
		rawLon := math.Float64frombits(binary.LittleEndian.Uint64(lonBytes))
		_, units, unitOK := protoField(gps, 1, 0)
		if !unitOK {
			switch {
			case degreesByDefault[protocol]:
				units = 1
			case radiansByDefault[protocol]:
				units = 0
			case math.Abs(rawLat) > math.Pi/2 || math.Abs(rawLon) > math.Pi:
				units = 1
			default:
				continue
			}
		}
		if units > 1 {
			continue
		}
		scale := 1.0
		if units == 0 {
			scale = 180 / math.Pi
		}
		lat, lon := rawLat*scale, rawLon*scale
		altitude := float64(int64(altitudeMM)) / 1000
		if math.IsNaN(lat) || math.IsNaN(lon) || math.Abs(lat) > 90 || math.Abs(lon) > 180 ||
			(lat == 0 && lon == 0) || math.Abs(altitude) > 100000 {
			continue
		}
		p := position{
			lat:              lat,
			lon:              lon,
			absoluteAltitude: &altitude,
			relativeAltitude: djmdRelativeAltitude(droneMsg),
			// DJI::DroneInfo stores (1=Roll, 2=Pitch, 3=Yaw), unlike GimbalInfo (1=Pitch, 2=Roll, 3=Yaw).
			flight: protoEulerAttitude(protoChild(droneMsg, 3), true),
			gimbal: djmdGimbalAttitude(root3, branch),
		}
		djmdCameraFields(root3, protocol, &p)
		return p, true
	}
	return position{}, false
}

func djmdProtocolAndModel(data []byte) (protocol, model string) {
	protocol, model, _ = djmdHeaderInfo(data)
	return
}

func parseDJMDCameraModel(raw string) string {
	match := djmdCameraModel.FindStringSubmatch(strings.TrimSpace(raw))
	if match == nil {
		return ""
	}
	_, canonical, _ := canonicalCamera(strings.ToUpper(match[1]))
	return canonical
}

func djmdHeaderInfo(data []byte) (protocol, model, product string) {
	desc := protoChild(protoChild(data, 1), 1)
	protocol = protoString(desc, 1)
	rawProduct := strings.TrimSpace(protoString(desc, 10))
	if rawProduct != "" {
		rawProduct = strings.TrimSpace(strings.TrimPrefix(rawProduct, "DJI "))
		if printableASCII(rawProduct) {
			product = rawProduct
		}
	}
	for _, cam := range [][]byte{
		protoChild(protoChild(protoChild(data, 2), 2), 1),
		protoChild(protoChild(protoChild(data, 3), 2), 1),
	} {
		if m := parseDJMDCameraModel(protoString(cam, 4)); m != "" {
			model = m
			break
		}
	}
	return
}

func printableASCII(s string) bool {
	if s == "" || len(s) > 64 {
		return false
	}
	for _, c := range s {
		if c < 32 || c > 126 {
			return false
		}
	}
	return true
}

func lerpAngle(a, b, alpha float64) float64 {
	delta := math.Mod(b-a+540, 360) - 180
	v := a + delta*alpha
	if v > 180 {
		v -= 360
	} else if v <= -180 {
		v += 360
	}
	return v
}

// interpolateDJMDTrack removes 10 Hz staircase quantization on 30/60 fps video
// tracks by linearly interpolating GPS and attitude between adjacent telemetry
// updates separated by at most 500 ms.
func interpolateDJMDTrack(positions []position) {
	if len(positions) < 3 {
		return
	}
	const maxGapMS = 500
	// 1. Interpolate GPS lat/lon and altitude across 10 Hz steps.
	gpsKnots := []int{0}
	for i := 1; i < len(positions); i++ {
		prev, cur := positions[i-1], positions[i]
		altChanged := (prev.absoluteAltitude == nil) != (cur.absoluteAltitude == nil) ||
			(prev.absoluteAltitude != nil && *prev.absoluteAltitude != *cur.absoluteAltitude)
		relChanged := (prev.relativeAltitude == nil) != (cur.relativeAltitude == nil) ||
			(prev.relativeAltitude != nil && *prev.relativeAltitude != *cur.relativeAltitude)
		if cur.lat != prev.lat || cur.lon != prev.lon || altChanged || relChanged {
			gpsKnots = append(gpsKnots, i)
		}
	}
	for k := 0; k+1 < len(gpsKnots); k++ {
		a, b := gpsKnots[k], gpsKnots[k+1]
		if b-a <= 1 {
			continue
		}
		dt := positions[b].start - positions[a].start
		if dt <= 0 || dt > maxGapMS {
			continue
		}
		pA, pB := positions[a], positions[b]
		dLat := (pB.lat - pA.lat) * 111320
		dLon := (pB.lon - pA.lon) * 111320 * math.Cos(pA.lat*math.Pi/180)
		if math.Hypot(dLat, dLon) > 50 {
			continue
		}
		for i := a + 1; i < b; i++ {
			alpha := float64(positions[i].start-pA.start) / float64(dt)
			if alpha <= 0 || alpha >= 1 {
				continue
			}
			positions[i].lat = pA.lat + (pB.lat-pA.lat)*alpha
			positions[i].lon = pA.lon + (pB.lon-pA.lon)*alpha
			if pA.absoluteAltitude != nil && pB.absoluteAltitude != nil {
				v := *pA.absoluteAltitude + (*pB.absoluteAltitude-*pA.absoluteAltitude)*alpha
				positions[i].absoluteAltitude = &v
			}
			if pA.relativeAltitude != nil && pB.relativeAltitude != nil {
				v := *pA.relativeAltitude + (*pB.relativeAltitude-*pA.relativeAltitude)*alpha
				positions[i].relativeAltitude = &v
			}
		}
	}
	// 2. Interpolate flight and gimbal attitude independently across their update steps.
	interpAtt := func(get func(int) *attitude, set func(int, *attitude)) {
		knots := make([]int, 0, len(positions)/6+2)
		for i := range positions {
			cur := get(i)
			if cur == nil {
				continue
			}
			if len(knots) == 0 {
				knots = append(knots, i)
				continue
			}
			prev := get(knots[len(knots)-1])
			if prev == nil || *cur != *prev {
				knots = append(knots, i)
			}
		}
		for k := 0; k+1 < len(knots); k++ {
			a, b := knots[k], knots[k+1]
			if b-a <= 1 {
				continue
			}
			dt := positions[b].start - positions[a].start
			if dt <= 0 || dt > maxGapMS {
				continue
			}
			attA, attB := get(a), get(b)
			if attA == nil || attB == nil {
				continue
			}
			for i := a + 1; i < b; i++ {
				if get(i) == nil {
					continue
				}
				alpha := float64(positions[i].start-positions[a].start) / float64(dt)
				if alpha <= 0 || alpha >= 1 {
					continue
				}
				v := attitude{
					pitch: attA.pitch + (attB.pitch-attA.pitch)*alpha,
					roll:  attA.roll + (attB.roll-attA.roll)*alpha,
					yaw:   lerpAngle(attA.yaw, attB.yaw, alpha),
				}
				set(i, &v)
			}
		}
	}
	interpAtt(func(i int) *attitude { return positions[i].flight }, func(i int, a *attitude) { positions[i].flight = a })
	interpAtt(func(i int) *attitude { return positions[i].gimbal }, func(i int, a *attitude) { positions[i].gimbal = a })
}

// parseDJMDTrack joins FFmpeg's framecrc packet boundaries with the raw data
// stream. Reading packets by offset avoids loading a second, large data track.
func parseDJMDTrack(rawPath, indexPath string) ([]position, string) {
	positions, model, _ := parseDJMDTrackMeta(rawPath, indexPath)
	return positions, model
}

func parseDJMDTrackMeta(rawPath, indexPath string) ([]position, string, string) {
	raw, err := os.Open(rawPath)
	if err != nil {
		return nil, "", ""
	}
	defer raw.Close()
	info, err := raw.Stat()
	if err != nil {
		return nil, "", ""
	}
	index, err := os.Open(indexPath)
	if err != nil {
		return nil, "", ""
	}
	defer index.Close()
	var numerator, denominator int64
	var offset int64
	var positions []position
	protocol, model, product := "", "", ""
	first := true
	scanner := bufio.NewScanner(index)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if strings.HasPrefix(line, "#tb 0:") {
			_, _ = fmt.Sscanf(line, "#tb 0: %d/%d", &numerator, &denominator)
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Split(line, ",")
		if len(fields) < 5 || numerator <= 0 || denominator <= 0 {
			return nil, "", ""
		}
		values := make([]int64, 5)
		for i := range values {
			values[i], err = strconv.ParseInt(strings.TrimSpace(fields[i]), 10, 64)
			if err != nil {
				return nil, "", ""
			}
		}
		pts, duration, size := values[2], values[3], values[4]
		if size <= 0 || size > 65536 || duration <= 0 || offset+size > info.Size() {
			return nil, "", ""
		}
		packet := make([]byte, int(size))
		if _, err := raw.ReadAt(packet, offset); err != nil {
			return nil, "", ""
		}
		offset += size
		if first {
			protocol, model, product = djmdHeaderInfo(packet)
			first = false
		}
		p, ok := djmdPosition(packet, protocol)
		if !ok {
			continue
		}
		start := float64(pts) * float64(numerator) * 1000 / float64(denominator)
		end := float64(pts+duration) * float64(numerator) * 1000 / float64(denominator)
		p.start, p.end = int64(math.Floor(start)), int64(math.Ceil(end))
		positions = append(positions, p)
	}
	if scanner.Err() != nil || offset != info.Size() {
		return nil, "", ""
	}
	interpolateDJMDTrack(positions)
	if model == "" && (protocol == "dvtm_Mavic4.proto" || strings.EqualFold(product, "Mavic4")) {
		// Mavic 4 Pro's 28mm wide Hasselblad camera is L3D-100c (14.45 mm).
		// Only infer it when focal length matches (or is absent), avoiding tele lenses.
		wideLens := true
		for _, p := range positions {
			if p.focalNum > 0 && p.focalDen > 0 {
				mm := float64(p.focalNum) / float64(p.focalDen)
				wideLens = mm >= 13.5 && mm <= 15.5
				break
			}
		}
		if wideLens {
			model = "L3D-100c"
		}
	}
	return positions, model, product
}

func djmdStreamIndex(output []byte) string {
	match := djmdStream.FindSubmatch(output)
	if match == nil {
		return ""
	}
	return "0:" + string(match[1])
}

// Newer DJI cameras store telemetry in a binary djmd data track instead of subtitles.
// Locate it by codec tag: dbgi and other data tracks are not interchangeable and can be large.
func dataTrackPositions(ctx context.Context, ff, path string) ([]position, string, string) {
	probe := process.CommandContext(ctx, ff, "-hide_banner", "-nostdin", "-protocol_whitelist", "file,pipe", "-f", "mov", "-i", path)
	probeOutput, _ := probe.CombinedOutput() // no output file is intentional; the stream table is the probe result
	stream := djmdStreamIndex(probeOutput)
	if stream == "" {
		return nil, "", ""
	}
	dir, err := os.MkdirTemp("", "video-djmd-")
	if err != nil {
		return nil, "", ""
	}
	defer os.RemoveAll(dir)
	rawPath, indexPath := filepath.Join(dir, "track.bin"), filepath.Join(dir, "track.framecrc")
	args := []string{"-hide_banner", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
		"-f", "mov", "-i", path, "-map", stream, "-c", "copy", "-f", "data", rawPath,
		"-map", stream, "-c", "copy", "-f", "framecrc", indexPath}
	cmd := process.CommandContext(ctx, ff, args...)
	if err := cmd.Run(); err != nil {
		return nil, "", ""
	}
	return parseDJMDTrackMeta(rawPath, indexPath)
}
