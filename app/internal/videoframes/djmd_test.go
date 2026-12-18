package videoframes

import (
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func appendProtoVarint(dst []byte, value uint64) []byte {
	for value >= 0x80 {
		dst = append(dst, byte(value)|0x80)
		value >>= 7
	}
	return append(dst, byte(value))
}

func protoUintField(dst []byte, id int, value uint64) []byte {
	dst = appendProtoVarint(dst, uint64(id<<3))
	return appendProtoVarint(dst, value)
}

func protoBytesField(dst []byte, id int, value []byte) []byte {
	dst = appendProtoVarint(dst, uint64(id<<3|2))
	dst = appendProtoVarint(dst, uint64(len(value)))
	return append(dst, value...)
}

func protoDoubleField(dst []byte, id int, value float64) []byte {
	dst = appendProtoVarint(dst, uint64(id<<3|1))
	bits := math.Float64bits(value)
	for range 8 {
		dst = append(dst, byte(bits))
		bits >>= 8
	}
	return dst
}

func djmdTestPacket(protocol, model string, branch int, units *uint64, lat, lon float64, altitudeMM int64) []byte {
	gps := []byte(nil)
	if units != nil {
		gps = protoUintField(gps, 1, *units)
	}
	gps = protoDoubleField(gps, 2, lat)
	gps = protoDoubleField(gps, 3, lon)
	position := protoBytesField(nil, 1, gps)
	position = protoUintField(position, 2, uint64(altitudeMM))
	message := protoBytesField(nil, 4, position)
	body := protoBytesField(nil, branch, message)
	packet := protoBytesField(nil, 3, body)
	if protocol != "" {
		description := protoBytesField(nil, 1, []byte(protocol))
		packet = protoBytesField(packet, 1, protoBytesField(nil, 1, description))
	}
	if model != "" {
		camera := protoBytesField(nil, 4, []byte(model))
		packet = protoBytesField(packet, 2, protoBytesField(nil, 2, protoBytesField(nil, 1, camera)))
	}
	return packet
}

func TestDJMDPosition(t *testing.T) {
	radians := uint64(0)
	for _, tc := range []struct {
		name       string
		protocol   string
		branch     int
		units      *uint64
		lat, lon   float64
		altitudeMM int64
		wantLat    float64
		wantLon    float64
		wantOK     bool
	}{
		{name: "Mini5Pro degrees and negative altitude", protocol: "dvtm_Mini5Pro.proto", branch: 3, lat: 30.115451952414, lon: 120.132885087981, altitudeMM: -106831, wantLat: 30.115451952414, wantLon: 120.132885087981, wantOK: true},
		{name: "explicit radians in alternate layout", protocol: "dvtm_Air3.proto", branch: 4, units: &radians, lat: math.Pi / 6, lon: math.Pi * 2 / 3, altitudeMM: 50123, wantLat: 30, wantLon: 120, wantOK: true},
		{name: "unknown protocol with unambiguous degrees", branch: 3, lat: 30.2, lon: 120.1, altitudeMM: 1000, wantLat: 30.2, wantLon: 120.1, wantOK: true},
		{name: "unknown small coordinates without units", branch: 3, lat: .5, lon: 1, altitudeMM: 1000},
		{name: "zero coordinates", protocol: "dvtm_Mini5Pro.proto", branch: 3, lat: 0, lon: 0, altitudeMM: 1000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			packet := djmdTestPacket(tc.protocol, "DJI FC9313", tc.branch, tc.units, tc.lat, tc.lon, tc.altitudeMM)
			p, ok := djmdPosition(packet, tc.protocol)
			if ok != tc.wantOK {
				t.Fatalf("djmdPosition() ok = %v, want %v", ok, tc.wantOK)
			}
			if !ok {
				return
			}
			if math.Abs(p.lat-tc.wantLat) > 1e-9 || math.Abs(p.lon-tc.wantLon) > 1e-9 || p.absoluteAltitude == nil || *p.absoluteAltitude != float64(tc.altitudeMM)/1000 {
				t.Fatalf("unexpected position: %+v", p)
			}
		})
	}
}

func TestDJMDProtocolUnitDefaults(t *testing.T) {
	for _, protocol := range []string{"dvtm_Mavic4.proto", "dvtm_Mini5Pro.proto", "dvtm_NEO2.proto", "dvtm_Lito_X1.proto"} {
		t.Run(protocol+" degrees", func(t *testing.T) {
			p, ok := djmdPosition(djmdTestPacket(protocol, "", 3, nil, 30.2, 120.1, 35000), protocol)
			if !ok || p.lat != 30.2 || p.lon != 120.1 || p.absoluteAltitude == nil || *p.absoluteAltitude != 35 {
				t.Fatalf("degree protocol rejected or changed: %+v, %v", p, ok)
			}
		})
	}
	for _, protocol := range []string{"dvtm_AVATA2.proto", "dvtm_wm265e.proto", "dvtm_Mini4_Pro.proto", "dvtm_dji_neo.proto", "dvtm_Air3.proto", "dvtm_Air3s.proto", "dvtm_wa345e.proto", "dvtm_wm261.proto", "dvtm_wm260.proto"} {
		t.Run(protocol+" radians", func(t *testing.T) {
			p, ok := djmdPosition(djmdTestPacket(protocol, "", 3, nil, math.Pi/6, math.Pi*2/3, 35000), protocol)
			if !ok || math.Abs(p.lat-30) > 1e-9 || math.Abs(p.lon-120) > 1e-9 {
				t.Fatalf("radian protocol rejected or changed: %+v, %v", p, ok)
			}
		})
	}
	units := uint64(1)
	p, ok := djmdPosition(djmdTestPacket("unknown.proto", "", 3, &units, .5, 1, 35000), "unknown.proto")
	if !ok || p.lat != .5 || p.lon != 1 {
		t.Fatalf("explicit units on an unknown protocol were ignored: %+v, %v", p, ok)
	}
}

func TestDJMDStreamIndex(t *testing.T) {
	probe := []byte(`  Stream #0:0[0x1](und): Video: hevc, yuv420p10le, 3840x2160
  Stream #0:4[0x5](und): Data: none (dbgi / 0x69676264)
  Stream #0:7[0x8](und): Data: none (djmd / 0x646D6A64), 143 kb/s
`)
	if got := djmdStreamIndex(probe); got != "0:7" {
		t.Fatalf("djmdStreamIndex() = %q, want 0:7", got)
	}
	if got := djmdStreamIndex([]byte("Stream #0:2: Data: none (priv / 0x76697270)")); got != "" {
		t.Fatalf("non-djmd data track selected as %q", got)
	}
}

func protoFloat32Field(dst []byte, id int, value float32) []byte {
	dst = appendProtoVarint(dst, uint64(id<<3|5))
	bits := math.Float32bits(value)
	for range 4 {
		dst = append(dst, byte(bits))
		bits >>= 8
	}
	return dst
}

func TestDJMDAttitudeRelativeAltitudeAndExposure(t *testing.T) {
	u64 := func(v int64) uint64 { return uint64(v) }
	gps := protoDoubleField(nil, 2, 30.115451952414)
	gps = protoDoubleField(gps, 3, 120.132885087981)
	posMsg := protoBytesField(nil, 1, gps)
	posMsg = protoUintField(posMsg, 2, u64(-80131))

	flightAtt := protoUintField(nil, 1, u64(10))  // DroneRoll = +1.0
	flightAtt = protoUintField(flightAtt, 2, u64(39)) // DronePitch = +3.9
	flightAtt = protoUintField(flightAtt, 3, u64(-259))
	relAlt := protoFloat32Field(nil, 1, 39400.0)

	drone := protoBytesField(nil, 1, protoUintField(nil, 3, 2))
	drone = protoBytesField(drone, 3, flightAtt)
	drone = protoBytesField(drone, 4, posMsg)
	drone = protoBytesField(drone, 5, relAlt)

	gimbalAtt := protoUintField(nil, 1, u64(-455))
	gimbalAtt = protoUintField(gimbalAtt, 3, u64(-174))
	gimbal := protoBytesField(nil, 1, protoUintField(nil, 3, 3))
	gimbal = protoBytesField(gimbal, 3, gimbalAtt)

	shutterPacked := appendProtoVarint(appendProtoVarint(nil, 1), 650)
	fnumPacked := appendProtoVarint(appendProtoVarint(nil, 18), 10)
	cam := protoBytesField(nil, 9, protoFloat32Field(nil, 1, 140))
	cam = protoBytesField(cam, 10, protoBytesField(nil, 1, shutterPacked))
	cam = protoBytesField(cam, 11, protoBytesField(nil, 1, fnumPacked))
	cam = protoBytesField(cam, 23, protoFloat32Field(nil, 1, 1.0))
	cam = protoBytesField(cam, 38, protoUintField(nil, 1, 13107))

	root3 := protoBytesField(nil, 2, cam)
	root3 = protoBytesField(root3, 3, drone)
	root3 = protoBytesField(root3, 4, gimbal)
	desc := protoBytesField(nil, 1, []byte("dvtm_Mini5Pro.proto"))
	desc = protoBytesField(desc, 10, []byte("DJI Mini5Pro"))
	packet := protoBytesField(nil, 1, protoBytesField(nil, 1, desc))
	packet = protoBytesField(packet, 2, protoBytesField(nil, 2, protoBytesField(nil, 1, protoBytesField(nil, 4, []byte("DJI FC9313")))))
	packet = protoBytesField(packet, 3, root3)

	proto, model, product := djmdHeaderInfo(packet)
	if proto != "dvtm_Mini5Pro.proto" || model != "FC9313" || product != "Mini5Pro" {
		t.Fatalf("header = (%q, %q, %q)", proto, model, product)
	}
	p, ok := djmdPosition(packet, proto)
	if !ok {
		t.Fatal("djmdPosition failed")
	}
	if p.absoluteAltitude == nil || *p.absoluteAltitude != -80.131 {
		t.Fatalf("absAlt = %v", p.absoluteAltitude)
	}
	if p.relativeAltitude == nil || math.Abs(*p.relativeAltitude-39.4) > 1e-6 {
		t.Fatalf("relAlt = %v", p.relativeAltitude)
	}
	if p.flight == nil || p.flight.pitch != 3.9 || p.flight.roll != 1.0 || p.flight.yaw != -25.9 {
		t.Fatalf("flight = %+v", p.flight)
	}
	if p.gimbal == nil || p.gimbal.pitch != -45.5 || p.gimbal.roll != 0 || p.gimbal.yaw != -17.4 {
		t.Fatalf("gimbal = %+v", p.gimbal)
	}
	if p.iso != 140 || p.exposureNum != 1 || p.exposureDen != 650 || p.fNumberNum != 18 || p.fNumberDen != 10 || p.digitalZoom != 1 || p.sensorWidthUM != 13107 {
		t.Fatalf("camera fields = %+v", p)
	}
}

func TestDJMDTrackInterpolation(t *testing.T) {
	a0, a1 := -80.0, -79.0
	g0 := attitude{pitch: -45, roll: 0, yaw: 178}
	g1 := attitude{pitch: -45, roll: 0, yaw: -178}
	// Simulate 40 fps packets holding a 10 Hz GPS/gimbal update (~0.85 m in 100 ms).
	positions := []position{
		{start: 0, end: 25, lat: 30.100000, lon: 120.100000, absoluteAltitude: &a0, gimbal: &g0},
		{start: 25, end: 50, lat: 30.100000, lon: 120.100000, absoluteAltitude: &a0, gimbal: &g0},
		{start: 50, end: 75, lat: 30.100000, lon: 120.100000, absoluteAltitude: &a0, gimbal: &g0},
		{start: 75, end: 100, lat: 30.100000, lon: 120.100000, absoluteAltitude: &a0, gimbal: &g0},
		{start: 100, end: 125, lat: 30.100006, lon: 120.100006, absoluteAltitude: &a1, gimbal: &g1},
	}
	interpolateDJMDTrack(positions)
	if math.Abs(positions[2].lat-30.100003) > 1e-9 || math.Abs(positions[2].lon-120.100003) > 1e-9 {
		t.Fatalf("midpoint GPS not interpolated: %+v", positions[2])
	}
	if math.Abs(*positions[2].absoluteAltitude-(-79.5)) > 1e-9 {
		t.Fatalf("midpoint altitude = %v", *positions[2].absoluteAltitude)
	}
	// Shortest arc from +178 to -178 passes through +/-180, not 0.
	if math.Abs(math.Abs(positions[2].gimbal.yaw)-180) > 1e-6 {
		t.Fatalf("yaw wraparound broken: got %v", positions[2].gimbal.yaw)
	}
}

func TestParseDJMDTrack(t *testing.T) {
	dir := t.TempDir()
	first := djmdTestPacket("dvtm_Mini5Pro.proto", "DJI FC9313", 3, nil, 30.1, 120.2, -106831)
	second := djmdTestPacket("dvtm_Mini5Pro.proto", "DJI FC9313", 3, nil, 30.10001, 120.20001, -106500)
	rawPath, indexPath := filepath.Join(dir, "track.bin"), filepath.Join(dir, "track.framecrc")
	if err := os.WriteFile(rawPath, append(first, second...), 0600); err != nil {
		t.Fatal(err)
	}
	index := "#tb 0: 1/1000\n" +
		"0, 0, 0, 100, " + strconv.Itoa(len(first)) + ", 0x0\n" +
		"0, 100, 100, 50, " + strconv.Itoa(len(second)) + ", 0x0\n"
	if err := os.WriteFile(indexPath, []byte(index), 0600); err != nil {
		t.Fatal(err)
	}
	positions, model := parseDJMDTrack(rawPath, indexPath)
	if model != "FC9313" || len(positions) != 2 {
		t.Fatalf("model = %q, positions = %d", model, len(positions))
	}
	if positions[0].start != 0 || positions[0].end != 100 || positions[1].start != 100 || positions[1].end != 150 || positions[1].lat <= positions[0].lat {
		t.Fatalf("unexpected timed positions: %+v", positions)
	}
}

func TestDJMDMavic4HasselbladFocalLengthAndProtocols(t *testing.T) {
	// 1. Mavic 4 Pro: cam.11.1 stores 14.45 mm focal length (NOT FNumber), and
	// missing/internal camera.4 falls back to L3D-100c when focal length matches 28mm wide.
	buildMavic4Packet := func(camModel string, focalMM100 uint64) []byte {
		gps := protoDoubleField(nil, 2, 22.946839795)
		gps = protoDoubleField(gps, 3, 113.644660897)
		posMsg := protoBytesField(nil, 1, gps)
		posMsg = protoUintField(posMsg, 2, 82836)
		u64 := func(v int64) uint64 { return uint64(v) }
		drone := protoBytesField(nil, 1, protoUintField(nil, 3, 2))
		drone = protoBytesField(drone, 3, protoUintField(protoUintField(protoUintField(nil, 1, u64(-7)), 2, 102), 3, u64(-390)))
		drone = protoBytesField(drone, 4, posMsg)
		drone = protoBytesField(drone, 5, protoFloat32Field(nil, 1, 79552))
		focalPacked := appendProtoVarint(appendProtoVarint(nil, focalMM100), 100)
		cam := protoBytesField(nil, 11, protoBytesField(nil, 1, focalPacked))
		root3 := protoBytesField(nil, 2, cam)
		root3 = protoBytesField(root3, 3, drone)
		desc := protoBytesField(nil, 1, []byte("dvtm_Mavic4.proto"))
		desc = protoBytesField(desc, 10, []byte("DJI Mavic4"))
		pkt := protoBytesField(nil, 1, protoBytesField(nil, 1, desc))
		if camModel != "" {
			pkt = protoBytesField(pkt, 2, protoBytesField(nil, 2, protoBytesField(nil, 1, protoBytesField(nil, 4, []byte(camModel)))))
		}
		return protoBytesField(pkt, 3, root3)
	}

	// Explicit Hasselblad L3D-100c string in camera header
	pktExplicit := buildMavic4Packet("Hasselblad L3D-100c", 1445)
	proto, model, product := djmdHeaderInfo(pktExplicit)
	if proto != "dvtm_Mavic4.proto" || model != "L3D-100c" || product != "Mavic4" {
		t.Fatalf("explicit Mavic4 header = (%q, %q, %q)", proto, model, product)
	}
	p, ok := djmdPosition(pktExplicit, proto)
	if !ok {
		t.Fatal("djmdPosition failed for Mavic4")
	}
	if p.fNumberNum != 0 || p.fNumberDen != 0 {
		t.Fatalf("Mavic4 focal length polluted FNumber: %d/%d", p.fNumberNum, p.fNumberDen)
	}
	if p.focalNum != 1445 || p.focalDen != 100 {
		t.Fatalf("Mavic4 focal = %d/%d, want 1445/100", p.focalNum, p.focalDen)
	}
	if p.flight == nil || p.flight.roll != -0.7 || p.flight.pitch != 10.2 || p.flight.yaw != -39.0 {
		t.Fatalf("Mavic4 DroneInfo roll/pitch order wrong: %+v", p.flight)
	}

	// Fallback when camera.4 is omitted/internal on Mavic 4 Pro wide (14.45 mm) vs tele (28.00 mm)
	dir := t.TempDir()
	runTrack := func(pkt []byte) ([]position, string, string) {
		rawPath, indexPath := filepath.Join(dir, "m4.bin"), filepath.Join(dir, "m4.framecrc")
		if err := os.WriteFile(rawPath, pkt, 0600); err != nil {
			t.Fatal(err)
		}
		idx := "#tb 0: 1/1000\n0, 0, 0, 100, " + strconv.Itoa(len(pkt)) + ", 0x0\n"
		if err := os.WriteFile(indexPath, []byte(idx), 0600); err != nil {
			t.Fatal(err)
		}
		return parseDJMDTrackMeta(rawPath, indexPath)
	}
	_, mWide, _ := runTrack(buildMavic4Packet("wa341", 1445))
	if mWide != "L3D-100c" {
		t.Fatalf("Mavic4 wide fallback model = %q, want L3D-100c", mWide)
	}
	_, mTele, _ := runTrack(buildMavic4Packet("wa341", 2800))
	if mTele != "" {
		t.Fatalf("Mavic4 tele lens wrongly inferred as %q", mTele)
	}

	// 2. Avata 2 / Neo 2 field layout: cam.2=ISO, cam.4=Shutter, cam.10=FNumber
	gps := protoDoubleField(nil, 2, 30.1)
	gps = protoDoubleField(gps, 3, 120.1)
	posMsg := protoBytesField(nil, 1, gps)
	posMsg = protoUintField(posMsg, 2, 50000)
	drone := protoBytesField(nil, 4, posMsg)
	shutter := appendProtoVarint(appendProtoVarint(nil, 1), 500)
	fnum := appendProtoVarint(appendProtoVarint(nil, 28), 10)
	cam := protoBytesField(nil, 2, protoFloat32Field(nil, 1, 200))
	cam = protoBytesField(cam, 4, protoBytesField(nil, 1, shutter))
	cam = protoBytesField(cam, 10, protoBytesField(nil, 1, fnum))
	pktNeo2 := protoBytesField(nil, 3, append(protoBytesField(nil, 2, cam), protoBytesField(nil, 4, drone)...))
	pNeo, ok := djmdPosition(pktNeo2, "dvtm_NEO2.proto")
	if !ok || pNeo.iso != 200 || pNeo.exposureNum != 1 || pNeo.exposureDen != 500 || pNeo.fNumberNum != 28 || pNeo.fNumberDen != 10 {
		t.Fatalf("NEO2 camera fields = %+v, ok=%v", pNeo, ok)
	}
}
