package videoframes

import (
	"bytes"
	"testing"
	"time"
)

func TestFullDJIFrameMetadata(t *testing.T) {
	absAlt := -84.132
	relAlt := 35.4
	p := position{
		lat:              30.11549739,
		lon:              120.13283282,
		absoluteAltitude: &absAlt,
		relativeAltitude: &relAlt,
		flight:           &attitude{pitch: 3.9, roll: 1.0, yaw: 2.7},
		gimbal:           &attitude{pitch: -45.5, roll: 0.0, yaw: -17.4},
		iso:              140,
		exposureNum:      1,
		exposureDen:      80,
		fNumberNum:       18,
		fNumberDen:       10,
		digitalZoom:      1.0,
	}
	meta := videoMeta{
		model:       "FC9313",
		productName: "Mini5Pro",
		createdAt:   time.Date(2026, 12, 11, 7, 33, 17, 0, time.UTC),
	}
	data := frameMetadata(meta, &p, 3840, 2160, 2500)
	tiff := data[10:]
	findTag := func(offset uint32, want uint16) []byte {
		count := int(le.Uint16(tiff[offset:]))
		var prev uint16
		for i := range count {
			pos := int(offset) + 2 + 12*i
			tag := le.Uint16(tiff[pos:])
			if i > 0 && tag <= prev {
				t.Fatalf("IFD tags out of ascending order: %d after %d", tag, prev)
			}
			prev = tag
			if tag == want {
				return tiff[pos+8 : pos+12]
			}
		}
		return nil
	}
	ifd0 := le.Uint32(tiff[4:])
	exifOff := le.Uint32(findTag(ifd0, 34665))
	if cs := findTag(exifOff, 40961); cs == nil || le.Uint16(cs) != 1 {
		t.Fatalf("ColorSpace = %v, want sRGB (1)", cs)
	}
	if f35 := findTag(exifOff, 41989); f35 == nil || le.Uint16(f35) != 24 {
		t.Fatalf("FocalLengthIn35mmFormat = %v, want 24", f35)
	}
	if findTag(exifOff, 36867) == nil || findTag(exifOff, 33434) == nil || findTag(exifOff, 33437) == nil || findTag(exifOff, 34855) == nil {
		t.Fatal("missing DateTimeOriginal / exposure EXIF tags")
	}
	for _, want := range []string{
		`rdf:about="DJI Meta Data"`,
		`tiff:Make="DJI"`,
		`tiff:Model="FC9313"`,
		`drone-dji:ProductName="Mini5Pro"`,
		`drone-dji:GpsStatus="Normal"`,
		`drone-dji:AltitudeType="GpsFusionAlt"`,
		`drone-dji:AbsoluteAltitude="-84.132"`,
		`drone-dji:RelativeAltitude="+35.400"`,
		`drone-dji:GimbalPitchDegree="-45.50"`,
		`drone-dji:GimbalRollDegree="+0.00"`,
		`drone-dji:GimbalYawDegree="-17.40"`,
		`drone-dji:FlightPitchDegree="+3.90"`,
		`drone-dji:FlightRollDegree="+1.00"`,
		`drone-dji:FlightYawDegree="+2.70"`,
	} {
		if !bytes.Contains(data, []byte(want)) {
			t.Errorf("missing XMP attribute %s", want)
		}
	}
}

func TestMavic4HasselbladMetadata(t *testing.T) {
	absAlt := 82.836
	relAlt := 79.552
	p := position{
		lat:              22.946839795,
		lon:              113.644660897,
		absoluteAltitude: &absAlt,
		relativeAltitude: &relAlt,
		focalNum:         1445,
		focalDen:         100,
	}
	meta := videoMeta{
		model:       "L3D-100c",
		productName: "Mavic4",
		createdAt:   time.Date(2026, 12, 11, 4, 7, 2, 0, time.UTC),
	}
	data := frameMetadata(meta, &p, 3840, 2160, 450)
	tiff := data[10:]
	findTag := func(offset uint32, want uint16) []byte {
		count := int(le.Uint16(tiff[offset:]))
		for i := range count {
			pos := int(offset) + 2 + 12*i
			if le.Uint16(tiff[pos:]) == want {
				return tiff[pos+8 : pos+12]
			}
		}
		return nil
	}
	ifd0 := le.Uint32(tiff[4:])
	exifOff := le.Uint32(findTag(ifd0, 34665))
	if fnum := findTag(exifOff, 33437); fnum != nil {
		t.Fatalf("unexpected FNumber tag written when aperture absent")
	}
	flPtr := findTag(exifOff, 37386)
	if flPtr == nil {
		t.Fatal("missing EXIF FocalLength")
	}
	fl := tiff[le.Uint32(flPtr):]
	if le.Uint32(fl) != 1445 || le.Uint32(fl[4:]) != 100 {
		t.Fatalf("FocalLength = %d/%d, want 1445/100", le.Uint32(fl), le.Uint32(fl[4:]))
	}
	if f35 := findTag(exifOff, 41989); f35 == nil || le.Uint16(f35) != 28 {
		t.Fatalf("FocalLengthIn35mmFormat = %v, want 28", f35)
	}
	for _, want := range []string{
		`tiff:Make="Hasselblad"`,
		`tiff:Model="L3D-100c"`,
		`drone-dji:ProductName="Mavic4"`,
	} {
		if !bytes.Contains(data, []byte(want)) {
			t.Errorf("missing XMP attribute %s", want)
		}
	}
}

func TestFrameAltitudeMetadata(t *testing.T) {
	for _, tc := range []struct {
		name, telemetry, relative, absolute string
		millimetres                         uint32
		below                               bool
	}{
		{name: "relative only", telemetry: "GPS (120.0037, 30.2402, 21), H 34.50m", relative: "+34.500", millimetres: 34500},
		{name: "below takeoff", telemetry: "[latitude: 30.2 longitude: 120.0 rel_alt: -2.25]", relative: "-2.250", millimetres: 2250, below: true},
		{name: "at takeoff", telemetry: "GPS (120.0, 30.2, 21), H 0m", relative: "+0.000"},
		{name: "both references", telemetry: "[latitude: 30.2] [longitude: 120.0] [rel_alt: 35.0 abs_alt: -63.335]", relative: "+35.000", absolute: "-63.335", millimetres: 63335, below: true},
		{name: "sea level overrides relative", telemetry: "[latitude: 30.2 longitude: 120.0 rel_alt: 10 abs_alt: 0]", relative: "+10.000", absolute: "+0.000"},
		{name: "horizontal only", telemetry: "GPS (120.0, 30.2, 21)"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cues := parseCues("1\n00:00:00,000 --> 00:00:01,000\n" + tc.telemetry)
			if len(cues) != 1 {
				t.Fatalf("got %d positions", len(cues))
			}
			data := metadata("FC7303", &cues[0], 3840, 2160, 0)
			tiff := data[10:] // APP1 marker and length, then Exif\0\0
			entry := func(offset uint32, tag uint16) []byte {
				count := int(le.Uint16(tiff[offset:]))
				for i := range count {
					pos := int(offset) + 2 + 12*i
					if le.Uint16(tiff[pos:]) == tag {
						return tiff[pos+8 : pos+12]
					}
				}
				return nil
			}
			ptr := entry(le.Uint32(tiff[4:]), 34853)
			if ptr == nil {
				t.Fatal("missing GPS IFD")
			}
			gps := le.Uint32(ptr)
			if entry(gps, 2) == nil || entry(gps, 4) == nil {
				t.Fatal("missing horizontal coordinates")
			}
			ref, value := entry(gps, 5), entry(gps, 6)
			if tc.absolute == "" && tc.relative == "" {
				if ref != nil || value != nil {
					t.Fatal("wrote EXIF GPSAltitude without a telemetry height")
				}
			} else {
				if ref == nil || value == nil || (ref[0] == 1) != tc.below {
					t.Fatal("incorrect GPS altitude reference")
				}
				r := tiff[le.Uint32(value):]
				if le.Uint32(r) != tc.millimetres || le.Uint32(r[4:]) != 1000 {
					t.Fatal("incorrect GPS altitude")
				}
			}
			for tag, want := range map[string]string{"RelativeAltitude": tc.relative, "AbsoluteAltitude": tc.absolute} {
				field := "drone-dji:" + tag + "=\""
				if bytes.Contains(data, []byte(field)) != (want != "") || want != "" && !bytes.Contains(data, []byte(field+want+"\"")) {
					t.Errorf("incorrect XMP %s, want %q", tag, want)
				}
			}
		})
	}
}
