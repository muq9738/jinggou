package photoset

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/muq9738/jinggou/app/internal/photoset/photofixture"
)

type shot = photofixture.Shot

var (
	miniFlight = photofixture.Drone
	honor      = photofixture.Phone
	phoneNoCam = photofixture.PhoneNoCamera
	screenshot = photofixture.Screenshot
	frame      = photofixture.VideoFrame
)

func writePhotos(t *testing.T, dir string, files map[string]shot) { photofixture.Write(t, dir, files) }

func TestInspect(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct {
		name string
		data []byte
		want Photo
	}{
		{"drone", shot{W: 4000, H: 2250, Make: "DJI", Model: "FC7703", Focal: 4.49, Lat: 23.5, Lon: 116.3, XMP: true}.JPEG(),
			Photo{Width: 4000, Height: 2250, HasEXIF: true, Make: "DJI", Model: "FC7703", FocalLength: 4.49, GPS: true, Lat: 23.5, Lon: 116.3, DroneXMP: true}},
		{"southern and western hemispheres", southWest(shot{W: 10, H: 10, Make: "DJI", Model: "M3T", Lat: 33.9, Lon: 70.6}.JPEG()),
			Photo{Width: 10, Height: 10, HasEXIF: true, Make: "DJI", Model: "M3T", GPS: true, Lat: -33.9, Lon: -70.6}},
		{"screenshot", screenshot.JPEG(), Photo{Width: 1080, Height: 1920}},
		{"position at 0,0", shot{W: 10, H: 10, Make: "DJI", Model: "M3E", Lon: 0.0000001}.JPEG(),
			Photo{Width: 10, Height: 10, HasEXIF: true, Make: "DJI", Model: "M3E"}},
		{"not a JPEG", []byte("\x89PNG\r\n"), Photo{Err: errNotJPEG.Error()}},
		{"truncated", miniFlight.JPEG()[:40], Photo{HasEXIF: false, Err: "缺少图像尺寸，文件可能已损坏"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(dir, tc.name+".jpg")
			if err := os.WriteFile(path, tc.data, 0o644); err != nil {
				t.Fatal(err)
			}
			got := Inspect(path)
			round := func(v float64) float64 { return math.Round(v*1e6) / 1e6 }
			got.FocalLength, got.Lat, got.Lon = round(got.FocalLength), round(got.Lat), round(got.Lon)
			if tc.name == "truncated" {
				got.HasEXIF, got.Make, got.Model = false, "", ""
			}
			if got != tc.want {
				t.Fatalf("got %+v, want %+v", got, tc.want)
			}
		})
	}
}

// southWest rewrites the N and E references written by photofixture.
func southWest(jpeg []byte) []byte {
	jpeg = bytes.Replace(jpeg, []byte("N\x00"), []byte("S\x00"), 1)
	return bytes.Replace(jpeg, []byte("E\x00"), []byte("W\x00"), 1)
}

// Task 11852: a DJI Mini 2 (FC7303) hovered 27 m up and turned through a full circle in 45 s.
// The 30 positions below are the EXIF values of DJI_0843…DJI_0872, all within half a metre.
func TestChooseTask11852Hover(t *testing.T) {
	offsets := [][2]float64{ // metres east, north of DJI_0843
		{0, 0}, {-.16, -.05}, {-.11, -.02}, {-.03, -.06}, {.09, -.03}, {.04, -.06}, {.04, -.10}, {-.08, -.12}, {-.03, -.14}, {-.01, -.12},
		{.05, -.13}, {0, -.12}, {-.01, -.13}, {-.14, -.13}, {-.11, -.06}, {.01, .06}, {-.05, .14}, {-.01, .12}, {-.06, .21}, {-.07, .14},
		{-.18, .02}, {-.18, -.02}, {-.21, -.02}, {-.21, -.06}, {-.21, .01}, {.07, .17}, {-.02, .21}, {-.09, .06}, {-.09, .01}, {-.10, .06},
	}
	const lat0, lon0 = 21.44844125, 110.74434969
	dir := t.TempDir()
	for i, o := range offsets {
		s := shot{W: 4000, H: 2250, Make: "DJI", Model: "FC7303", Focal: 4.49, XMP: true,
			Lat: lat0 + o[1]/110_540, Lon: lon0 + o[0]/(111_320*math.Cos(lat0*math.Pi/180))}
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("DJI_%04d.JPG", 843+i)), s.JPEG(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	sel, err := Choose(dir)
	var rejected *Rejected
	if !errors.As(err, &rejected) {
		t.Fatalf("error %v, want a rejection", err)
	}
	want := "30 张照片的拍摄位置都在 0.5 米范围内，是无人机悬停原地转向拍摄的。照片之间没有位移，无法重建三维模型。请绕拍摄对象飞行或按航线重新拍摄"
	if err.Error() != want || sel.Camera != "DJI FC7303" || len(sel.Kept) != 30 {
		t.Fatalf("error %q camera %q kept %d", err, sel.Camera, len(sel.Kept))
	}
}

// The folder of tasks 11803 and 11817: a DJI Mini 4K flight with phone photos and screenshots.
func TestChooseTask11803(t *testing.T) {
	dir := t.TempDir()
	files := map[string]shot{
		"2026_12_17_16_51_06.jpg":    screenshot,
		"2026_12_17_16_51_09.jpg":    screenshot,
		"IMG_20261217_163456.jpg":    honor,
		"IMG_20261217_163310919.jpg": phoneNoCam,
		"IMG_20261217_163509921.jpg": phoneNoCam,
		"notes.txt":                  {}, // ignored, not an image
		".hidden/DJI_0001.JPG":       miniFlight,
	}
	for i := range 28 {
		files[fmt.Sprintf("dji_fly_20261217_1643%02d_photo_optimized.jpg", i)] = miniFlight
	}
	writePhotos(t, dir, files)
	if err := os.WriteFile(filepath.Join(dir, "pano.png"), []byte("png"), 0o644); err != nil {
		t.Fatal(err)
	}
	sel, err := Choose(dir)
	if err != nil {
		t.Fatal(err)
	}
	if sel.Camera != "DJI FC7703" || len(sel.Kept) != 28 || !strings.HasPrefix(sel.Kept[0], "dji_fly_") {
		t.Fatalf("selection %+v", sel)
	}
	want := "2 张没有 EXIF，疑似截图或经聊天软件转存；2 张缺少相机型号，疑似经手机或聊天软件处理；1 张非无人机相机（HONOR MAG-AN00）；1 张不是 JPEG 照片"
	if got := Summary(sel.Excluded); got != want {
		t.Fatalf("summary %q", got)
	}
}

func TestSelect(t *testing.T) {
	hover := false // photos lie along a flight line unless hover is set
	photos := func(groups ...any) []Photo {
		var out []Photo
		for i := 0; i < len(groups); i += 2 {
			s, n := groups[i].(shot), groups[i+1].(int)
			for j := range n {
				if !hover {
					s = s.At(len(out))
				}
				p := Photo{Name: fmt.Sprintf("%02d-%03d.jpg", i, j), Width: s.W, Height: s.H, HasEXIF: !s.NoEXIF,
					Make: s.Make, Model: s.Model, FocalLength: s.Focal, GPS: s.Lat != 0 || s.Lon != 0, Lat: s.Lat, Lon: s.Lon, DroneXMP: s.XMP}
				out = append(out, p)
			}
		}
		return out
	}
	hovering := func(s shot, n int) []Photo {
		hover = true
		defer func() { hover = false }()
		return photos(s, n)
	}
	// spread hovers three photos and moves the last one metres north.
	spread := func(metres float64) []Photo {
		out := hovering(miniFlight, 3)
		out[2].Lat += metres / 111_320
		return out
	}
	autel := shot{W: 5472, H: 3648, Make: "Camera", Model: "XL705", Focal: 10.57, Lat: 30, Lon: 120}
	m4tVisible := shot{W: 4032, H: 3024, Make: "DJI", Model: "M4T", Lat: 30, Lon: 120, XMP: true}
	m4tThermal := shot{W: 1280, H: 1024, Make: "DJI", Model: "M4T", Lat: 30, Lon: 120, XMP: true}
	pano := shot{W: 12000, H: 6000, Make: "DJI", Model: "FC8482", Lat: 30, Lon: 120, XMP: true}
	mini4 := shot{W: 4032, H: 2268, Make: "DJI", Model: "FC8482", Lat: 30, Lon: 120, XMP: true}
	mini4Tall := shot{W: 4032, H: 3024, Make: "DJI", Model: "FC8482", Lat: 30, Lon: 120, XMP: true}
	noFix := miniFlight
	noFix.Lat, noFix.Lon = 0, 0
	for _, tc := range []struct {
		name     string
		photos   []Photo
		camera   string
		kept     int
		summary  string
		rejected string
	}{
		{"video frames without a camera model", photos(frame, 84), "未标注型号（3840×2160）", 84, "", ""},
		{"Autel camera is accepted alone", photos(autel, 40, honor, 2), "Camera XL705", 40, "2 张非无人机相机（HONOR MAG-AN00）", ""},
		{"drone metadata wins over a larger unknown camera", photos(autel, 40, miniFlight, 20), "DJI FC7703", 20, "40 张不是本批主体相机（Camera XL705）", ""},
		{"thermal photos of an M4T", photos(m4tThermal, 37, m4tVisible, 37), "DJI M4T", 37, "37 张分辨率远低于同相机主体照片，疑似缩略图或热成像", ""},
		{"panorama and two aspect ratios of one camera", photos(mini4, 55, mini4Tall, 35, pano, 1), "DJI FC8482", 90, "1 张全景图", ""},
		{"photos taken before GPS fixed", photos(miniFlight, 20, noFix, 2), "DJI FC7703", 20, "2 张缺少 GPS 定位", ""},
		{"screenshots only", photos(screenshot, 18), "", 0, "", "目录中没有无人机原图：18 张照片均不可用（18 张没有 EXIF，疑似截图或经聊天软件转存）。请上传无人机拍摄的原始照片"},
		{"phones only", photos(honor, 12, phoneNoCam, 3), "", 0, "", "目录中没有无人机原图：15 张照片均不可用（12 张非无人机相机（HONOR MAG-AN00）；3 张缺少相机型号，疑似经手机或聊天软件处理）。请上传无人机拍摄的原始照片"},
		{"drone photos without positions", photos(noFix, 9), "", 0, "", "9 张无人机照片都缺少 GPS 定位，建模结果没有地理坐标。请上传带定位信息的原图"},
		{"too few photos", photos(miniFlight, 2, screenshot, 30), "DJI FC7703", 2, "", "同一批可建模的无人机照片只有 2 张（DJI FC7703），至少需要 3 张。已排除：30 张没有 EXIF，疑似截图或经聊天软件转存"},
		{"empty", nil, "", 0, "", "照片目录中没有 JPEG 照片"},
		{"hovering on the spot", hovering(miniFlight, 30), "DJI FC7703", 30, "",
			"30 张照片的拍摄位置都在 0.0 米范围内，是无人机悬停原地转向拍摄的。照片之间没有位移，无法重建三维模型。请绕拍摄对象飞行或按航线重新拍摄"},
		{"hovering photos of another camera do not count", append(photos(miniFlight, 3), hovering(honor, 5)...), "DJI FC7703", 3,
			"5 张非无人机相机（HONOR MAG-AN00）", ""},
		{"spread just over the limit", spread(2.1), "DJI FC7703", 3, "", ""},
		{"spread just under the limit", spread(1.9), "DJI FC7703", 3, "",
			"3 张照片的拍摄位置都在 1.9 米范围内，是无人机悬停原地转向拍摄的。照片之间没有位移，无法重建三维模型。请绕拍摄对象飞行或按航线重新拍摄"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sel, err := Select(tc.photos)
			var rejected *Rejected
			if tc.rejected != "" {
				if !errors.As(err, &rejected) || err.Error() != tc.rejected {
					t.Fatalf("error %v, want %q", err, tc.rejected)
				}
			} else if err != nil {
				t.Fatal(err)
			}
			if sel.Camera != tc.camera || len(sel.Kept) != tc.kept || (tc.rejected == "" && Summary(sel.Excluded) != tc.summary) {
				t.Fatalf("camera %q kept %d excluded %q", sel.Camera, len(sel.Kept), Summary(sel.Excluded))
			}
			if len(sel.Kept)+len(sel.Excluded) != len(tc.photos) {
				t.Fatalf("%d kept + %d excluded != %d photos", len(sel.Kept), len(sel.Excluded), len(tc.photos))
			}
		})
	}
}

func TestLinkMirrorsSelection(t *testing.T) {
	src, dst := t.TempDir(), filepath.Join(t.TempDir(), "selected")
	writePhotos(t, src, map[string]shot{"a/DJI_0001.JPG": miniFlight, "DJI_0002.JPG": miniFlight, "DJI_0003.JPG": miniFlight, "shot.jpg": screenshot})
	sel, err := Choose(src)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 { // repeating is a no-op
		if err := sel.Link(dst); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dst, "stale.jpg"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := sel.Link(dst); err != nil {
		t.Fatal(err)
	}
	var got []string
	_ = filepath.WalkDir(dst, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			rel, _ := filepath.Rel(dst, path)
			got = append(got, filepath.ToSlash(rel))
		}
		return err
	})
	slices.Sort(got)
	if !slices.Equal(got, []string{"DJI_0002.JPG", "DJI_0003.JPG", "a/DJI_0001.JPG"}) {
		t.Fatalf("linked %v", got)
	}
	a, _ := os.Stat(filepath.Join(src, "a", "DJI_0001.JPG"))
	b, _ := os.Stat(filepath.Join(dst, "a", "DJI_0001.JPG"))
	if !os.SameFile(a, b) {
		t.Fatal("photos must be hard links of the originals")
	}
	if err := os.RemoveAll(dst); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(src, "a", "DJI_0001.JPG")); err != nil {
		t.Fatal("removing the selection must keep the originals")
	}
}
