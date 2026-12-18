// Package photoset picks the photos of one drone flight from a folder before reconstruction.
//
// Customers often add phone photos, screenshots or images forwarded through chat apps to a
// drone flight. Terra treats each extra camera as another camera to calibrate; a camera
// without EXIF can end with a negative focal length and crash DJIPicMapGen, and Jinggou's
// reconstruction drops GPS alignment when any photo lacks a position. Select keeps the
// positioned photos of the main drone camera and explains every photo it leaves out.
package photoset

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// MinPhotos is the fewest photos that reconstruction accepts.
const MinPhotos = 3

// MinSpread is the smallest horizontal extent, in metres, of the positions of a flight.
// Photos taken while hovering and turning on the spot, like task 11852 (30 photos within
// half a metre), have no baseline between them: Terra rejects every image in aerotriangulation
// (error 2012) after minutes of work. Consumer GPS drifts about a metre while hovering, and
// a reconstruction flight around even a single house moves well beyond this.
const MinSpread = 2.0

const (
	reasonNoEXIF    = "没有 EXIF，疑似截图或经聊天软件转存"
	reasonNoCamera  = "缺少相机型号，疑似经手机或聊天软件处理"
	reasonNoGPS     = "缺少 GPS 定位"
	reasonPanorama  = "全景图"
	reasonLowRes    = "分辨率远低于同相机主体照片，疑似缩略图或热成像"
	reasonNotJPEG   = "不是 JPEG 照片"
	panoramaAspect  = 1.95 // DCI 4K frames are 1.90; DJI spherical panoramas are 2:1
	lowResAreaRatio = 4    // thermal 1280×1024 next to 4032×3024 visible photos is a ratio of 9
)

// imageExts are image files that are not JPEG; they are listed as excluded instead of ignored.
var imageExts = map[string]bool{".png": true, ".bmp": true, ".tif": true, ".tiff": true, ".dng": true,
	".heic": true, ".heif": true, ".webp": true, ".gif": true}

// phoneMakes are EXIF Make values of phones and their camera apps.
var phoneMakes = []string{"apple", "samsung", "huawei", "honor", "xiaomi", "redmi", "oppo", "vivo", "oneplus",
	"realme", "meizu", "google", "motorola", "nokia", "lenovo", "zte", "nubia", "iqoo", "hmd"}

// Excluded is a photo left out of the selection.
type Excluded struct {
	Name   string `json:"name"`
	Reason string `json:"reason"`
}

// Selection lists the photos of the main drone camera, relative to Dir.
type Selection struct {
	Dir      string     `json:"-"`
	Camera   string     `json:"camera"`
	Kept     []string   `json:"kept"`
	Excluded []Excluded `json:"excluded,omitempty"`
}

// Rejected explains why a folder has no photos that can be reconstructed.
type Rejected struct {
	Message  string
	Excluded []Excluded
}

func (e *Rejected) Error() string { return e.Message }

// Choose reads every JPEG under dir and selects the flight. A *Rejected error means the folder
// cannot be reconstructed; other errors come from reading the folder.
func Choose(dir string) (Selection, error) {
	photos, others, err := scan(dir)
	if err != nil {
		return Selection{}, err
	}
	sel, err := Select(photos)
	sel.Dir = dir
	sel.Excluded = append(sel.Excluded, others...)
	slices.SortFunc(sel.Excluded, func(a, b Excluded) int { return strings.Compare(a.Name, b.Name) })
	var rejected *Rejected
	if errors.As(err, &rejected) {
		rejected.Excluded = sel.Excluded
		if len(photos) == 0 && len(others) > 0 {
			rejected.Message += fmt.Sprintf("（另有 %d 个 PNG、TIFF 等非 JPEG 图像）", len(others))
		}
	}
	return sel, err
}

func scan(dir string) (photos []Photo, others []Excluded, err error) {
	err = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if strings.HasPrefix(d.Name(), ".") && path != dir {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		name := filepath.ToSlash(rel)
		switch ext := strings.ToLower(filepath.Ext(name)); {
		case ext == ".jpg" || ext == ".jpeg" || ext == ".mpo":
			p := Inspect(path)
			p.Name = name
			photos = append(photos, p)
		case imageExts[ext]:
			others = append(others, Excluded{name, reasonNotJPEG})
		}
		return nil
	})
	return photos, others, err
}

func isPhone(make string) bool {
	make = strings.ToLower(make)
	return slices.ContainsFunc(phoneMakes, func(p string) bool { return strings.HasPrefix(make, p) })
}

// droneEvidence reports metadata that only drone cameras and Jinggou video frames write.
func droneEvidence(p Photo) bool {
	make := strings.ToLower(p.Make)
	return p.DroneXMP || strings.Contains(make, "dji") || strings.Contains(make, "hasselblad")
}

// camera names the camera group of a photo. Video frames without a model share their size.
func camera(p Photo) string {
	if p.Model != "" {
		if p.Make == "" || strings.Contains(strings.ToLower(p.Model), strings.ToLower(p.Make)) {
			return p.Model
		}
		return p.Make + " " + p.Model
	}
	return fmt.Sprintf("未标注型号（%d×%d）", p.Width, p.Height)
}

// excludedReason classifies a photo that cannot belong to any drone camera group.
func excludedReason(p Photo) string {
	switch {
	case p.Err != "":
		return "无法读取：" + p.Err
	case !p.HasEXIF && !p.DroneXMP:
		return reasonNoEXIF
	case isPhone(p.Make):
		return "非无人机相机（" + camera(p) + "）"
	case p.Model == "" && !p.DroneXMP:
		return reasonNoCamera
	}
	return ""
}

type group struct {
	name   string
	drone  bool
	photos []Photo
}

func area(p Photo) int { return p.Width * p.Height }

// Select keeps the positioned photos of the main drone camera. Cameras with drone metadata are
// preferred; an unrecognised camera that is not a phone, such as an Autel EVO, is used only when
// no drone camera has positioned photos.
func Select(photos []Photo) (Selection, error) {
	var sel Selection
	exclude := func(p Photo, reason string) { sel.Excluded = append(sel.Excluded, Excluded{p.Name, reason}) }
	groups := map[string]*group{}
	var unpositioned []Photo
	drones := 0
	for _, p := range photos {
		if reason := excludedReason(p); reason != "" {
			exclude(p, reason)
			continue
		}
		drones++
		if !p.GPS {
			unpositioned = append(unpositioned, p)
			continue
		}
		name := camera(p)
		g := groups[name]
		if g == nil {
			g = &group{name: name}
			groups[name] = g
		}
		g.drone = g.drone || droneEvidence(p)
		g.photos = append(g.photos, p)
	}
	for _, p := range unpositioned {
		exclude(p, reasonNoGPS)
	}
	var main *group
	var spread float64
	for _, g := range groups {
		if main == nil || better(g, main) {
			main = g
		}
	}
	if main != nil {
		sel.Camera = main.name
		for _, g := range groups {
			if g != main {
				for _, p := range g.photos {
					exclude(p, "不是本批主体相机（"+g.name+"）")
				}
			}
		}
		ref := referenceSize(main.photos)
		var kept []Photo
		for _, p := range main.photos {
			long, short := max(p.Width, p.Height), min(p.Width, p.Height)
			switch {
			case float64(long) > panoramaAspect*float64(short):
				exclude(p, reasonPanorama)
			case area(p)*lowResAreaRatio < ref:
				exclude(p, reasonLowRes)
			default:
				sel.Kept = append(sel.Kept, p.Name)
				kept = append(kept, p)
			}
		}
		spread = horizontalSpread(kept)
	}
	slices.Sort(sel.Kept)
	slices.SortFunc(sel.Excluded, func(a, b Excluded) int { return strings.Compare(a.Name, b.Name) })
	switch {
	case len(photos) == 0:
		return sel, &Rejected{Message: "照片目录中没有 JPEG 照片"}
	case drones == 0:
		return sel, &Rejected{Message: fmt.Sprintf("目录中没有无人机原图：%d 张照片均不可用（%s）。请上传无人机拍摄的原始照片", len(photos), Summary(sel.Excluded))}
	case main == nil:
		return sel, &Rejected{Message: fmt.Sprintf("%d 张无人机照片都缺少 GPS 定位，建模结果没有地理坐标。请上传带定位信息的原图", len(unpositioned))}
	case len(sel.Kept) < MinPhotos:
		return sel, &Rejected{Message: fmt.Sprintf("同一批可建模的无人机照片只有 %d 张（%s），至少需要 %d 张。已排除：%s", len(sel.Kept), sel.Camera, MinPhotos, Summary(sel.Excluded))}
	case spread < MinSpread:
		return sel, &Rejected{Message: fmt.Sprintf("%d 张照片的拍摄位置都在 %.1f 米范围内，是无人机悬停原地转向拍摄的。照片之间没有位移，无法重建三维模型。请绕拍摄对象飞行或按航线重新拍摄", len(sel.Kept), spread)}
	}
	return sel, nil
}

// horizontalSpread is the diagonal, in metres, of the box around the photo positions on a local
// equirectangular plane, which is accurate over the extent of one flight.
func horizontalSpread(photos []Photo) float64 {
	if len(photos) == 0 {
		return 0
	}
	minLat, maxLat, minLon, maxLon := photos[0].Lat, photos[0].Lat, photos[0].Lon, photos[0].Lon
	for _, p := range photos[1:] {
		minLat, maxLat = min(minLat, p.Lat), max(maxLat, p.Lat)
		minLon, maxLon = min(minLon, p.Lon), max(maxLon, p.Lon)
	}
	const metresPerDegree = 111_320.0
	north := (maxLat - minLat) * metresPerDegree
	east := (maxLon - minLon) * metresPerDegree * math.Cos((minLat+maxLat)/2*math.Pi/180)
	return math.Hypot(north, east)
}

// better orders camera groups: drone metadata first, then more photos, then larger photos.
func better(a, b *group) bool {
	if a.drone != b.drone {
		return a.drone
	}
	if c := cmp.Compare(len(a.photos), len(b.photos)); c != 0 {
		return c > 0
	}
	if c := cmp.Compare(referenceSize(a.photos), referenceSize(b.photos)); c != 0 {
		return c > 0
	}
	return a.name < b.name
}

// referenceSize is the pixel area of the most common photo size, preferring the larger on a tie.
func referenceSize(photos []Photo) int {
	counts := map[[2]int]int{}
	best, bestCount := 0, 0
	for _, p := range photos {
		k := [2]int{p.Width, p.Height}
		counts[k]++
		if n := counts[k]; n > bestCount || (n == bestCount && area(p) > best) {
			best, bestCount = area(p), n
		}
	}
	return best
}

// Summary counts excluded photos by reason, most common first.
func Summary(excluded []Excluded) string {
	counts := map[string]int{}
	var order []string
	for _, e := range excluded {
		if counts[e.Reason] == 0 {
			order = append(order, e.Reason)
		}
		counts[e.Reason]++
	}
	slices.SortStableFunc(order, func(a, b string) int { return cmp.Compare(counts[b], counts[a]) })
	parts := make([]string, len(order))
	for i, r := range order {
		parts[i] = fmt.Sprintf("%d 张%s", counts[r], r)
	}
	return strings.Join(parts, "；")
}

// Link makes dir contain exactly the kept photos under their relative names. It hard-links
// each photo and copies it when the file system cannot link, so the originals stay untouched.
// Repeating it for the same selection leaves an existing directory as it is.
func (s Selection) Link(dir string) error {
	keep := map[string]bool{}
	for _, name := range s.Kept {
		keep[filepath.FromSlash(name)] = true
		dst := filepath.Join(dir, filepath.FromSlash(name))
		if _, err := os.Lstat(dst); err == nil {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return err
		}
		src := filepath.Join(s.Dir, filepath.FromSlash(name))
		if err := os.Link(src, dst); err != nil {
			if err := copyFile(src, dst); err != nil {
				return fmt.Errorf("准备照片 %s 失败：%w", name, err)
			}
		}
	}
	return filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(dir, path)
		if err == nil && !keep[rel] {
			err = os.Remove(path)
		}
		return err
	})
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".part"
	out, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err = io.Copy(out, in); err == nil {
		err = out.Close()
	} else {
		out.Close()
	}
	if err == nil {
		err = os.Rename(tmp, dst)
	}
	if err != nil {
		os.Remove(tmp)
	}
	return err
}
