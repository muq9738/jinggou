package api

import (
	"bytes"
	"container/list"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	"image/jpeg"
	_ "image/png"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/muq9738/jinggou/app/internal/photoset"
	"github.com/muq9738/jinggou/app/internal/videoframes"
)

var photoExts = map[string]bool{
	".jpg":  true,
	".jpeg": true,
	".png":  true,
	".tif":  true,
	".tiff": true,
	".dng":  true,
}

func isLoopbackRemote(r *http.Request) bool {
	peer, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		// Allow raw IP in unit tests that bypass net.Listener formatting.
		if ip := net.ParseIP(strings.TrimSpace(r.RemoteAddr)); ip != nil {
			return ip.IsLoopback()
		}
		return false
	}
	ip := net.ParseIP(peer)
	return ip != nil && ip.IsLoopback()
}

type fsRoot struct {
	Name string `json:"name"`
	Path string `json:"path"`
}

type fsEntry struct {
	Name  string `json:"name"`
	Path  string `json:"path"`
	IsDir bool   `json:"isDir"`
	Size  int64  `json:"size"`
	Ext   string `json:"ext,omitempty"`
}

type preflightResponse struct {
	Path           string   `json:"path"`
	Kind           string   `json:"kind"` // dir | video | file
	PhotoCount     int      `json:"photoCount,omitempty"`
	OSGBCount      int      `json:"osgbCount,omitempty"`
	TotalBytes     int64    `json:"totalBytes"`
	SamplePaths    []string `json:"samplePaths,omitempty"`
	SampledCount   int      `json:"sampledCount,omitempty"`
	GPSSampled     int      `json:"gpsSampled,omitempty"`
	GPSCount       int      `json:"gpsCount,omitempty"`
	GPSSampleLimit int      `json:"gpsSampleLimit,omitempty"`
	GPSRatio       float64  `json:"gpsRatio,omitempty"`
	DroneXMP       bool     `json:"droneXmp,omitempty"`
	Cameras        []string `json:"cameras,omitempty"`
	Width          int      `json:"width,omitempty"`
	Height         int      `json:"height,omitempty"`
	PreviewData    string   `json:"previewData,omitempty"`
	Warnings       []string `json:"warnings,omitempty"`
	FileCount      int      `json:"fileCount,omitempty"`
	Truncated      bool     `json:"truncated,omitempty"`
	MaxFiles       int      `json:"maxFiles,omitempty"`
	HasMetadata    bool     `json:"hasMetadata,omitempty"`
}

var (
	preflightMaxFiles      = 10000
	preflightMaxGPSSamples = 50
)

type thumbEntry struct {
	key     string
	modTime int64
	size    int64
	data    []byte
}

type thumbCache struct {
	mu    sync.Mutex
	max   int
	items map[string]*list.Element
	order *list.List
}

var globalThumbCache = &thumbCache{
	max:   64,
	items: make(map[string]*list.Element),
	order: list.New(),
}

func (c *thumbCache) get(key string, modTime, size int64) ([]byte, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		entry := el.Value.(*thumbEntry)
		if entry.modTime == modTime && entry.size == size {
			c.order.MoveToFront(el)
			return entry.data, true
		}
		c.order.Remove(el)
		delete(c.items, key)
	}
	return nil, false
}

func (c *thumbCache) put(key string, modTime, size int64, data []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.order.MoveToFront(el)
		entry := el.Value.(*thumbEntry)
		entry.modTime = modTime
		entry.size = size
		entry.data = data
		return
	}
	el := c.order.PushFront(&thumbEntry{key: key, modTime: modTime, size: size, data: data})
	c.items[key] = el
	for c.order.Len() > c.max {
		last := c.order.Back()
		if last == nil {
			break
		}
		c.order.Remove(last)
		delete(c.items, last.Value.(*thumbEntry).key)
	}
}

func (s *Server) fsbrowseRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/fs/roots", s.handleFSRoots)
	mux.HandleFunc("POST /api/fs/list", s.handleFSList)
	mux.HandleFunc("POST /api/inputs/preflight", s.handleInputPreflight)
	mux.HandleFunc("GET /api/inputs/thumb", s.handleInputThumb)
}

func (s *Server) handleFSRoots(w http.ResponseWriter, r *http.Request) {
	if !isLoopbackRemote(r) {
		writeKeyedError(w, http.StatusForbidden, "be.fs.loopbackOnly", "Local filesystem browsing is only available from localhost.")
		return
	}
	var roots []fsRoot
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		roots = append(roots, fsRoot{Name: "Home", Path: home})
		for _, sub := range []string{"Desktop", "Documents", "Downloads"} {
			p := filepath.Join(home, sub)
			if st, err := os.Stat(p); err == nil && st.IsDir() {
				roots = append(roots, fsRoot{Name: sub, Path: p})
			}
		}
	}
	switch runtime.GOOS {
	case "darwin":
		if entries, err := os.ReadDir("/Volumes"); err == nil {
			for _, e := range entries {
				if e.IsDir() || e.Type()&os.ModeSymlink != 0 {
					roots = append(roots, fsRoot{Name: e.Name(), Path: filepath.Join("/Volumes", e.Name())})
				}
			}
		}
	case "linux":
		roots = append(roots, fsRoot{Name: "/", Path: "/"})
		for _, base := range []string{"/media", "/mnt"} {
			if st, err := os.Stat(base); err == nil && st.IsDir() {
				roots = append(roots, fsRoot{Name: base, Path: base})
			}
		}
	case "windows":
		for ch := 'A'; ch <= 'Z'; ch++ {
			drv := string(ch) + `:\`
			if st, err := os.Stat(drv); err == nil && st.IsDir() {
				roots = append(roots, fsRoot{Name: string(ch) + ":", Path: drv})
			}
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"roots": roots})
}

func (s *Server) handleFSList(w http.ResponseWriter, r *http.Request) {
	if !isLoopbackRemote(r) {
		writeKeyedError(w, http.StatusForbidden, "be.fs.loopbackOnly", "Local filesystem browsing is only available from localhost.")
		return
	}
	var req struct {
		Path   string   `json:"path"`
		Filter string   `json:"filter"` // dir | photos | ""
		Exts   []string `json:"exts"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil {
		writeKeyedError(w, http.StatusBadRequest, "be.fs.invalidRequest", "请求格式无效")
		return
	}
	target := strings.TrimSpace(req.Path)
	if target == "" {
		if home, err := os.UserHomeDir(); err == nil {
			target = home
		}
	}
	clean := filepath.Clean(target)
	if !filepath.IsAbs(clean) {
		writeKeyedError(w, http.StatusBadRequest, "be.fs.absRequired", "路径必须是绝对路径")
		return
	}
	dirEntries, err := os.ReadDir(clean)
	if err != nil {
		writeKeyedErrorArgs(w, http.StatusBadRequest, "be.fs.readDirFailed", "无法读取目录："+err.Error(), map[string]string{"err": err.Error()})
		return
	}
	allowedExts := make(map[string]bool)
	for _, raw := range req.Exts {
		e := strings.ToLower(strings.TrimSpace(raw))
		if e == "" {
			continue
		}
		if !strings.HasPrefix(e, ".") {
			e = "." + e
		}
		allowedExts[e] = true
	}

	entries := make([]fsEntry, 0, len(dirEntries))
	for _, de := range dirEntries {
		name := de.Name()
		if strings.HasPrefix(name, ".") {
			continue
		}
		full := filepath.Join(clean, name)
		isDir := de.IsDir()
		var size int64
		if info, err := de.Info(); err == nil {
			size = info.Size()
			if !isDir && info.Mode()&os.ModeSymlink != 0 {
				if targetInfo, terr := os.Stat(full); terr == nil {
					isDir = targetInfo.IsDir()
					size = targetInfo.Size()
				}
			}
		}
		ext := strings.ToLower(filepath.Ext(name))
		if !isDir {
			if req.Filter == "dir" {
				continue
			}
			if req.Filter == "photos" && !photoExts[ext] {
				continue
			}
			if len(allowedExts) > 0 && !allowedExts[ext] {
				continue
			}
		}
		entries = append(entries, fsEntry{
			Name:  name,
			Path:  full,
			IsDir: isDir,
			Size:  size,
			Ext:   ext,
		})
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].IsDir != entries[j].IsDir {
			return entries[i].IsDir
		}
		return strings.ToLower(entries[i].Name) < strings.ToLower(entries[j].Name)
	})
	parent := filepath.Dir(clean)
	if parent == clean {
		parent = ""
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"path":    clean,
		"parent":  parent,
		"entries": entries,
	})
}

func (s *Server) handleInputPreflight(w http.ResponseWriter, r *http.Request) {
	if !isLoopbackRemote(r) {
		writeKeyedError(w, http.StatusForbidden, "be.fs.loopbackOnly", "Local input preflight is only available from localhost.")
		return
	}
	var req struct {
		Path string `json:"path"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil {
		writeKeyedError(w, http.StatusBadRequest, "be.fs.invalidRequest", "请求格式无效")
		return
	}
	clean := filepath.Clean(strings.TrimSpace(req.Path))
	if !filepath.IsAbs(clean) {
		writeKeyedError(w, http.StatusBadRequest, "be.fs.absRequired", "路径必须是绝对路径")
		return
	}
	info, err := os.Stat(clean)
	if err != nil {
		writeKeyedErrorArgs(w, http.StatusNotFound, "be.fs.notFound", "找不到路径："+err.Error(), map[string]string{"err": err.Error()})
		return
	}
	if !info.IsDir() {
		if videoframes.ValidInput(clean) {
			resp := preflightResponse{Path: clean, Kind: "video", TotalBytes: info.Size(), FileCount: 1}
			if s.options.FFmpeg != "" {
				if preview, err := videoframes.Preview(r.Context(), s.options.FFmpeg, clean); err == nil {
					resp.Width = preview.Width
					resp.Height = preview.Height
					resp.PreviewData = "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(preview.JPEG)
				}
			}
			writeJSON(w, http.StatusOK, resp)
			return
		}
		resp := preflightResponse{Path: clean, Kind: "file", TotalBytes: info.Size(), FileCount: 1}
		if photoExts[strings.ToLower(filepath.Ext(clean))] {
			resp.PhotoCount = 1
			resp.SamplePaths = []string{clean}
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	var photoPaths []string
	var jpegPaths []string
	var totalBytes int64
	var osgbCount int
	var fileCount int
	hasMetadata := false
	truncated := false
	maxFiles := preflightMaxFiles
	if maxFiles <= 0 {
		maxFiles = 10000
	}

	_ = filepath.WalkDir(clean, func(p string, d os.DirEntry, werr error) error {
		if werr != nil {
			return nil
		}
		name := d.Name()
		if strings.HasPrefix(name, ".") {
			if d.IsDir() && p != clean {
				return filepath.SkipDir
			}
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if fileCount >= maxFiles {
			truncated = true
			return filepath.SkipAll
		}
		fileCount++
		if fi, ierr := d.Info(); ierr == nil {
			totalBytes += fi.Size()
		}
		if strings.EqualFold(name, "metadata.xml") {
			hasMetadata = true
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext == ".osgb" {
			osgbCount++
		}
		if photoExts[ext] {
			photoPaths = append(photoPaths, p)
			if ext == ".jpg" || ext == ".jpeg" {
				jpegPaths = append(jpegPaths, p)
			}
		}
		return nil
	})

	resp := preflightResponse{
		Path:        clean,
		Kind:        "dir",
		PhotoCount:  len(photoPaths),
		OSGBCount:   osgbCount,
		TotalBytes:  totalBytes,
		FileCount:   fileCount,
		Truncated:   truncated,
		HasMetadata: hasMetadata,
	}
	if truncated {
		resp.MaxFiles = maxFiles
		resp.Warnings = append(resp.Warnings, "preflight.warn.truncated")
	}
	if len(photoPaths) > 6 {
		resp.SamplePaths = append([]string(nil), photoPaths[:6]...)
	} else {
		resp.SamplePaths = photoPaths
	}

	if len(jpegPaths) > 0 {
		sampleLimit := preflightMaxGPSSamples
		if sampleLimit <= 0 {
			sampleLimit = 50
		}
		step := 1
		if len(jpegPaths) > sampleLimit {
			step = len(jpegPaths) / sampleLimit
			if step < 1 {
				step = 1
			}
		}
		cameras := make(map[string]bool)
		gpsCount := 0
		sampled := 0
		for i := 0; i < len(jpegPaths) && sampled < sampleLimit; i += step {
			meta := photoset.Inspect(jpegPaths[i])
			if meta.Err != "" {
				continue
			}
			sampled++
			if meta.GPS {
				gpsCount++
			}
			if meta.DroneXMP {
				resp.DroneXMP = true
			}
			cam := strings.TrimSpace(strings.TrimSpace(meta.Make) + " " + strings.TrimSpace(meta.Model))
			if cam != "" {
				cameras[cam] = true
			}
		}
		resp.SampledCount = sampled
		resp.GPSSampled = sampled
		resp.GPSCount = gpsCount
		resp.GPSSampleLimit = sampleLimit
		if sampled > 0 {
			resp.GPSRatio = float64(gpsCount) / float64(sampled)
		}
		for c := range cameras {
			resp.Cameras = append(resp.Cameras, c)
		}
		sort.Strings(resp.Cameras)
		if !truncated && resp.PhotoCount > 0 && resp.PhotoCount < 20 {
			resp.Warnings = append(resp.Warnings, "preflight.warn.fewPhotos")
		}
		if sampled > 0 && gpsCount == 0 {
			resp.Warnings = append(resp.Warnings, "preflight.warn.noGps")
		}
	}

	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleInputThumb(w http.ResponseWriter, r *http.Request) {
	if !isLoopbackRemote(r) {
		writeKeyedError(w, http.StatusForbidden, "be.fs.loopbackOnly", "Local thumbnails are only available from localhost.")
		return
	}
	target := filepath.Clean(strings.TrimSpace(r.URL.Query().Get("path")))
	if !filepath.IsAbs(target) {
		writeKeyedError(w, http.StatusBadRequest, "be.fs.absRequired", "路径必须是绝对路径")
		return
	}
	info, err := os.Stat(target)
	if err != nil {
		writeKeyedErrorArgs(w, http.StatusNotFound, "be.fs.notFound", "找不到文件："+err.Error(), map[string]string{"err": err.Error()})
		return
	}
	modTime := info.ModTime().UnixNano()
	size := info.Size()
	etag := fmt.Sprintf(`"%x-%x"`, modTime, size)
	if cached, ok := globalThumbCache.get(target, modTime, size); ok {
		w.Header().Set("Content-Type", "image/jpeg")
		w.Header().Set("ETag", etag)
		w.Header().Set("Cache-Control", "private, no-cache")
		_, _ = w.Write(cached)
		return
	}
	f, err := os.Open(target)
	if err != nil {
		writeKeyedErrorArgs(w, http.StatusNotFound, "be.fs.notFound", "找不到文件："+err.Error(), map[string]string{"err": err.Error()})
		return
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		writeKeyedError(w, http.StatusUnsupportedMediaType, "be.fs.decodeFailed", "无法解码该图片文件")
		return
	}
	thumb := downscaleNearest(img, 256)
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, thumb, &jpeg.Options{Quality: 78}); err != nil {
		writeKeyedErrorArgs(w, http.StatusInternalServerError, "be.fs.encodeFailed", "无法编码缩略图："+err.Error(), map[string]string{"err": err.Error()})
		return
	}
	data := buf.Bytes()
	globalThumbCache.put(target, modTime, size, data)
	w.Header().Set("Content-Type", "image/jpeg")
	w.Header().Set("ETag", etag)
	w.Header().Set("Cache-Control", "private, no-cache")
	_, _ = w.Write(data)
}

func downscaleNearest(src image.Image, maxDim int) image.Image {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return src
	}
	if w <= maxDim && h <= maxDim {
		return src
	}
	var nw, nh int
	if w >= h {
		nw = maxDim
		nh = h * maxDim / w
	} else {
		nh = maxDim
		nw = w * maxDim / h
	}
	if nw < 1 {
		nw = 1
	}
	if nh < 1 {
		nh = 1
	}
	dst := image.NewRGBA(image.Rect(0, 0, nw, nh))
	for y := 0; y < nh; y++ {
		sy := b.Min.Y + y*h/nh
		for x := 0; x < nw; x++ {
			sx := b.Min.X + x*w/nw
			dst.Set(x, y, color.RGBAModel.Convert(src.At(sx, sy)))
		}
	}
	return dst
}
