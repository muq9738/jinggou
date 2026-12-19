package api

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/muq9738/jinggou/app/internal/photoset/photofixture"
)

func newTestFSHandler(t *testing.T) http.Handler {
	t.Helper()
	manager, e := nativeManager(t, t.TempDir())
	srv, err := New(Options{Manager: manager, Runner: e})
	if err != nil {
		t.Fatal(err)
	}
	return srv.Handler()
}

func TestFSBrowseLoopbackAndSorting(t *testing.T) {
	h := newTestFSHandler(t)

	// Non-loopback must be 403
	reqRemote := httptest.NewRequest(http.MethodGet, "/api/fs/roots", nil)
	reqRemote.RemoteAddr = "198.51.100.10:5555"
	recRemote := httptest.NewRecorder()
	h.ServeHTTP(recRemote, reqRemote)
	if recRemote.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for non-loopback roots, got %d", recRemote.Code)
	}

	// Loopback roots should succeed
	reqRoots := httptest.NewRequest(http.MethodGet, "/api/fs/roots", nil)
	reqRoots.RemoteAddr = "127.0.0.1:5555"
	recRoots := httptest.NewRecorder()
	h.ServeHTTP(recRoots, reqRoots)
	if recRoots.Code != http.StatusOK {
		t.Fatalf("expected 200 for loopback roots, got %d: %s", recRoots.Code, recRoots.Body.String())
	}

	// Prepare temp dir with hidden file, subdir, and photos
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "zeta-dir"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".hidden.jpg"), []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "a.txt"), []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "b.jpg"), []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}

	body, _ := json.Marshal(map[string]any{"path": dir, "filter": "photos"})
	reqList := httptest.NewRequest(http.MethodPost, "/api/fs/list", bytes.NewReader(body))
	reqList.RemoteAddr = "127.0.0.1:5555"
	recList := httptest.NewRecorder()
	h.ServeHTTP(recList, reqList)
	if recList.Code != http.StatusOK {
		t.Fatalf("expected 200 for fs/list, got %d: %s", recList.Code, recList.Body.String())
	}
	var parsed struct {
		Entries []fsEntry `json:"entries"`
	}
	if err := json.Unmarshal(recList.Body.Bytes(), &parsed); err != nil {
		t.Fatal(err)
	}
	if len(parsed.Entries) != 2 {
		t.Fatalf("expected 2 entries (dir + b.jpg, skipping .hidden & a.txt), got %+v", parsed.Entries)
	}
	if !parsed.Entries[0].IsDir || parsed.Entries[0].Name != "zeta-dir" {
		t.Fatalf("expected directory sorted first, got %+v", parsed.Entries[0])
	}
	if parsed.Entries[1].Name != "b.jpg" {
		t.Fatalf("expected b.jpg second, got %+v", parsed.Entries[1])
	}
}

func TestInputPreflightAndThumb(t *testing.T) {
	h := newTestFSHandler(t)

	dir := t.TempDir()
	// Write 1 GPS-tagged photo and 1 non-GPS photo using photofixture
	photofixture.Write(t, dir, map[string]photofixture.Shot{
		"gps.jpg":   {W: 640, H: 480, Make: "DJI", Model: "Mavic 4 Pro", Lat: 31.23, Lon: 121.47, XMP: true},
		"nogps.jpg": {W: 640, H: 480, Make: "DJI", Model: "Mavic 4 Pro"},
	})

	body, _ := json.Marshal(map[string]string{"path": dir})
	req := httptest.NewRequest(http.MethodPost, "/api/inputs/preflight", bytes.NewReader(body))
	req.RemoteAddr = "127.0.0.1:5555"
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 preflight, got %d: %s", rec.Code, rec.Body.String())
	}
	var pf preflightResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &pf); err != nil {
		t.Fatal(err)
	}
	if pf.PhotoCount != 2 || pf.SampledCount != 2 {
		t.Fatalf("expected 2 photos / 2 sampled, got %+v", pf)
	}
	if pf.GPSRatio < 0.49 || pf.GPSRatio > 0.51 {
		t.Fatalf("expected gpsRatio ~0.5, got %v", pf.GPSRatio)
	}
	if !pf.DroneXMP {
		t.Fatalf("expected DroneXMP=true, got %+v", pf)
	}

	// Write a real decodable JPEG for thumb endpoint
	realImg := image.NewRGBA(image.Rect(0, 0, 512, 384))
	realImg.Set(0, 0, color.RGBA{R: 255, G: 100, B: 40, A: 255})
	thumbSrc := filepath.Join(dir, "real.jpg")
	f, err := os.Create(thumbSrc)
	if err != nil {
		t.Fatal(err)
	}
	if err := jpeg.Encode(f, realImg, &jpeg.Options{Quality: 85}); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()

	reqThumb := httptest.NewRequest(http.MethodGet, "/api/inputs/thumb?path="+strings.ReplaceAll(thumbSrc, " ", "%20"), nil)
	reqThumb.RemoteAddr = "127.0.0.1:5555"
	recThumb := httptest.NewRecorder()
	h.ServeHTTP(recThumb, reqThumb)
	if recThumb.Code != http.StatusOK {
		t.Fatalf("expected 200 thumb, got %d: %s", recThumb.Code, recThumb.Body.String())
	}
	if ct := recThumb.Header().Get("Content-Type"); ct != "image/jpeg" {
		t.Fatalf("expected image/jpeg, got %q", ct)
	}
}

func TestConfigExposesGaussianErrorKeyWhenUnavailable(t *testing.T) {
	h := newTestFSHandler(t)
	req := httptest.NewRequest(http.MethodGet, "/api/config", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 config, got %d", rec.Code)
	}
	var cfg map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &cfg); err != nil {
		t.Fatal(err)
	}
	if avail, _ := cfg["gaussianAvailable"].(bool); !avail {
		if k, _ := cfg["gaussianErrorKey"].(string); k == "" {
			t.Fatalf("expected gaussianErrorKey when unavailable, got cfg=%+v", cfg)
		}
	}
}
