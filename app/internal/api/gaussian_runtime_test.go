package api

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/muq9738/jinggou/app/internal/gaussian"
	"github.com/muq9738/jinggou/app/internal/runner"
)

type reloadableFeatures struct {
	stubFeatures
	reloads atomic.Int32
}

func (r *reloadableFeatures) Features() runner.Features { return r.stubFeatures.Features() }
func (r *reloadableFeatures) ReloadGaussian()           { r.reloads.Add(1) }

func TestGaussianRuntimeRoutesAndAccessControl(t *testing.T) {
	binDir := t.TempDir()
	dataDir := t.TempDir()
	rf := &reloadableFeatures{stubFeatures: stubFeatures{}}
	rtMgr := gaussian.NewRuntimeManager(binDir, dataDir, rf.ReloadGaussian)
	defer rtMgr.Close()

	server, err := New(Options{
		Manager:         newManager(t, &stubRunner{}),
		Runner:          rf,
		GaussianRuntime: rtMgr,
		PickFile: func(_ context.Context, title string, exts []string) (string, error) {
			return "/picked/" + title, nil
		},
		Token: "secret-token",
	})
	if err != nil {
		t.Fatal(err)
	}
	handler := server.Handler()

	// Missing X-Jinggou-Settings header must be forbidden.
	req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:42225/api/gaussian/runtime", nil)
	req.RemoteAddr = "127.0.0.1:50000"
	req.Header.Set("Authorization", "Bearer secret-token")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 without settings header, got %d", rec.Code)
	}

	// Authorized local request returns full component status.
	req = httptest.NewRequest(http.MethodGet, "http://127.0.0.1:42225/api/gaussian/runtime", nil)
	req.RemoteAddr = "127.0.0.1:50000"
	req.Header.Set("Authorization", "Bearer secret-token")
	req.Header.Set("X-Jinggou-Settings", "1")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var st gaussian.RuntimeStatus
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.RuntimeDir == "" {
		t.Fatal("expected non-empty runtimeDir")
	}

	// PUT settings persists and triggers hot reload.
	putReq := httptest.NewRequest(http.MethodPut, "http://127.0.0.1:42225/api/gaussian/runtime/settings",
		strings.NewReader(`{"pipIndexUrl":"https://mirrors.aliyun.com/pypi/simple/","brushGuided":true}`))
	putReq.RemoteAddr = "127.0.0.1:50000"
	putReq.Header.Set("Authorization", "Bearer secret-token")
	putReq.Header.Set("X-Jinggou-Settings", "1")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, putReq)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on PUT settings, got %d: %s", rec.Code, rec.Body.String())
	}
	if rf.reloads.Load() < 1 {
		t.Fatal("expected PUT settings to trigger ReloadGaussian")
	}

	// POST /api/gaussian/runtime/probe triggers hot reload.
	before := rf.reloads.Load()
	probeReq := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:42225/api/gaussian/runtime/probe", nil)
	probeReq.RemoteAddr = "127.0.0.1:50000"
	probeReq.Header.Set("Authorization", "Bearer secret-token")
	probeReq.Header.Set("X-Jinggou-Settings", "1")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, probeReq)
	if rec.Code != http.StatusOK || rf.reloads.Load() <= before {
		t.Fatalf("expected probe reload, code=%d reloads=%d", rec.Code, rf.reloads.Load())
	}

	// POST /api/pick-file invokes desktop picker callback.
	pickReq := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:42225/api/pick-file",
		strings.NewReader(`{"title":"brush","extensions":["exe","zip"]}`))
	pickReq.Header.Set("Authorization", "Bearer secret-token")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, pickReq)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "/picked/brush") {
		t.Fatalf("unexpected pick-file response %d: %s", rec.Code, rec.Body.String())
	}
}
