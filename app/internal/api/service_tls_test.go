package api

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/muq9738/jinggou/app/internal/jobs"
)

func TestTLSSettingsAcrossSwitchAndRestart(t *testing.T) {
	dir := t.TempDir()
	raw, err := Listen("127.0.0.1:0", "")
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	addr := raw.Addr().String()
	service, err := NewServiceTLS(dir, addr, "", "", true, false)
	if err != nil {
		t.Fatal(err)
	}
	release := make(chan struct{})
	manager := newManager(t, &stubRunner{release: release})
	server, err := New(Options{ServiceTLS: service, Manager: manager, Runner: stubFeatures{}})
	if err != nil {
		t.Fatal(err)
	}
	handler := server.Handler()
	httpServer := &http.Server{Handler: handler}
	go httpServer.Serve(service.Listener(raw))
	defer httpServer.Close()
	request := func(method, path, body string, want int) string {
		t.Helper()
		r := httptest.NewRequest(method, "http://"+addr+"/api/settings/tls"+path, strings.NewReader(body))
		r.RemoteAddr = "127.0.0.1:1234"
		r.Header.Set("X-Jinggou-Settings", "1")
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		if w.Code != want {
			t.Fatalf("%s %s: got %d, want %d: %s", method, path, w.Code, want, w.Body.String())
		}
		return w.Body.String()
	}
	probe := `{"url":"https://` + addr + `"}`
	request("POST", "/test", probe, 200)
	status, created := postJSON(t, "http://"+addr+"/api/conversions/jobs", map[string]any{"input": sampleInput(t), "output": filepath.Join(t.TempDir(), "out")})
	if status != 201 {
		t.Fatal(created)
	}
	id := created["id"].(string)
	waitManagerState(t, manager, id, jobs.StateRunning)
	request("PUT", "", `{"enabled":false}`, 200)
	request("POST", "/test", probe, 400)
	restored, err := NewServiceTLS(dir, addr, "", "", true, false)
	if err != nil {
		t.Fatal(err)
	}
	if restored.enabled.Load() || !bytes.Equal(restored.leaf.Raw, service.leaf.Raw) {
		t.Fatal("重启没有恢复证书及开关")
	}
	if status, job := getJSON(t, "http://"+addr+"/api/conversions/jobs/"+id); status != 200 || job["state"] != "running" {
		t.Fatal("切换期间任务或明文 HTTP 中断", job)
	}
	request("PUT", "", `{"enabled":true}`, 200)
	request("POST", "/test", probe, 200)
	close(release)
	waitManagerState(t, manager, id, jobs.StateSucceeded)
	if _, err := restored.testConnection(context.Background(), "http://"+addr); err == nil {
		t.Fatal("接受了明文目标")
	}
}

func TestTLSSettingsLocalAuthorization(t *testing.T) {
	s, err := NewServiceTLS(t.TempDir(), "127.0.0.1:0", "", "", true, false)
	if err != nil {
		t.Fatal(err)
	}
	server, err := New(Options{ServiceTLS: s, Manager: newManager(t, &stubRunner{}), Token: "test-token"})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		host, peer, origin, header, token string
		want                              int
	}{
		{"127.0.0.1:9", "127.0.0.1:42", "", "1", "", 401},
		{"127.0.0.1:9", "192.0.2.1:42", "", "1", "test-token", 403},
		{"example.org:9", "127.0.0.1:42", "", "1", "test-token", 403},
		{"127.0.0.1:9", "127.0.0.1:42", "https://example.org", "1", "test-token", 403},
		{"127.0.0.1:9", "127.0.0.1:42", "", "", "test-token", 403},
		{"127.0.0.1:9", "127.0.0.1:42", "http://127.0.0.1:9", "1", "test-token", 200},
	} {
		r := httptest.NewRequest("GET", "http://"+tc.host+"/api/settings/tls", nil)
		r.RemoteAddr = tc.peer
		r.Header.Set("Origin", tc.origin)
		r.Header.Set("X-Jinggou-Settings", tc.header)
		r.Header.Set("Authorization", "Bearer "+tc.token)
		w := httptest.NewRecorder()
		server.Handler().ServeHTTP(w, r)
		if w.Code != tc.want {
			t.Errorf("%v: got %d", tc, w.Code)
		}
	}
}
