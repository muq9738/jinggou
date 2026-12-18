package api

import (
	"net/http/httptest"
	"testing"
)

func TestTerraRequiresLocalWindow(t *testing.T) {
	cases := []struct {
		host, peer, origin string
		allowed            bool
	}{
		{"127.0.0.1:8990", "127.0.0.1:4500", "http://127.0.0.1:8990", true},
		{"[::1]:8990", "[::1]:4500", "https://[::1]:8990", true},
		{"localhost:8990", "127.0.0.1:4500", "http://localhost:8991", false},
		{"localhost:8990", "192.0.2.2:4500", "http://localhost:8990", false},
		{"localhost:8990", "127.0.0.1:4500", "", false},
		{"example.com", "127.0.0.1:4500", "http://example.com", false},
	}
	for _, tc := range cases {
		r := httptest.NewRequest("POST", "http://"+tc.host+"/api/terra/reconstruction", nil)
		r.RemoteAddr = tc.peer
		r.Header.Set("Origin", tc.origin)
		if got := localTerraRequest(r); got != tc.allowed {
			t.Errorf("origin %q, peer %q: got %t", tc.origin, tc.peer, got)
		}
	}
}
