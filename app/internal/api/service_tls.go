package api

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

// ServiceTLS owns the certificate presented by the managed listener and its persisted switch.
// The trust bundle is separate and is used only by outbound clients.
type ServiceTLS struct {
	dir      string
	addr     string
	fixed    bool
	enabled  atomic.Bool
	config   *tls.Config
	leaf     *x509.Certificate
	certPath string
	mu       sync.Mutex
}

func NewServiceTLS(dataDir, addr, certFile, keyFile string, defaultEnabled, fixed bool) (*ServiceTLS, error) {
	cfg, certPath, err := LoadOrGenerateTLSConfig(certFile, keyFile, dataDir, addr)
	if err != nil {
		return nil, err
	}
	leaf, err := x509.ParseCertificate(cfg.Certificates[0].Certificate[0])
	if err != nil {
		return nil, err
	}
	s := &ServiceTLS{dir: filepath.Join(dataDir, "tls"), addr: addr, fixed: fixed, config: cfg, leaf: leaf, certPath: certPath}
	if !fixed {
		data, err := os.ReadFile(filepath.Join(s.dir, "https-enabled.json"))
		if err == nil {
			var saved *bool
			if json.Unmarshal(data, &saved) != nil || saved == nil {
				return nil, errors.New("HTTPS 开关配置无效")
			}
			defaultEnabled = *saved
		} else if !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
	}
	s.enabled.Store(defaultEnabled || fixed)
	return s, nil
}

func (s *ServiceTLS) Listener(inner net.Listener) net.Listener {
	if s.fixed {
		return tls.NewListener(inner, s.config)
	}
	cfg := s.config.Clone()
	cfg.GetConfigForClient = func(*tls.ClientHelloInfo) (*tls.Config, error) {
		if !s.enabled.Load() {
			return nil, errors.New("HTTPS 已关闭")
		}
		return s.config, nil
	}
	return &dualProtocolListener{Listener: inner, tlsConfig: cfg, enabled: s.enabled.Load}
}

func writeTLSFile(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".settings-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if _, err = f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func (s *ServiceTLS) setEnabled(value bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.fixed {
		return errors.New("主监听器由 --tls 启动参数控制")
	}
	data, _ := json.Marshal(value)
	if err := writeTLSFile(filepath.Join(s.dir, "https-enabled.json"), data); err != nil {
		return err
	}
	s.enabled.Store(value)
	return nil
}

func (s *ServiceTLS) testConnection(ctx context.Context, target string) (*x509.Certificate, error) {
	u, err := url.Parse(target)
	if err != nil || u.Scheme != "https" || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, errors.New("请输入不含凭据的 HTTPS 地址")
	}
	port := u.Port()
	if port == "" {
		port = "443"
	}
	pool, err := x509.SystemCertPool()
	if err != nil {
		return nil, err
	}
	pool.AddCert(s.leaf)
	dialer := tls.Dialer{Config: &tls.Config{MinVersion: tls.VersionTLS12, RootCAs: pool}}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	conn, err := dialer.DialContext(ctx, "tcp", net.JoinHostPort(u.Hostname(), port))
	if err != nil {
		return nil, err
	}
	defer conn.Close()
	return conn.(*tls.Conn).ConnectionState().PeerCertificates[0], nil
}

// LocalSettingsRequest requires an actual loopback peer and destination, and a header a cross-origin form cannot set.
func LocalSettingsRequest(r *http.Request) bool {
	peer, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || !net.ParseIP(peer).IsLoopback() || r.Header.Get("X-Jinggou-Settings") != "1" {
		return false
	}
	host := (&url.URL{Host: r.Host}).Hostname()
	if host != "localhost" && !net.ParseIP(host).IsLoopback() {
		return false
	}
	origin := r.Header.Get("Origin")
	return origin == "" || localTerraRequest(r)
}

func (s *ServiceTLS) routes(mux *http.ServeMux) {
	const base = "/api/settings/tls"
	register := func(method, path string, fn http.HandlerFunc) {
		mux.HandleFunc(method+" "+base+path, func(w http.ResponseWriter, r *http.Request) {
			if !LocalSettingsRequest(r) {
				writeError(w, 403, "请在本机景构窗口或本机浏览器中管理证书")
				return
			}
			w.Header().Set("Cache-Control", "no-store")
			fn(w, r)
		})
	}
	register("GET", "", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"enabled": s.enabled.Load(), "fixed": s.fixed, "address": s.addr})
	})
	register("PUT", "", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Enabled *bool `json:"enabled"`
		}
		if json.NewDecoder(http.MaxBytesReader(w, r.Body, 1024)).Decode(&req) != nil || req.Enabled == nil {
			writeError(w, 400, "缺少 enabled 布尔值")
			return
		}
		if err := s.setEnabled(*req.Enabled); err != nil {
			writeError(w, 409, err.Error())
			return
		}
		writeJSON(w, 200, map[string]bool{"enabled": *req.Enabled})
	})
	register("POST", "/test", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			URL string `json:"url"`
		}
		if json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&req) != nil {
			writeError(w, 400, "请输入 HTTPS 地址")
			return
		}
		_, err := s.testConnection(r.Context(), req.URL)
		if err != nil {
			writeError(w, 400, fmt.Sprintf("TLS 连接失败：%v", err))
			return
		}
		writeJSON(w, 200, map[string]bool{"ok": true})
	})
}
