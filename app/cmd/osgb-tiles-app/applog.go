package main

import (
	"io"
	"log"
	"os"
	"path/filepath"
	"sync"
)

const maxAppLogBytes int64 = 5 << 20 // 5 MiB

// rotatingLogWriter 把运行日志落盘到 <DataDir>/logs/app.log，达到上限时单备份轮转为 app.log.1。
type rotatingLogWriter struct {
	mu       sync.Mutex
	path     string
	maxBytes int64
	file     *os.File
	size     int64
}

func newRotatingLogWriter(path string, maxBytes int64) (*rotatingLogWriter, error) {
	if maxBytes <= 0 {
		maxBytes = maxAppLogBytes
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	w := &rotatingLogWriter{path: path, maxBytes: maxBytes}
	if err := w.openLocked(); err != nil {
		return nil, err
	}
	return w, nil
}

func (w *rotatingLogWriter) openLocked() error {
	f, err := os.OpenFile(w.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return err
	}
	w.file = f
	w.size = info.Size()
	return nil
}

func (w *rotatingLogWriter) rotateLocked() error {
	if w.file != nil {
		_ = w.file.Close()
		w.file = nil
	}
	backup := w.path + ".1"
	_ = os.Remove(backup)
	_ = os.Rename(w.path, backup)
	return w.openLocked()
}

func (w *rotatingLogWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.file == nil {
		if err := w.openLocked(); err != nil {
			return 0, err
		}
	}
	if w.size > 0 && w.size+int64(len(p)) > w.maxBytes {
		if err := w.rotateLocked(); err != nil {
			return 0, err
		}
	}
	n, err := w.file.Write(p)
	w.size += int64(n)
	return n, err
}

func (w *rotatingLogWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.file == nil {
		return nil
	}
	err := w.file.Close()
	w.file = nil
	return err
}

// setupAppLogging 把标准 log 输出同时写入 stderr 和 <dataDir>/logs/app.log，返回关闭函数与日志目录。
func setupAppLogging(dataDir string) (logDir string, cleanup func()) {
	if dataDir == "" {
		return "", func() {}
	}
	logDir = filepath.Join(dataDir, "logs")
	logPath := filepath.Join(logDir, "app.log")
	writer, err := newRotatingLogWriter(logPath, maxAppLogBytes)
	if err != nil {
		log.Printf("初始化桌面日志文件失败：%v", err)
		return logDir, func() {}
	}
	prev := log.Writer()
	prevFlags := log.Flags()
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	log.SetOutput(io.MultiWriter(os.Stderr, writer))
	return logDir, func() {
		log.SetOutput(prev)
		log.SetFlags(prevFlags)
		_ = writer.Close()
	}
}
