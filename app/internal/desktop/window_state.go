package desktop

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"sync"

	"github.com/egoist/mygo"
)

// FileWindowStateStore 把主窗口位置与尺寸以 JSON 持久化到数据目录中的 window-state.json。
type FileWindowStateStore struct {
	mu   sync.Mutex
	path string
}

// NewFileWindowStateStore 创建基于文件的窗口状态存储。
func NewFileWindowStateStore(dataDir string) *FileWindowStateStore {
	return &FileWindowStateStore{path: filepath.Join(dataDir, "window-state.json")}
}

// LoadWindowStates 读取上次保存的窗口状态；文件不存在或损坏时安全回退默认尺寸。
func (s *FileWindowStateStore) LoadWindowStates() (map[string]mygo.WindowState, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	raw, err := os.ReadFile(s.path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var states map[string]mygo.WindowState
	if err := json.Unmarshal(raw, &states); err != nil {
		return nil, nil
	}
	return states, nil
}

// SaveWindowStates 原子写入窗口状态；当 states 为空时删除状态文件。
func (s *FileWindowStateStore) SaveWindowStates(states map[string]mygo.WindowState) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(states) == 0 {
		if err := os.Remove(s.path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(states, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}
