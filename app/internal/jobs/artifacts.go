package jobs

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"time"
)

const defaultRetentionDays = 7

// PublishDirectory moves a finished job into place. Windows cannot replace
// an empty directory with Rename. Remove only an empty directory, never a file.
func PublishDirectory(stage, output string) error {
	if st, err := os.Lstat(output); err == nil {
		if !st.IsDir() {
			return errors.New("输出位置已被占用")
		}
		if err := os.Remove(output); err != nil {
			return err
		}
		if err := os.Rename(stage, output); err != nil {
			_ = os.Mkdir(output, st.Mode().Perm())
			return err
		}
		return nil
	} else if !os.IsNotExist(err) {
		return err
	}
	return os.Rename(stage, output)
}

var ErrRetentionChanged = errors.New("保留天数已更改，请重新确认清理范围")

type ArtifactSettings struct {
	RetentionDays int `json:"retentionDays"`
}

func (v ArtifactSettings) Valid() bool {
	return v.RetentionDays == 1 || v.RetentionDays == 7 || v.RetentionDays == 30
}

func (m *Manager) ArtifactSettings() ArtifactSettings {
	m.cleanupMu.Lock()
	defer m.cleanupMu.Unlock()
	return m.artifactSettings
}

func (m *Manager) SetArtifactSettings(v ArtifactSettings) error {
	if !v.Valid() {
		return errors.New("保留天数可选 1、7 或 30 天")
	}
	m.cleanupMu.Lock()
	defer m.cleanupMu.Unlock()
	if m.cfg.DataDir != "" {
		path := filepath.Join(m.cfg.DataDir, "artifact-settings.json")
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		if err := os.WriteFile(path+".tmp", data, 0600); err != nil {
			return err
		}
		if err := os.Rename(path+".tmp", path); err != nil {
			return err
		}
	}
	m.artifactSettings = v
	return nil
}

func (m *Manager) loadArtifactSettings() error {
	data, err := os.ReadFile(filepath.Join(m.cfg.DataDir, "artifact-settings.json"))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var v ArtifactSettings
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	if !v.Valid() {
		return errors.New("产物保留天数设置无效")
	}
	m.artifactSettings = v
	return nil
}

type artifactFile struct {
	Name     string
	Size     int64
	Modified time.Time
}
type artifactManifest struct {
	Output string
	Files  []artifactFile
}
type CleanupResult struct {
	Files   int   `json:"files"`
	Bytes   int64 `json:"bytes"`
	Skipped int   `json:"skipped"`
}

func (m *Manager) manifestPath(id string) string {
	return filepath.Join(m.cfg.DataDir, "artifacts", id+".json")
}

func (m *Manager) recordArtifacts(id string, spec Spec, frames []string) error {
	output, err := filepath.EvalSymlinks(spec.Output)
	if err != nil {
		return err
	}
	manifest := artifactManifest{Output: output}
	add := func(name string, info fs.FileInfo) {
		if info.Mode().IsRegular() {
			manifest.Files = append(manifest.Files, artifactFile{name, info.Size(), info.ModTime()})
		}
	}
	if spec.Type == VideoFrames {
		for _, name := range frames {
			if filepath.Base(name) != name {
				return errors.New("无效的帧文件名")
			}
			info, err := os.Lstat(filepath.Join(output, name))
			if err != nil {
				return err
			}
			add(name, info)
		}
	} else {
		err = filepath.WalkDir(output, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.Type().IsRegular() {
				return nil
			}
			name, err := filepath.Rel(output, path)
			if err != nil {
				return err
			}
			info, err := d.Info()
			if err == nil {
				add(name, info)
			}
			return err
		})
		if err != nil {
			return err
		}
	}
	if len(manifest.Files) == 0 {
		return nil
	}
	path := m.manifestPath(id)
	if err = os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	data, err := json.Marshal(manifest)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0600)
}

// CleanupArtifacts applies the saved policy. A nonzero confirmation pins the period shown in the dialog.
func (m *Manager) CleanupArtifacts(confirmedDays int) (result CleanupResult, err error) {
	m.cleanupMu.Lock()
	defer m.cleanupMu.Unlock()
	if confirmedDays != 0 && confirmedDays != m.artifactSettings.RetentionDays {
		return result, ErrRetentionChanged
	}
	if m.cfg.DataDir == "" {
		return result, nil
	}
	cutoff := m.cfg.Now().Add(-time.Duration(m.artifactSettings.RetentionDays) * 24 * time.Hour)
	for _, job := range m.List() {
		if !job.State.Terminal() || job.FinishedAt == nil || !job.FinishedAt.Before(cutoff) {
			continue
		}
		path := m.manifestPath(job.ID)
		data, e := os.ReadFile(path)
		if errors.Is(e, fs.ErrNotExist) {
			continue
		}
		if e != nil {
			err = errors.Join(err, fmt.Errorf("读取任务 %s 的产物清单：%w", job.ID, e))
			continue
		}
		var manifest artifactManifest
		if e = json.Unmarshal(data, &manifest); e != nil {
			err = errors.Join(err, fmt.Errorf("解析任务 %s 的产物清单：%w", job.ID, e))
			continue
		}
		actual, e := resolveOutputPath(job.Spec.Output)
		if e != nil || !samePath(actual, manifest.Output) || filepath.Dir(actual) == actual {
			result.Skipped++
			continue
		}
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return result, errors.New("服务正在关闭")
		}
		busy := false
		for _, r := range m.records {
			if r.job.ID == job.ID {
				continue
			}
			s := r.job.Spec
			if (!r.job.State.Terminal() || r.cancel != nil) && overlapsJob(actual, s) {
				busy = true
				break
			}
			newerOutput := r.job.CreatedAt.After(*job.FinishedAt) && pathsOverlap(actual, s.Output)
			if newerOutput && (s.Type != VideoFrames || r.job.FinishedAt != nil && !r.job.FinishedAt.Before(cutoff)) {
				busy = true
				break
			}
		}
		for _, s := range m.preparing {
			if overlapsJob(actual, s) {
				busy = true
				break
			}
		}
		if busy {
			m.mu.Unlock()
			result.Skipped++
			continue
		}
		m.cleaningOutput = actual
		m.wg.Add(1)
		m.mu.Unlock()
		e = removeArtifacts(manifest, &result)
		if e == nil {
			e = os.Remove(path)
		}
		m.mu.Lock()
		m.cleaningOutput = ""
		m.wg.Done()
		m.mu.Unlock()
		if e != nil {
			err = errors.Join(err, fmt.Errorf("任务 %s：%w", job.ID, e))
		}
	}
	return result, err
}

func overlapsJob(output string, s Spec) bool {
	for _, path := range []string{s.Input, s.Output, s.OrthophotoOutput} {
		if path == "" {
			continue
		}
		real, err := resolveOutputPath(path)
		if err != nil || pathsOverlap(output, real) {
			return true
		}
	}
	return false
}

func removeArtifacts(manifest artifactManifest, result *CleanupResult) error {
	root, err := os.OpenRoot(manifest.Output)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer root.Close()
	for _, file := range manifest.Files {
		if !filepath.IsLocal(file.Name) {
			return errors.New("清单包含无效相对路径")
		}
		full := filepath.Join(manifest.Output, file.Name)
		actual, err := filepath.EvalSymlinks(full)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !samePath(full, actual) {
			result.Skipped++
			continue
		}
		info, err := root.Lstat(file.Name)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() || info.Size() != file.Size || !info.ModTime().Equal(file.Modified) {
			result.Skipped++
			continue
		}
		if err = root.Remove(file.Name); err != nil {
			return err
		}
		result.Files++
		result.Bytes += file.Size
		for dir := filepath.Dir(file.Name); dir != "."; dir = filepath.Dir(dir) {
			if err := root.Remove(dir); err != nil {
				break
			}
		}
	}
	return nil
}

// RunArtifactCleanup checks on startup and then every 24 hours while the application is running.
func (m *Manager) RunArtifactCleanup(ctx context.Context) {
	ticker := time.NewTicker(24 * time.Hour)
	defer ticker.Stop()
	for {
		if _, err := m.CleanupArtifacts(0); err != nil {
			log.Printf("定时清理产物失败：%v", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}
