package jobs

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// DefaultDataDir migrates only the implicit application directory. Stage beside
// the destination so another start and an interrupted copy never see half a store.
func DefaultDataDir() (string, error) {
	base, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return migrateDataDir(base)
}

func migrateDataDir(base string) (string, error) {
	old, dest := filepath.Join(base, "osgb-tiles-app"), filepath.Join(base, "jinggou")
	if _, err := os.Stat(dest); !errors.Is(err, fs.ErrNotExist) {
		return dest, err
	}
	if _, err := os.Stat(old); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return dest, nil
		}
		return "", err
	}
	unlock, err := acquireLock(old)
	if err != nil {
		return "", err
	}
	defer unlock()
	if _, err := os.Stat(dest); !errors.Is(err, fs.ErrNotExist) {
		return dest, err
	}
	stage, err := os.MkdirTemp(base, ".jinggou-migration-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(stage)
	err = filepath.WalkDir(old, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(old, path)
		if err != nil {
			return err
		}
		if rel == "." || rel == ".lock" || filepath.ToSlash(rel) == "tls/client-trust.pem" {
			return nil
		}
		target := filepath.Join(stage, rel)
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if info.IsDir() {
			return os.Mkdir(target, info.Mode().Perm())
		}
		if info.Mode()&os.ModeSymlink != 0 {
			link, err := os.Readlink(path)
			if err != nil {
				return err
			}
			if filepath.IsAbs(link) && within(old, link) {
				sub, _ := filepath.Rel(old, link)
				link = filepath.Join(dest, sub)
			}
			return os.Symlink(link, target)
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("无法迁移特殊文件 %s", path)
		}
		if rel == "jobs.json" || (strings.HasPrefix(filepath.ToSlash(rel), "checkpoints/") && filepath.Ext(rel) == ".json") {
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			return os.WriteFile(target, rebaseJSONPaths(data, old, dest), info.Mode().Perm())
		}
		return copyDataFile(path, target, info.Mode().Perm())
	})
	if err == nil {
		err = os.Rename(stage, dest)
	}
	if err != nil {
		return "", fmt.Errorf("迁移数据目录失败：%w", err)
	}
	return dest, nil
}

// Replace path prefixes in JSON string values without decoding and reformatting
// numbers in native checkpoint identities. Preserve paths with similar names.
func rebaseJSONPaths(data []byte, old, dest string) []byte {
	quote := func(s string) []byte { b, _ := json.Marshal(s); return b[:len(b)-1] }
	replace := func(old, dest, sep string) {
		data = bytes.ReplaceAll(data, quote(old+sep), quote(dest+sep))
		a, _ := json.Marshal(old)
		b, _ := json.Marshal(dest)
		data = bytes.ReplaceAll(data, a, b)
	}
	replace(old, dest, string(filepath.Separator))
	if filepath.Separator != '/' {
		replace(filepath.ToSlash(old), filepath.ToSlash(dest), "/")
	}
	return data
}

func copyDataFile(source, target string, mode fs.FileMode) error {
	src, err := os.Open(source)
	if err != nil {
		return err
	}
	defer src.Close()
	dst, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
	if err != nil {
		return err
	}
	_, err = io.Copy(dst, src)
	closeErr := dst.Close()
	if err != nil {
		return err
	}
	return closeErr
}
