package videoframes

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// Publish into the selected directory even when it already holds other videos.
// Exclusive creation also protects files added after extraction started.
func publishFrames(ctx context.Context, staging, photos string, names []string) (created []string, err error) {
	var added []string
	defer func() {
		if err != nil {
			for _, path := range added {
				if e := os.Remove(path); e != nil && !errors.Is(e, os.ErrNotExist) {
					err = errors.Join(err, e)
				}
			}
		}
	}()
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		data, err := os.ReadFile(filepath.Join(staging, name))
		if err != nil {
			return nil, err
		}
		path := filepath.Join(photos, name)
		file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
		if errors.Is(err, os.ErrExist) {
			info, e := os.Lstat(path)
			if e != nil {
				return nil, e
			}
			if info.Mode().IsRegular() && info.Size() == int64(len(data)) {
				existing, e := os.ReadFile(path)
				if e != nil {
					return nil, e
				}
				if bytes.Equal(existing, data) {
					continue
				}
			}
			return nil, fmt.Errorf("保存目录已有不同内容的同名文件 %s。请选择其他目录，或先重命名该文件", name)
		}
		if err != nil {
			return nil, err
		}
		added = append(added, path)
		_, err = file.Write(data)
		closeErr := file.Close()
		if err != nil {
			return nil, err
		}
		if closeErr != nil {
			return nil, closeErr
		}
		created = append(created, name)
	}
	return created, ctx.Err()
}
