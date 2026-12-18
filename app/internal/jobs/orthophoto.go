package jobs

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// The converter writes these files to <output>/orthophoto; report URIs name them relative to output.
var orthophotoFields = []string{"uri", "worldFileUri", "projectionUri"}

// orthophotoOverlaps reports whether either job's separate orthophoto directory touches any
// directory of the other. Overwrite clears that directory up front and the finished job moves
// files into it, so it may not hold another job's input, output or orthophoto.
func orthophotoOverlaps(a, b Spec) bool {
	touches := func(ortho string, other Spec) bool {
		return ortho != "" && (pathsOverlap(ortho, other.Input) || pathsOverlap(ortho, other.Output) ||
			other.OrthophotoOutput != "" && pathsOverlap(ortho, other.OrthophotoOutput))
	}
	return touches(a.OrthophotoOutput, b) || touches(b.OrthophotoOutput, a)
}

// separateOrthophoto moves a generated orthophoto from <Output>/orthophoto into
// spec.OrthophotoOutput before the job is reported finished, and rewrites the report paths to
// the new absolute locations. A move failure keeps the files in place and marks the
// orthophoto failed; the 3D Tiles result stays valid either way.
func separateOrthophoto(spec Spec, raw json.RawMessage) (json.RawMessage, error) {
	var report map[string]any
	if len(raw) == 0 || json.Unmarshal(raw, &report) != nil {
		return raw, nil
	}
	ortho, _ := report["orthophoto"].(map[string]any)
	if ortho == nil || ortho["status"] != "complete" {
		return raw, nil
	}
	err := moveDir(filepath.Join(spec.Output, "orthophoto"), spec.OrthophotoOutput)
	if err != nil {
		ortho["status"], ortho["error"] = "failed", "无法移到单独目录："+err.Error()
	} else {
		for _, key := range orthophotoFields {
			if uri, ok := ortho[key].(string); ok {
				ortho[key] = filepath.Join(spec.OrthophotoOutput, filepath.Base(filepath.FromSlash(uri)))
			}
		}
		ortho["directory"] = spec.OrthophotoOutput
	}
	data, marshalErr := json.Marshal(report)
	if marshalErr != nil {
		return raw, marshalErr
	}
	return data, err
}

// moveDir renames src to dst, copying across volumes. dst must be missing or empty.
func moveDir(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	if err := os.Remove(dst); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("正射影像目录不为空：%w", err)
	}
	if os.Rename(src, dst) == nil {
		return nil
	}
	entries, err := os.ReadDir(src)
	if err != nil {
		return err
	}
	if err := os.Mkdir(dst, 0o755); err != nil {
		return err
	}
	for _, entry := range entries {
		if !entry.Type().IsRegular() {
			return fmt.Errorf("正射影像目录包含非文件项 %s", entry.Name())
		}
		if err := copyFile(filepath.Join(src, entry.Name()), filepath.Join(dst, entry.Name())); err != nil {
			_ = os.RemoveAll(dst)
			return err
		}
	}
	return os.RemoveAll(src)
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}
