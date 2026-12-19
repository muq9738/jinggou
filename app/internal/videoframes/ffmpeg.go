package videoframes

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/muq9738/jinggou/app/internal/hostpath"
)

// LocateFFmpeg finds the ffmpeg binary in priority order:
//  1. JINGGOU_FFMPEG environment variable (source: "env")
//  2. Sidecar directory binDir (source: "bundled")
//  3. System PATH / standard platform locations via hostpath (source: "system")
func LocateFFmpeg(binDir string) (path, source string) {
	if env := strings.TrimSpace(os.Getenv("JINGGOU_FFMPEG")); env != "" {
		if isRegularFile(env) {
			return env, "env"
		}
		return env, "env"
	}
	name := "ffmpeg"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	if binDir != "" {
		bundled := filepath.Join(binDir, name)
		if isRegularFile(bundled) {
			return bundled, "bundled"
		}
	}
	if sys := hostpath.Find("ffmpeg"); sys != "" {
		return sys, "system"
	}
	return "", "none"
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}
