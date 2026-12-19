// Package hostpath discovers third-party tools installed via system package
// managers or standard platform locations. GUI apps launched from Finder or a
// desktop shortcut often receive a minimal PATH that omits Homebrew and user
// tool directories.
package hostpath

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// extraDirs is injected by tests to search temporary directories.
var extraDirs []string

var disableSystemSearch bool

// DisableSystemSearchForTesting disables exec.LookPath, PATH scanning, and
// built-in OS directories so tests only search extraDirs. Call the returned
// function to restore the previous state.
func DisableSystemSearchForTesting() (restore func()) {
	prev := disableSystemSearch
	disableSystemSearch = true
	return func() { disableSystemSearch = prev }
}

func systemSearchDisabled() bool {
	if disableSystemSearch {
		return true
	}
	v := strings.TrimSpace(os.Getenv("JINGGOU_NO_SYSTEM_TOOLS"))
	return v == "1" || strings.EqualFold(v, "true")
}

// Dirs returns standard platform tool directories searched after PATH.
func Dirs() []string {
	var dirs []string
	dirs = append(dirs, extraDirs...)
	if !systemSearchDisabled() {
		dirs = append(dirs, dirsForOS(runtime.GOOS, os.Getenv)...)
	}
	return uniqueNonEmpty(dirs)
}

func dirsForOS(goos string, getenv func(string) string) []string {
	switch goos {
	case "darwin":
		dirs := []string{
			"/opt/homebrew/bin",
			"/usr/local/bin",
			"/opt/local/bin",
		}
		if home := getenv("HOME"); home != "" {
			dirs = append(dirs, filepath.Join(home, ".local", "bin"))
		}
		return dirs
	case "linux":
		dirs := []string{
			"/usr/local/bin",
			"/usr/bin",
			"/snap/bin",
		}
		if home := getenv("HOME"); home != "" {
			dirs = append(dirs, filepath.Join(home, ".local", "bin"))
		}
		return dirs
	case "windows":
		var dirs []string
		if pf := getenv("ProgramFiles"); pf != "" {
			dirs = append(dirs,
				filepath.Join(pf, "COLMAP", "bin"),
				filepath.Join(pf, "ffmpeg", "bin"),
				filepath.Join(pf, "OpenMVS", "bin"),
			)
		}
		dirs = append(dirs, `C:\ProgramData\chocolatey\bin`)
		if profile := getenv("USERPROFILE"); profile != "" {
			dirs = append(dirs, filepath.Join(profile, "scoop", "shims"))
		}
		if local := getenv("LOCALAPPDATA"); local != "" {
			dirs = append(dirs, filepath.Join(local, "Microsoft", "WinGet", "Links"))
		}
		return dirs
	default:
		return nil
	}
}

func uniqueNonEmpty(items []string) []string {
	seen := make(map[string]bool, len(items))
	out := make([]string, 0, len(items))
	for _, item := range items {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		key := item
		if runtime.GOOS == "windows" {
			key = strings.ToLower(item)
		}
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, item)
	}
	return out
}

// Find locates the first regular executable matching any of names in PATH or
// Dirs(). On Windows ".exe" is appended when absent.
func Find(names ...string) string {
	noSys := systemSearchDisabled()
	dirs := Dirs()
	for _, raw := range names {
		name := raw
		if runtime.GOOS == "windows" && !strings.HasSuffix(strings.ToLower(name), ".exe") {
			name += ".exe"
		}
		if !noSys {
			if p, err := exec.LookPath(name); err == nil {
				if abs, err := filepath.Abs(p); err == nil {
					p = abs
				}
				if isExecutableFile(p) {
					return p
				}
			}
		}
		for _, dir := range dirs {
			cand := filepath.Join(dir, name)
			if isExecutableFile(cand) {
				return cand
			}
		}
	}
	return ""
}

// FindInSubdir looks for name inside <dir>/<subdir>/ for every directory in
// Dirs() (and PATH entries). Useful for tools such as OpenMVS that install
// binaries under bin/OpenMVS/.
func FindInSubdir(subdir, name string) string {
	if runtime.GOOS == "windows" && !strings.HasSuffix(strings.ToLower(name), ".exe") {
		name += ".exe"
	}
	for _, dir := range Dirs() {
		cand := filepath.Join(dir, subdir, name)
		if isExecutableFile(cand) {
			return cand
		}
	}
	if !systemSearchDisabled() {
		for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
			if dir == "" {
				continue
			}
			cand := filepath.Join(dir, subdir, name)
			if isExecutableFile(cand) {
				return cand
			}
		}
	}
	return ""
}

func isExecutableFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	if runtime.GOOS == "windows" {
		return true
	}
	return info.Mode().Perm()&0111 != 0
}

// InstallHint returns a concise platform-specific command or guidance string
// for installing a missing third-party component.
func InstallHint(component string) string {
	return installHintForOS(runtime.GOOS, runtime.GOARCH, strings.ToLower(strings.TrimSpace(component)))
}

func installHintForOS(goos, goarch, component string) string {
	switch component {
	case "colmap":
		switch goos {
		case "darwin":
			return "brew install colmap"
		case "linux":
			return "sudo apt install colmap"
		default:
			return ""
		}
	case "ffmpeg":
		switch goos {
		case "darwin":
			return "brew install ffmpeg"
		case "linux":
			return "sudo apt install ffmpeg"
		case "windows":
			return "winget install Gyan.FFmpeg"
		default:
			return ""
		}
	case "texrecon":
		switch goos {
		case "darwin", "linux":
			return "bash app/scripts/build-texrecon.sh"
		default:
			return ""
		}
	case "openmvs":
		switch goos {
		case "linux":
			if goarch == "amd64" {
				return "OpenMVS_Ubuntu_x64.zip"
			}
			return "https://github.com/cdcseacave/openMVS"
		case "darwin":
			if goarch == "arm64" {
				return ""
			}
			return "https://github.com/cdcseacave/openMVS"
		default:
			return ""
		}
	case "brush":
		if (goos == "darwin" && goarch != "arm64") || (goos == "linux" && goarch != "amd64") {
			return "https://github.com/ArthurBrussee/brush/releases"
		}
		return ""
	default:
		return ""
	}
}
