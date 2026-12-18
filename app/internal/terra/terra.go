// Package terra submits visible-light reconstruction tasks to the interactive DJI Terra desktop.
package terra

import (
	"context"
	_ "embed"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"unicode/utf16"
)

//go:embed start.ps1
var script string

func Start(ctx context.Context, name, photos string) error {
	// Windows PowerShell expects UTF-16LE for EncodedCommand. User input travels separately.
	units := utf16.Encode([]rune(script))
	code := make([]byte, 2*len(units))
	for i, u := range units {
		binary.LittleEndian.PutUint16(code[2*i:], u)
	}
	exe := filepath.Join(os.Getenv("SystemRoot"), `System32\WindowsPowerShell\v1.0\powershell.exe`)
	cmd := exec.CommandContext(ctx, exe, "-NoProfile", "-NonInteractive", "-STA", "-WindowStyle", "Hidden", "-EncodedCommand", base64.StdEncoding.EncodeToString(code))
	cmd.Env = append(os.Environ(), "JINGGOU_TERRA_NAME="+name, "JINGGOU_TERRA_PHOTOS="+photos)
	output, err := cmd.Output()
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if msg := strings.TrimSpace(string(output)); msg != "" {
			return errors.New(msg)
		}
		return errors.New("无法运行 Windows Terra 自动化组件：" + err.Error())
	}
	return nil
}
