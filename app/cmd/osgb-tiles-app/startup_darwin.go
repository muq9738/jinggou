//go:build darwin

package main

import (
	"os"
	"os/exec"
)

// macOS 双击 .app 启动失败时没有可见终端，通过系统原生警告框向用户展示错误。
func showStartupError(err error) {
	if len(os.Args) != 1 || err == nil {
		return
	}
	script := `on run argv
display alert "JingGou — 启动失败" message (item 1 of argv) as critical buttons {"好"} default button 1
end run`
	_ = exec.Command("/usr/bin/osascript", "-e", script, "--", err.Error()).Run()
}
