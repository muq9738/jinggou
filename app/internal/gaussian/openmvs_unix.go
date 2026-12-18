//go:build !windows

package gaussian

import (
	"context"
	"os/exec"
	"syscall"
)

func lowerMeshPriority(cmd *exec.Cmd) {}

// Cancel the Python driver and its children before removing the temporary directory.
func runOpenMVSCommand(ctx context.Context, cmd *exec.Cmd, onLine func(string)) error {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
	return run(ctx, cmd, onLine)
}
