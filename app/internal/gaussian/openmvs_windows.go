package gaussian

import (
	"context"
	"os/exec"
	"slices"
	"unsafe"

	"golang.org/x/sys/windows"
)

func lowerMeshPriority(cmd *exec.Cmd) {
	cmd.SysProcAttr.CreationFlags |= windows.BELOW_NORMAL_PRIORITY_CLASS
}

// Assign the Python driver to a Windows job before it can launch children.
func runOpenMVSCommand(ctx context.Context, cmd *exec.Cmd, onLine func(string)) error {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return err
	}
	defer windows.CloseHandle(job)
	var limits windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err = windows.SetInformationJobObject(job, windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&limits)), uint32(unsafe.Sizeof(limits))); err != nil {
		return err
	}
	const launch = "import runpy,sys; sys.stdin.buffer.read(1)==b'1' or sys.exit(1); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
	cmd.Args = slices.Insert(cmd.Args, slices.Index(cmd.Args, "-u")+1, "-c", launch)
	ready, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	defer ready.Close()
	cmd.Cancel = func() error { return windows.TerminateJobObject(job, 1) }
	return runWithStart(ctx, cmd, onLine, func(c *exec.Cmd) error {
		if err := c.Start(); err != nil {
			return err
		}
		process, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, uint32(c.Process.Pid))
		if err == nil {
			err = windows.AssignProcessToJobObject(job, process)
			windows.CloseHandle(process)
		}
		if err == nil {
			err = ctx.Err()
		}
		if err == nil {
			_, err = ready.Write([]byte("1"))
			// Children inherit stdin. Close the write end before they are
			// started so a read from stdin cannot leave the job waiting.
			_ = ready.Close()
		}
		if err != nil {
			_ = c.Process.Kill()
			_ = c.Wait()
		}
		return err
	})
}
