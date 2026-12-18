package gaussian

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/muq9738/jinggou/app/internal/process"
	"golang.org/x/sys/windows"
)

const windowsHelper = "-test.run=^TestOpenMVSWindowsHelper$"

// Re-enter the test executable as either the Python driver or a native
// worker. No Python installation, photos or GPU are needed for this test.
func TestOpenMVSWindowsHelper(t *testing.T) {
	args := flag.Args()
	if len(args) == 0 || args[0] != "mvs-fixture" {
		return
	}
	wait := func(path string) {
		for end := time.Now().Add(20 * time.Second); time.Now().Before(end); {
			if _, err := os.Stat(path); err == nil {
				return
			}
			time.Sleep(20 * time.Millisecond)
		}
		os.Exit(42) // Distinguish the watchdog from genuine job termination.
	}
	if args[1] == "child" {
		fmt.Println("worker", os.Getpid())
		wait(args[2])
		return
	}
	// The production Windows launcher inserts -c and its Python bootstrap
	// between -u and the script path. It signals readiness only after the
	// driver belongs to the job and closes stdin before a worker can read it.
	if len(args) != 7 || args[1] != "-u" || args[2] != "-c" || args[3] == "" || args[4] != "portable_mvs.py" {
		t.Fatalf("unexpected driver arguments: %q", args)
	}
	if data, err := io.ReadAll(io.LimitReader(os.Stdin, 2)); err != nil || string(data) != "1" {
		t.Fatalf("driver handshake %q: %v", data, err)
	}
	mode, release := args[5], args[6]
	child := process.CommandContext(t.Context(), os.Args[0], windowsHelper, "--", "mvs-fixture", "child", release)
	pipe, err := child.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	// Use a separate pipe. A leaked worker must not keep the driver's
	// stdout pipe open, or the test could block in the production scanner.
	ready, err := bufio.NewReader(pipe).ReadString('\n')
	if err != nil {
		_ = child.Process.Kill()
		_ = child.Wait()
		t.Fatal(err)
	}
	fmt.Print(ready)
	if mode == "driver-exit" {
		wait(release + ".driver")
		os.Exit(0) // Leave the live worker for JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
	}
	if err := child.Wait(); err != nil {
		t.Fatal(err)
	}
	fmt.Println("worker finished")
}

func TestOpenMVSWindowsJob(t *testing.T) {
	for _, mode := range []string{"normal", "cancel", "driver-exit"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
			defer cancel()
			path := filepath.Join(t.TempDir(), "允许退出 worker")
			cmd := process.CommandContext(ctx, os.Args[0], windowsHelper, "--", "mvs-fixture", "-u", "portable_mvs.py", mode, path)
			var worker windows.Handle
			finished := false
			err := runOpenMVSCommand(ctx, cmd, func(line string) {
				t.Log(line)
				if line == "worker finished" {
					finished = true
					return
				}
				if !strings.HasPrefix(line, "worker ") {
					return
				}
				var pid uint32
				if _, err := fmt.Sscanf(line, "worker %d", &pid); err != nil || pid == 0 {
					t.Errorf("invalid worker pid: %s", line)
					cancel()
					return
				}
				// Hold a handle from the moment the child is known to be running.
				// Checking a PID after the fact is vulnerable to PID reuse.
				var err error
				worker, err = windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_QUERY_LIMITED_INFORMATION|windows.PROCESS_TERMINATE, false, pid)
				if err != nil {
					t.Error(err)
					cancel()
					return
				}
				if mode == "cancel" {
					cancel()
					return
				}
				target := path
				if mode == "driver-exit" {
					target += ".driver"
				}
				if err := os.WriteFile(target, nil, 0600); err != nil {
					t.Error(err)
					cancel()
				}
			})
			if worker == 0 {
				t.Fatalf("worker did not start: %v", err)
			}
			defer windows.CloseHandle(worker)
			if event, e := windows.WaitForSingleObject(worker, 5000); e != nil || event != windows.WAIT_OBJECT_0 {
				_ = windows.TerminateProcess(worker, 43)
				_, _ = windows.WaitForSingleObject(worker, 5000)
				t.Fatalf("worker still active, wait returned %d, %v", event, e)
			}
			var code uint32
			if e := windows.GetExitCodeProcess(worker, &code); e != nil {
				t.Fatal(e)
			}
			t.Logf("driver result %v, worker exit code %d", err, code)
			if cmd.ProcessState == nil || finished != (mode == "normal") || code == 42 {
				t.Fatalf("unexpected driver or worker completion: %v, %v, %d", cmd.ProcessState, finished, code)
			}
			if mode == "cancel" {
				if !errors.Is(err, context.Canceled) || code != 1 {
					t.Fatalf("expected job cancellation, got %v / %d", err, code)
				}
			} else if err != nil || (mode == "normal" && code != 0) {
				t.Fatalf("unexpected driver or worker failure: %v / %d", err, code)
			}
		})
	}
}
