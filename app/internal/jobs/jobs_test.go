package jobs

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

type fakeRunner struct {
	mu           sync.Mutex
	calls        int
	release      chan struct{}
	beforeEvents chan struct{}
	fail         error
	report       json.RawMessage
}

func (f *fakeRunner) Convert(ctx context.Context, spec Spec, control Control, sink Sink) (Result, error) {
	f.mu.Lock()
	f.calls++
	f.mu.Unlock()
	if f.beforeEvents != nil {
		select {
		case <-f.beforeEvents:
		case <-ctx.Done():
			return Result{}, ctx.Err()
		}
	}
	sink.Log("info", "开始转换 "+spec.Input)
	sink.Progress(Progress{Stage: "convert", Done: 1, Total: 2, Unit: "files", Source: "converter"})
	if f.release != nil {
		select {
		case <-f.release:
		case <-ctx.Done():
			return Result{}, ctx.Err()
		}
	}
	sink.Log("info", "完成")
	return Result{ExitCode: 0, Report: f.report}, f.fail
}

func (f *fakeRunner) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

func newInput(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "metadata.xml"), []byte("<ModelMetadata/>"), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func waitFor(t *testing.T, manager *Manager, id string, want State) Job {
	t.Helper()
	events, unsubscribe, err := manager.Subscribe(id)
	if err != nil {
		t.Fatal(err)
	}
	defer unsubscribe()
	timeout := time.NewTimer(5 * time.Second)
	defer timeout.Stop()
	for {
		job, err := manager.Get(id)
		if err != nil {
			t.Fatal(err)
		}
		if job.State == want {
			return job
		}
		select {
		case <-events:
		case <-timeout.C:
			t.Fatalf("等待状态 %s 超时，当前为 %s（%s）", want, job.State, job.Error)
		}
	}
}

func TestSubmitValidatesInputs(t *testing.T) {
	input := newInput(t)
	filled := t.TempDir()
	if err := os.WriteFile(filepath.Join(filled, "x.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	manager, err := New(Config{Runner: &fakeRunner{}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	parent := t.TempDir()
	nestedInput := filepath.Join(parent, "sub")
	if err := os.MkdirAll(nestedInput, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(nestedInput, "metadata.xml"), []byte("<ModelMetadata/>"), 0o644); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name   string
		spec   Spec
		expect string
	}{
		{"缺少输入", Spec{Output: filepath.Join(t.TempDir(), "out")}, "缺少输入目录"},
		{"缺少输出", Spec{Input: input}, "缺少输出目录"},
		{"输入不存在", Spec{Input: filepath.Join(t.TempDir(), "missing"), Output: filepath.Join(t.TempDir(), "out")}, "输入目录不可用"},
		{"输出非空", Spec{Input: input, Output: filled}, "输出目录必须为空"},
		{"输出与输入相同", Spec{Input: input, Output: input}, "不能与输入目录相同"},
		{"输出包含输入", Spec{Input: nestedInput, Output: parent}, "不能包含输入目录"},
		{"线程过多", Spec{Input: input, Output: filepath.Join(t.TempDir(), "out"), Threads: 100}, "线程数不能超过"},
		{"高斯档位", Spec{Type: Gaussian, Input: input, Output: t.TempDir(), Quality: "typo"}, "高斯质量"},
		{"高斯覆盖", Spec{Type: Gaussian, Input: input, Output: filled, Overwrite: true}, "不接受"},
		{"高斯输出在原片内", Spec{Type: Gaussian, Input: input, Output: filepath.Join(input, "result")}, "独立"},
	}
	for _, test := range cases {
		_, err := manager.Submit(test.spec)
		if err == nil || !strings.Contains(err.Error(), test.expect) {
			t.Fatalf("%s：期望错误包含 %q，实际 %v", test.name, test.expect, err)
		}
	}
	if len(manager.List()) != 0 {
		t.Fatal("校验失败不应留下任务")
	}
}

func TestJobRunsToSuccessAndStreamsLogs(t *testing.T) {
	input := newInput(t)
	report := json.RawMessage(`{"files":2,"glbs":1}`)
	runner := &fakeRunner{report: report}
	manager, err := New(Config{Runner: runner})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	job, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "out"), Threads: 2})
	if err != nil {
		t.Fatal(err)
	}
	done := waitFor(t, manager, job.ID, StateSucceeded)
	if done.StartedAt == nil || done.FinishedAt == nil {
		t.Fatal("成功任务应记录开始与结束时间")
	}
	if done.ExitCode == nil || *done.ExitCode != 0 {
		t.Fatalf("退出码应为 0，实际 %v", done.ExitCode)
	}
	if string(done.Report) != string(report) {
		t.Fatalf("报告未保存：%s", done.Report)
	}
	if done.Spec.Threads != 2 || !filepath.IsAbs(done.Spec.Input) {
		t.Fatalf("参数未规范化：%+v", done.Spec)
	}

	lines, sequence, err := manager.Logs(job.ID, 0, 100)
	if err != nil {
		t.Fatal(err)
	}
	if len(lines) < 3 {
		t.Fatalf("日志过少：%d", len(lines))
	}
	for i, line := range lines {
		if i > 0 && line.Seq <= lines[i-1].Seq {
			t.Fatal("日志序号必须递增")
		}
	}
	// 只取新行：游标应跳过已有日志。
	rest, _, err := manager.Logs(job.ID, sequence, 100)
	if err != nil {
		t.Fatal(err)
	}
	if len(rest) != 0 {
		t.Fatalf("cursor 之后的日志应为空，实际 %d", len(rest))
	}
}

func TestCancelRunningJob(t *testing.T) {
	input := newInput(t)
	runner := &fakeRunner{release: make(chan struct{})}
	manager, err := New(Config{Runner: runner})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	job, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "out")})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, job.ID, StateRunning)
	if err := manager.Cancel(job.ID); err != nil {
		t.Fatal(err)
	}
	canceled := waitFor(t, manager, job.ID, StateCanceled)
	if canceled.Error == "" {
		t.Fatal("取消后应记录原因")
	}
	if err := manager.Cancel(job.ID); err == nil {
		t.Fatal("已结束任务再次取消应报错")
	}
}

func TestDefaultParallelLimit(t *testing.T) {
	previous := runtime.GOMAXPROCS(4)
	t.Cleanup(func() { runtime.GOMAXPROCS(previous) })
	for _, tc := range []struct{ cpus, limit int }{{2, 1}, {4, 2}, {10, 2}} {
		runtime.GOMAXPROCS(tc.cpus)
		manager, err := New(Config{Runner: &fakeRunner{}})
		if err != nil {
			t.Fatal(err)
		}
		limit := manager.MaxParallel()
		manager.Close()
		if limit != tc.limit {
			t.Fatalf("with %d CPUs: got %d parallel jobs, want %d", tc.cpus, limit, tc.limit)
		}
	}
}

func TestParallelJobsReserveOutput(t *testing.T) {
	runner := &fakeRunner{release: make(chan struct{})}
	manager, err := New(Config{Runner: runner, MaxParallel: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	input, dir := newInput(t), t.TempDir()
	for _, name := range []string{"a", "b"} {
		job, err := manager.Submit(Spec{Input: input, Output: filepath.Join(dir, name)})
		if err != nil {
			t.Fatal(err)
		}
		waitFor(t, manager, job.ID, StateRunning)
	}
	for _, output := range []string{filepath.Join(dir, "a"), filepath.Join(dir, "a", "child")} {
		if _, err := manager.Submit(Spec{Input: input, Output: output}); err == nil {
			t.Fatalf("accepted overlapping output %s", output)
		}
	}
	third, err := manager.Submit(Spec{Input: input, Output: filepath.Join(dir, "c")})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, third.ID, StateQueued)
	close(runner.release)
	waitFor(t, manager, third.ID, StateSucceeded)
}

func TestMaxParallelQueuesSecondJob(t *testing.T) {
	input := newInput(t)
	runner := &fakeRunner{release: make(chan struct{})}
	manager, err := New(Config{Runner: runner, MaxParallel: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	first, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "a")})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, first.ID, StateRunning)
	second, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "b")})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, second.ID, StateQueued)
	close(runner.release)
	waitFor(t, manager, first.ID, StateSucceeded)
	waitFor(t, manager, second.ID, StateSucceeded)
}

func TestQueuedJobCanBeCanceled(t *testing.T) {
	input := newInput(t)
	runner := &fakeRunner{release: make(chan struct{})}
	manager, err := New(Config{Runner: runner, MaxParallel: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	first, _ := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "a")})
	waitFor(t, manager, first.ID, StateRunning)
	second, _ := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "b")})
	waitFor(t, manager, second.ID, StateQueued)
	if err := manager.Cancel(second.ID); err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, second.ID, StateCanceled)
	close(runner.release)
	waitFor(t, manager, first.ID, StateSucceeded)
	if runner.count() != 1 {
		t.Fatalf("取消的排队任务不应执行，实际调用 %d 次", runner.count())
	}
}

func TestTerminalJobsReleaseLogFiles(t *testing.T) {
	input := newInput(t)
	runner := &fakeRunner{release: make(chan struct{})}
	manager, err := New(Config{DataDir: t.TempDir(), Runner: runner, MaxParallel: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	first, _ := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "a")})
	waitFor(t, manager, first.ID, StateRunning)
	second, _ := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "b")})
	waitFor(t, manager, second.ID, StateQueued)
	if err := manager.Cancel(second.ID); err != nil {
		t.Fatal(err)
	}
	close(runner.release)
	waitFor(t, manager, first.ID, StateSucceeded)
	manager.mu.Lock()
	defer manager.mu.Unlock()
	for _, id := range []string{first.ID, second.ID} {
		if manager.records[id].log != nil {
			t.Fatalf("任务 %s 结束后仍占用日志文件", id)
		}
	}
	// 终态后的补充日志仍能写入并持久化。
	line := manager.appendLocked(manager.records[first.ID], "info", "补充日志")
	log := manager.records[first.ID].log
	if log == nil {
		t.Fatal("终态后写日志应重新打开文件")
	}
	log.Close()
	manager.records[first.ID].log = nil
	persisted, err := readLogFile(filepath.Join(manager.cfg.DataDir, "logs", first.ID+".log"))
	if err != nil || len(persisted) == 0 || persisted[len(persisted)-1].Seq != line.Seq {
		t.Fatalf("补充日志未持久化：%v %+v", err, persisted)
	}
}

func TestFailureReasonIsRecordedInLogs(t *testing.T) {
	reason := "第 2/3 张「损坏.jpg」解析照片元数据失败：JPEG 文件头无效"
	manager, err := New(Config{Runner: &fakeRunner{fail: errors.New(reason)}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	job, err := manager.Submit(Spec{Input: newInput(t), Output: filepath.Join(t.TempDir(), "out")})
	if err != nil {
		t.Fatal(err)
	}
	failed := waitFor(t, manager, job.ID, StateFailed)
	lines, _, err := manager.Logs(job.ID, 0, 100)
	if err != nil || len(lines) == 0 {
		t.Fatalf("读取失败日志：%v，行数 %d", err, len(lines))
	}
	last := lines[len(lines)-1]
	if last.Level != "error" || last.Text != reason || last.Text != failed.Error {
		t.Fatalf("任务错误与日志不一致：%+v，%q", last, failed.Error)
	}
}

func TestStateSurvivesRestartAndInterruptedJobsFail(t *testing.T) {
	dataDir := t.TempDir()
	input := newInput(t)
	manager, err := New(Config{DataDir: dataDir, Runner: &fakeRunner{}, Now: time.Now})
	if err != nil {
		t.Fatal(err)
	}
	job, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "out")})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, manager, job.ID, StateSucceeded)
	manager.Close()

	// 模拟进程异常退出：索引里留下 running，重启后必须标记失败。
	indexPath := filepath.Join(dataDir, "jobs.json")
	bytes, err := os.ReadFile(indexPath)
	if err != nil {
		t.Fatal(err)
	}
	var stored persisted
	if err := json.Unmarshal(bytes, &stored); err != nil {
		t.Fatal(err)
	}
	stored.Jobs = append(stored.Jobs, Job{
		ID: "interrupted", Spec: Spec{Input: input, Output: filepath.Join(t.TempDir(), "w")},
		State: StateRunning, CreatedAt: time.Now(),
	})
	bytes, _ = json.Marshal(stored)
	if err := os.WriteFile(indexPath, bytes, 0o644); err != nil {
		t.Fatal(err)
	}

	restored, err := New(Config{DataDir: dataDir, Runner: &fakeRunner{}})
	if err != nil {
		t.Fatal(err)
	}
	defer restored.Close()
	saved, err := restored.Get(job.ID)
	if err != nil || saved.State != StateSucceeded {
		t.Fatalf("已完成任务应恢复：%+v %v", saved, err)
	}
	lines, _, err := restored.Logs(job.ID, 0, 100)
	if err != nil || len(lines) == 0 {
		t.Fatalf("重启后应能查询历史日志：%v %d", err, len(lines))
	}
	dead, err := restored.Get("interrupted")
	if err != nil || dead.State != StateFailed || !strings.Contains(dead.Error, "服务重启") {
		t.Fatalf("中断任务应标记失败：%+v %v", dead, err)
	}
	lines, _, err = restored.Logs(dead.ID, 0, 100)
	if err != nil || len(lines) != 1 || lines[0].Level != "error" || lines[0].Text != dead.Error {
		t.Fatalf("中断原因未写入日志：%+v %v", lines, err)
	}
}

func TestPreviewSpecSurvivesNormalizationAndJobsJSON(t *testing.T) {
	dataDir := t.TempDir()
	input := newInput(t)
	manager, err := New(Config{DataDir: dataDir, Runner: &fakeRunner{}, Now: time.Now})
	if err != nil {
		t.Fatal(err)
	}
	submitted, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "out"), Preview: true})
	if err != nil {
		manager.Close()
		t.Fatal(err)
	}
	if !submitted.Spec.Preview {
		t.Fatal("规范化丢失了 preview 参数")
	}
	done := waitFor(t, manager, submitted.ID, StateSucceeded)
	if !done.Spec.Preview {
		t.Fatal("完成状态丢失了 preview 参数")
	}
	raw, err := os.ReadFile(filepath.Join(dataDir, "jobs.json"))
	if err != nil {
		manager.Close()
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"preview": true`) {
		manager.Close()
		t.Fatalf("jobs.json 未持久化 preview：%s", raw)
	}
	manager.Close()

	restored, err := New(Config{DataDir: dataDir, Runner: &fakeRunner{}, Now: time.Now})
	if err != nil {
		t.Fatal(err)
	}
	defer restored.Close()
	saved, err := restored.Get(submitted.ID)
	if err != nil || !saved.Spec.Preview {
		t.Fatalf("重启后 preview 参数未恢复：%+v %v", saved, err)
	}
}

func TestSubscribeReceivesStateAndLogs(t *testing.T) {
	input := newInput(t)
	beforeEvents := make(chan struct{})
	manager, err := New(Config{Runner: &fakeRunner{report: json.RawMessage(`{}`), beforeEvents: beforeEvents}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	job, err := manager.Submit(Spec{Input: input, Output: filepath.Join(t.TempDir(), "out")})
	if err != nil {
		t.Fatal(err)
	}
	channel, unsubscribe, err := manager.Subscribe(job.ID)
	if err != nil {
		t.Fatal(err)
	}
	defer unsubscribe()
	// 先订阅再允许 fake runner 发事件，避免快机器上任务早于订阅完成。
	close(beforeEvents)

	kinds := map[string]int{}
	deadline := time.After(5 * time.Second)
	for {
		select {
		case notification := <-channel:
			kinds[notification.Kind]++
			if notification.Kind == "state" && notification.Job.State == StateSucceeded {
				if kinds["log"] == 0 || kinds["progress"] == 0 {
					t.Fatalf("应收到日志与进度，实际 %v", kinds)
				}
				return
			}
		case <-deadline:
			t.Fatalf("等待成功通知超时，已收到 %v", kinds)
		}
	}
}

func TestConcurrentLogsKeepSubscriptionOrder(t *testing.T) {
	manager, err := New(Config{Runner: &fakeRunner{beforeEvents: make(chan struct{})}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	job, err := manager.Submit(Spec{Input: newInput(t), Output: filepath.Join(t.TempDir(), "out")})
	if err != nil {
		t.Fatal(err)
	}
	running := waitFor(t, manager, job.ID, StateRunning)
	events, unsubscribe, err := manager.Subscribe(job.ID)
	if err != nil {
		t.Fatal(err)
	}
	defer unsubscribe()
	manager.mu.Lock()
	rec := manager.records[job.ID]
	manager.mu.Unlock()
	start := make(chan struct{})
	var writes sync.WaitGroup
	for i := 0; i < 32; i++ {
		writes.Add(1)
		go func() {
			defer writes.Done()
			<-start
			manager.log(rec, "info", "concurrent subprocess log")
		}()
	}
	close(start)
	writes.Wait()
	previous := running.Sequence
	for i := 0; i < 32; i++ {
		select {
		case event := <-events:
			if event.Kind != "log" || event.Line == nil || event.Line.Seq != previous+1 {
				t.Fatalf("log notifications arrived out of order: previous=%d event=%+v", previous, event)
			}
			previous = event.Line.Seq
		case <-time.After(5 * time.Second):
			t.Fatal("missing concurrent log notification")
		}
	}
}

func TestNotFound(t *testing.T) {
	manager, err := New(Config{Runner: &fakeRunner{}})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()
	if _, err := manager.Get("nope"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("期望 ErrNotFound，实际 %v", err)
	}
	if _, _, err := manager.Logs("nope", 0, 10); !errors.Is(err, ErrNotFound) {
		t.Fatalf("期望 ErrNotFound，实际 %v", err)
	}
	if err := manager.Cancel("nope"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("期望 ErrNotFound，实际 %v", err)
	}
	if _, _, err := manager.Subscribe("nope"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("期望 ErrNotFound，实际 %v", err)
	}
}

func TestOverwriteClearsExistingOutputAndEnforcesGuards(t *testing.T) {
	input := newInput(t)
	runner := &fakeRunner{release: make(chan struct{})}
	manager, err := New(Config{Runner: runner})
	if err != nil {
		t.Fatal(err)
	}
	defer manager.Close()

	// 1. Overwrite 拒绝覆盖输入目录本身或包含输入目录的父目录，且不删除任何源文件。
	if _, err := manager.Submit(Spec{Input: input, Output: input, Overwrite: true}); err == nil || !strings.Contains(err.Error(), "不能与输入目录相同") {
		t.Fatalf("期望拒绝覆盖输入目录，实际 %v", err)
	}
	if _, err := manager.Submit(Spec{Input: input, Output: filepath.Dir(input), Overwrite: true}); err == nil || !strings.Contains(err.Error(), "不能包含输入目录") {
		t.Fatalf("期望拒绝覆盖父目录，实际 %v", err)
	}
	if _, err := os.Stat(filepath.Join(input, "metadata.xml")); err != nil {
		t.Fatalf("源文件不应被删除：%v", err)
	}

	// 2. Overwrite 拒绝覆盖普通文件。
	regularFile := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(regularFile, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := manager.Submit(Spec{Input: input, Output: regularFile, Overwrite: true}); err == nil || !strings.Contains(err.Error(), "不是目录") {
		t.Fatalf("期望拒绝覆盖普通文件，实际 %v", err)
	}
	if data, err := os.ReadFile(regularFile); err != nil || string(data) != "keep" {
		t.Fatalf("普通文件不应被改动：%q %v", string(data), err)
	}

	// 3. Overwrite 拒绝覆盖符号链接，且不删除链接目标内容。
	symlinkTarget := filepath.Join(t.TempDir(), "target")
	if err := os.MkdirAll(symlinkTarget, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(symlinkTarget, "keep.txt"), []byte("safe"), 0o644); err != nil {
		t.Fatal(err)
	}
	symlinkPath := filepath.Join(t.TempDir(), "link-out")
	if err := os.Symlink(symlinkTarget, symlinkPath); err == nil {
		if _, err := manager.Submit(Spec{Input: input, Output: symlinkPath, Overwrite: true}); err == nil || !strings.Contains(err.Error(), "符号链接") {
			t.Fatalf("期望拒绝覆盖符号链接，实际 %v", err)
		}
		if data, err := os.ReadFile(filepath.Join(symlinkTarget, "keep.txt")); err != nil || string(data) != "safe" {
			t.Fatalf("符号链接目标不应被删除：%q %v", string(data), err)
		}
	}

	// 4. 非空子目录（模拟 input/out 重跑）应被同步清空，且不破坏同级输入文件。
	output := filepath.Join(input, "out")
	if err := os.MkdirAll(filepath.Join(output, "Block"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(output, "tileset.json"), []byte(`{"stale":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(output, "Block", "old.glb"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	job, err := manager.Submit(Spec{Input: input, Output: output, Overwrite: true})
	if err != nil {
		t.Fatalf("允许覆盖时提交失败：%v", err)
	}
	// Submit 返回前旧产物必须已清空，避免上游按 tileset.json 轮询时误判完成。
	if _, err := os.Stat(filepath.Join(output, "tileset.json")); !os.IsNotExist(err) {
		t.Fatalf("提交返回后旧 tileset.json 仍存在：%v", err)
	}
	if _, err := os.Stat(filepath.Join(input, "metadata.xml")); err != nil {
		t.Fatalf("清空 out 不应影响父目录输入文件：%v", err)
	}

	// 5. 进行中的任务占用同一输出目录时，后续覆盖请求应被拒绝。
	waitFor(t, manager, job.ID, StateRunning)
	if _, err := manager.Submit(Spec{Input: input, Output: output, Overwrite: true}); err == nil || !strings.Contains(err.Error(), "进行中的任务占用") {
		t.Fatalf("期望拒绝覆盖正在运行任务的输出目录，实际 %v", err)
	}
	close(runner.release)
	waitFor(t, manager, job.ID, StateSucceeded)
}

func TestInferTaskName(t *testing.T) {
	cases := []struct {
		name   string
		input  string
		output string
		want   string
	}{
		{
			name:   "大疆智图默认 out 输出目录提取项目名",
			input:  `D:\无人机倾斜摄影成果模型流程\PCGSPRO_1747384429\operator@example.com\11月23号测区_002\models\pc\0\terra_osgbs`,
			output: `D:\无人机倾斜摄影成果模型流程\PCGSPRO_1747384429\operator@example.com\11月23号测区_002\models\pc\0\terra_osgbs\out`,
			want:   "11月23号测区_002",
		},
		{
			name:   "大疆智图自动补全 terra_osgbs-3dtiles 提取项目名",
			input:  `D:\PCGSPRO\user\11月23号测区_002\models\pc\0\terra_osgbs`,
			output: `D:\PCGSPRO\user\11月23号测区_002\models\pc\0\terra_osgbs-3dtiles`,
			want:   "11月23号测区_002",
		},
		{
			name:   "独立盘符根目录 out 从输入路径回溯项目名",
			input:  `D:\PCGSPRO\user\11月23号测区_002\models\pc\0\terra_osgbs`,
			output: `E:\out`,
			want:   "11月23号测区_002",
		},
		{
			name:   "自定义有意义的输出目录名直接保留",
			input:  `/data/osgb/campus`,
			output: `/data/tiles/campus-3dtiles`,
			want:   "campus-3dtiles",
		},
		{
			name:   "索引 osgb 文件输入 + 通用 out 目录",
			input:  `/data/Hangzhou_Station/Data/Tile_001.osgb`,
			output: `/data/Hangzhou_Station/Data/out`,
			want:   "Hangzhou_Station",
		},
		{
			name:   "外部调用照片建模跳过 photos 和 jinggou_out 提取项目名",
			input:  `D:\DroneSurvey\downloads\survey_261209_001-prepared-68747c96c13740989fc4897f8646060d\photos`,
			output: `D:\无人机倾斜摄影成果模型流程\PCGSPRO_1783907016\operator@example.com\survey_261209_001\models\pc\0\jinggou_out`,
			want:   "survey_261209_001",
		},
		{
			name:   "补参目录输入 + 通用输出名去除 prepared 哈希后缀",
			input:  `D:\DroneSurvey\downloads\red-house-sample_1211-prepared-ae2375e0f91c475c9e1b69c4e7ca3d25\photos`,
			output: `D:\out\mesh`,
			want:   "red-house-sample_1211",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := InferTaskName(tc.input, tc.output); got != tc.want {
				t.Fatalf("InferTaskName(%q, %q) = %q, want %q", tc.input, tc.output, got, tc.want)
			}
		})
	}
}

func TestBalancedGaussianPreservesTerrainChoice(t *testing.T) {
	spec := Spec{Type: Gaussian, Quality: "balanced", DisableTerrain: true, Input: t.TempDir(), Output: t.TempDir()}
	got, err := normalize(spec)
	if err != nil || got.Quality != spec.Quality || !got.DisableTerrain {
		t.Fatalf("invalid normalized photo job: %+v, %v", got, err)
	}
	spec.Type, spec.Quality = PhotoParams, ""
	if _, err = normalize(spec); err == nil {
		t.Fatal("other tools must reject Gaussian terrain options")
	}
}

func TestMeshAcceptsMP4AndTextureEnhanceOptions(t *testing.T) {
	mp4 := filepath.Join(t.TempDir(), "DJI_0037.MP4")
	if err := os.WriteFile(mp4, []byte("mp4"), 0644); err != nil {
		t.Fatal(err)
	}
	got, err := normalize(Spec{
		Type:           Gaussian,
		GaussianEngine: GaussianMesh,
		TextureEnhance: TextureEnhanceUpscale,
		Input:          mp4,
		Output:         filepath.Join(t.TempDir(), "out"),
	})
	if err != nil {
		t.Fatalf("mesh MP4 spec should be accepted: %v", err)
	}
	if got.Name != "DJI_0037" || got.TextureEnhance != TextureEnhanceUpscale {
		t.Fatalf("unexpected normalized MP4 mesh spec: %+v", got)
	}
	// Non-mesh engines must reject MP4 input.
	for _, engine := range []string{GaussianBrush, GaussianCUDA, GaussianOpenMVS, ""} {
		if _, err := normalize(Spec{Type: Gaussian, GaussianEngine: engine, Input: mp4, Output: t.TempDir()}); err == nil {
			t.Fatalf("engine %q must reject MP4 input", engine)
		}
	}
	// SuperResolution / Overwrite stay rejected to keep geometry on original frames.
	if _, err := normalize(Spec{Type: Gaussian, GaussianEngine: GaussianMesh, SuperResolution: true, Input: mp4, Output: t.TempDir()}); err == nil {
		t.Fatal("mesh MP4 must reject SuperResolution")
	}
	// Invalid textureEnhance value or non-mesh engine must be rejected.
	if _, err := normalize(Spec{Type: Gaussian, GaussianEngine: GaussianMesh, TextureEnhance: "magic", Input: t.TempDir(), Output: t.TempDir()}); err == nil {
		t.Fatal("unknown textureEnhance must fail")
	}
	if _, err := normalize(Spec{Type: Gaussian, GaussianEngine: GaussianBrush, TextureEnhance: TextureEnhanceStandard, Input: t.TempDir(), Output: t.TempDir()}); err == nil {
		t.Fatal("brush engine must reject textureEnhance")
	}
}
