package api

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/runner"
)

// floodRunner 在放行前后各写入大量日志，用于验证事件流不会漏行。
type floodRunner struct {
	before, after int
	started       chan struct{}
	release       chan struct{}
}

func (f *floodRunner) Convert(ctx context.Context, _ jobs.Spec, _ jobs.Control, sink jobs.Sink) (jobs.Result, error) {
	padding := strings.Repeat("x", 1024)
	for i := 0; i < f.before; i++ {
		sink.Log("info", padding)
	}
	close(f.started)
	select {
	case <-f.release:
	case <-ctx.Done():
		return jobs.Result{}, ctx.Err()
	}
	for i := 0; i < f.after; i++ {
		sink.Log("info", padding)
	}
	return jobs.Result{Report: json.RawMessage(`{}`)}, nil
}

func TestEventsStreamReplaysEveryLineAndTerminalState(t *testing.T) {
	flood := &floodRunner{before: 7000, after: 9000, started: make(chan struct{}), release: make(chan struct{})}
	manager, err := jobs.New(jobs.Config{Runner: flood})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(manager.Close)
	server, err := New(Options{Manager: manager, Runner: stubFeatures{features: runner.Features{Available: true}}})
	if err != nil {
		t.Fatal(err)
	}
	server.eventResync = 50 * time.Millisecond
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/jobs/{id}/events", server.handleEvents)
	httpServer := httptest.NewServer(mux)
	t.Cleanup(httpServer.Close)

	job, err := manager.Submit(jobs.Spec{Input: sampleInput(t), Output: filepath.Join(t.TempDir(), "out")})
	if err != nil {
		t.Fatal(err)
	}
	<-flood.started

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	request, _ := http.NewRequestWithContext(ctx, http.MethodGet, httpServer.URL+"/api/jobs/"+job.ID+"/events?after=0", nil)
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	// 先放行大量日志、暂不读取，迫使服务端写阻塞、订阅缓冲溢出。
	close(flood.release)
	time.Sleep(300 * time.Millisecond)

	scanner := bufio.NewScanner(response.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var kind string
	var last int64
	var final jobs.State
	for scanner.Scan() {
		line := scanner.Text()
		switch {
		case strings.HasPrefix(line, "event: "):
			kind = strings.TrimPrefix(line, "event: ")
		case strings.HasPrefix(line, "data: "):
			var notification jobs.Notification
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &notification); err != nil {
				t.Fatal(err)
			}
			if kind == "log" {
				if notification.Line.Seq != last+1 {
					t.Fatalf("日志序号不连续：%d 之后收到 %d", last, notification.Line.Seq)
				}
				last = notification.Line.Seq
			}
			if kind == "state" {
				final = notification.Job.State
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("事件流未正常结束：%v", err)
	}
	finished, _ := manager.Get(job.ID)
	if final != jobs.StateSucceeded || last != finished.Sequence {
		t.Fatalf("事件流应以终态结束并覆盖全部日志：state=%s last=%d want=%d", final, last, finished.Sequence)
	}
}
