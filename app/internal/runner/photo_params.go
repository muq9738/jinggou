package runner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/photoset"
	"github.com/muq9738/jinggou/app/internal/process"
)

func (e *Exec) photoParams(ctx context.Context, spec jobs.Spec, sink jobs.Sink) (jobs.Result, error) {
	failed := jobs.Result{ExitCode: 1}
	features := e.Features()
	if !features.PhotoParams {
		return failed, errors.New("当前转换器不支持图片补参")
	}
	parent := filepath.Dir(spec.Output)
	if err := os.MkdirAll(parent, 0755); err != nil {
		return failed, err
	}
	// Only the positioned photos of the main drone camera are prepared, so Terra and photo
	// reconstruction receive one flight and the gimbal check reads a drone photo.
	sel, err := photoset.Choose(spec.Input)
	if err != nil {
		return failed, err
	}
	input := spec.Input
	if len(sel.Excluded) > 0 {
		linked, err := os.MkdirTemp(parent, ".photo-params-input-")
		if err != nil {
			return failed, fmt.Errorf("创建选片目录失败：%w", err)
		}
		defer os.RemoveAll(linked)
		if err := sel.Link(linked); err != nil {
			return failed, err
		}
		input = linked
		sink.Log("warn", fmt.Sprintf("选用 %s 的 %d 张照片，排除 %d 张：%s", sel.Camera, len(sel.Kept), len(sel.Excluded), photoset.Summary(sel.Excluded)))
	}
	stage, err := os.MkdirTemp(parent, ".photo-params-")
	if err != nil {
		return failed, fmt.Errorf("创建补参暂存目录失败：%w", err)
	}
	defer os.RemoveAll(stage)
	args := []string{"--photo-params", input, stage, spec.Output}
	if spec.ForceGimbal {
		args = append(args, "--force-gimbal")
	}
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := process.CommandContext(child, features.Path, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return failed, err
	}
	if err = cmd.Start(); err != nil {
		return failed, fmt.Errorf("启动图片补参转换器失败：%w", err)
	}
	mode := "按首张照片判断是否补偿云台角"
	if spec.ForceGimbal {
		mode = "强制补偿云台角"
	}
	sink.Log("info", "开始图片补参，"+mode)
	var report json.RawMessage
	var completed string
	scanner := bufio.NewScanner(pipe)
	for scanner.Scan() {
		var msg struct {
			Done, Total         int
			ReportPath, Message string
			Summary             struct{ Total, Compensated int }
		}
		if err = json.Unmarshal(scanner.Bytes(), &msg); err != nil {
			break
		}
		if msg.ReportPath != "" {
			report = append(json.RawMessage(nil), scanner.Bytes()...)
			completed = fmt.Sprintf("已发布 %d 张建模照片，其中 %d 张补写云台角；POS 和补参报告已保存", msg.Summary.Total, msg.Summary.Compensated)
			continue
		}
		if msg.Message != "" {
			sink.Log("info", msg.Message)
		}
		sink.Progress(jobs.Progress{Stage: "photo-params", Done: msg.Done, Total: msg.Total, Unit: "photos", Source: "native"})
	}
	if err == nil {
		err = scanner.Err()
	}
	if err != nil {
		cancel()
	}
	waitErr := cmd.Wait()
	if ctx.Err() != nil {
		return failed, ctx.Err()
	}
	if err != nil {
		return failed, fmt.Errorf("读取补参进度失败：%w %s", err, strings.TrimSpace(stderr.String()))
	}
	if waitErr != nil {
		failed.ExitCode = cmd.ProcessState.ExitCode()
		return failed, fmt.Errorf("图片补参失败（%w）：%s", waitErr, strings.TrimSpace(stderr.String()))
	}
	if len(report) == 0 {
		return failed, errors.New("图片补参未返回结果")
	}
	for _, name := range []string{"uav-report.json", "POS_residual_of_camera.csv"} {
		info, err := os.Stat(filepath.Join(stage, name))
		if err != nil {
			return failed, fmt.Errorf("检查补参产物失败：%w", err)
		}
		if !info.Mode().IsRegular() || info.Size() == 0 {
			return failed, fmt.Errorf("补参产物为空或不是文件：%s", name)
		}
	}
	if report, err = recordSelection(report, filepath.Join(stage, "uav-report.json"), spec.Input, sel); err != nil {
		return failed, fmt.Errorf("写入选片结果失败：%w", err)
	}
	if err := jobs.PublishDirectory(stage, spec.Output); err != nil {
		return failed, fmt.Errorf("发布补参输出目录失败：%w", err)
	}
	sink.Log("info", completed)
	return jobs.Result{Report: report}, nil
}

// selectionReport is the photo selection recorded in the job report and uav-report.json.
type selectionReport struct {
	Camera   string              `json:"camera"`
	Photos   int                 `json:"photos"`
	Excluded []photoset.Excluded `json:"excluded"`
}

// recordSelection adds the selection to both reports. The native processor may have read the
// photos through a folder of links; file paths are pointed back at the original folder.
func recordSelection(report json.RawMessage, detailsPath, input string, sel photoset.Selection) (json.RawMessage, error) {
	view := selectionReport{Camera: sel.Camera, Photos: len(sel.Kept), Excluded: sel.Excluded}
	if view.Excluded == nil {
		view.Excluded = []photoset.Excluded{}
	}
	decode := func(data []byte) (map[string]any, error) {
		var v map[string]any
		dec := json.NewDecoder(bytes.NewReader(data))
		dec.UseNumber() // keep coordinates and counts exactly as written
		return v, dec.Decode(&v)
	}
	result, err := decode(report)
	if err != nil {
		return nil, err
	}
	result["inputDir"], result["selection"] = input, view
	out, err := json.Marshal(result)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(detailsPath)
	if err != nil {
		return nil, err
	}
	details, err := decode(data)
	if err != nil {
		return nil, err
	}
	details["inputDir"], details["selection"] = input, view
	files, _ := details["files"].([]any)
	for _, f := range files {
		if row, ok := f.(map[string]any); ok {
			if rel, ok := row["relativePath"].(string); ok {
				row["filePath"] = filepath.Join(input, rel)
			}
		}
	}
	if data, err = json.MarshalIndent(details, "", "  "); err != nil {
		return nil, err
	}
	return out, os.WriteFile(detailsPath, data, 0o644)
}
