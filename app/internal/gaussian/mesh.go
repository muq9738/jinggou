package gaussian

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/process"
	"github.com/muq9738/jinggou/app/internal/videoframes"
)

type meshRuntime struct {
	openMVSBin string
	colmap     string
	texrecon   string
	meshPolish string
}

func (r Runtime) MeshError() string { return r.meshError }

func hasOpenMVSMeshBinaries(dir string) (bool, string) {
	if dir == "" {
		return false, "未配置 OpenMVS 目录"
	}
	suffix := ""
	if runtime.GOOS == "windows" {
		suffix = ".exe"
	}
	for _, name := range []string{"InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh"} {
		p := filepath.Join(dir, name+suffix)
		info, err := os.Stat(p)
		if err != nil || !info.Mode().IsRegular() {
			return false, "OpenMVS 目录缺少 " + name + suffix
		}
	}
	return true, ""
}

func discoverMesh(_ context.Context, bin, dataDir string, cfg RuntimeSettings) (*meshRuntime, string) {
	openmvsDir := resolveOpenMVSBin(bin, dataDir, cfg)
	if ok, reason := hasOpenMVSMeshBinaries(openmvsDir); !ok {
		if openmvsDir == "" {
			return nil, "请在「引擎管理」中一键下载 OpenMVS v2.4.0 CUDA（外置独立进程），以启用实景网格（Mesh 3D Tiles）建模。"
		}
		return nil, reason + "，请检查 OpenMVS 目录。"
	}
	colmapExe := resolveColmapPath(bin, dataDir, cfg)
	texreconExe := resolveTexreconPath(bin, dataDir, cfg)
	polishExe := resolveMeshPolishPath(bin, dataDir, cfg)

	// Allow fallback to OpenMVS TextureMesh only when TextureMesh exists in openmvsDir.
	if texreconExe == "" {
		suffix := ""
		if runtime.GOOS == "windows" {
			suffix = ".exe"
		}
		tm := filepath.Join(openmvsDir, "TextureMesh"+suffix)
		if info, err := os.Stat(tm); err != nil || !info.Mode().IsRegular() {
			return nil, "未找到 texrecon（BSD-3 贴图器）或 OpenMVS TextureMesh，请在引擎管理中导入 texrecon 工具包。"
		}
	}

	return &meshRuntime{
		openMVSBin: openmvsDir,
		colmap:     colmapExe,
		texrecon:   texreconExe,
		meshPolish: polishExe,
	}, ""
}

type meshVideoSource struct {
	Input      string `json:"input"`
	Count      int    `json:"count"`
	Width      int    `json:"width"`
	Height     int    `json:"height"`
	Positioned int    `json:"positioned"`
	Relative   int    `json:"relative,omitempty"`
	Tracked    int    `json:"tracked,omitempty"`
}

func (r Runtime) reconstructMesh(ctx context.Context, spec jobs.Spec, sink jobs.Sink, work string, stage func(string)) error {
	m := r.mesh
	if m == nil {
		return codedErr("be.mesh.notReady", "实景网格（Mesh 3D Tiles）运行环境未就绪", nil, nil)
	}
	work, err := filepath.Abs(work)
	if err != nil {
		return err
	}
	quality := spec.Quality
	if quality == "" {
		quality = "standard"
	}
	p, ok := meshPresets[quality]
	if !ok {
		return fmt.Errorf("未知网格质量 %q", quality)
	}
	inputDir := spec.Input
	var extractDuration time.Duration
	var videoSource *meshVideoSource
	isDirectVideo := videoframes.ValidInput(spec.Input)
	if isDirectVideo {
		if r.FFmpeg == "" {
			return codedErr("be.ffmpeg.missingVideo", "MP4 视频直通建模缺少 FFmpeg（请安装 FFmpeg 或随包提供）", nil, nil)
		}
		framesDir := filepath.Join(work, "video-frames")
		stage("extract")
		extractStart := time.Now()
		lastPhase := ""
		vrep, err := videoframes.ExtractControlled(ctx, r.FFmpeg, spec.Input, framesDir, videoframes.Options{
			Region: spec.Region,
		}, videoframes.Control{}, func(vp videoframes.Progress) {
			if vp.Phase != lastPhase {
				if vp.Phase == "select" {
					sink.Log("info", "正在分析 MP4 视频并筛选清晰原始帧")
				} else if vp.Phase == "export" {
					sink.Log("info", fmt.Sprintf("正在导出 %d 张原始建模帧", vp.Total))
				}
				lastPhase = vp.Phase
			}
			sink.Progress(jobs.Progress{Stage: "extract", Done: vp.Count, Total: vp.Total, Unit: "frames", Source: jobs.Gaussian})
		})
		if err != nil {
			return fmt.Errorf("MP4 视频抽帧失败：%w", err)
		}
		extractDuration = time.Since(extractStart)
		sink.Log("info", fmt.Sprintf("已抽取 %d 张 %d×%d 原始建模帧（%d 张带定位），耗时 %.2f 秒",
			vrep.Count, vrep.Width, vrep.Height, vrep.Positioned, extractDuration.Seconds()))
		inputDir = framesDir
		videoSource = &meshVideoSource{
			Input:      filepath.Base(spec.Input),
			Count:      vrep.Count,
			Width:      vrep.Width,
			Height:     vrep.Height,
			Positioned: vrep.Positioned,
			Relative:   vrep.Relative,
			Tracked:    vrep.Tracked,
		}
	}
	preparePath := filepath.Join(work, "prepare.py")
	if err := os.WriteFile(preparePath, []byte(prepareScript), 0600); err != nil {
		return err
	}
	args := []string{"-I", "-B", "-X", "utf8", "-u", preparePath, inputDir, work, strconv.Itoa(p.sfm), strconv.Itoa(p.features), "--patch-match"}
	if m.colmap != "" {
		args = append(args, "--colmap", m.colmap)
	}
	if isDirectVideo {
		args = append(args, "--video-frames")
	}
	sink.Log("info", fmt.Sprintf("景构 %s · 实景网格 · %s", r.AppVersion, quality))
	cmd := process.CommandContext(ctx, r.python, args...)
	cmd.Env, _ = m.env()
	// Windows children inherit BELOW_NORMAL, so COLMAP launched by prepare.py yields too.
	lowerMeshPriority(cmd)
	stage("prepare")
	start := time.Now()
	if err := runOpenMVSCommand(ctx, cmd, func(line string) {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			return
		}
		name, _, _ := strings.Cut(trimmed, " ")
		if _, ok := stages[name]; ok {
			stage(trimmed)
			return
		}
		sink.Log("info", trimmed)
	}); err != nil {
		return fmt.Errorf("实景网格建模失败：%w", err)
	}
	return r.buildMesh(ctx, work, quality, spec.TextureEnhance, p, stage, extractDuration, time.Since(start), videoSource, sink)
}

func publishMesh(ctx context.Context, spec jobs.Spec, sink jobs.Sink, work string) (jobs.Result, error) {
	failed := jobs.Result{ExitCode: 1}
	output := filepath.Join(work, "output")
	report, err := os.ReadFile(filepath.Join(output, "conversion-report.json"))
	if err != nil || !json.Valid(report) {
		return failed, errors.New("实景网格导出报告缺失或无效")
	}
	for _, name := range []string{
		"3dtiles/tileset.json", "3dtiles/preview/tileset.json", "3dtiles/preview/preview-report.json",
		"osgb/metadata.xml", "osgb/Block.osgb", "osgb/Block/Block.osgb",
		"pcd/metadata.xml", "pcd/cloud_merged.pcd",
		"orthophoto/orthophoto.tif", "orthophoto/orthophoto.tfw", "orthophoto/orthophoto.prj",
	} {
		info, err := os.Stat(filepath.Join(output, name))
		if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			return failed, fmt.Errorf("实景网格产物缺失或为空：%s", name)
		}
	}
	if ctx.Err() != nil {
		return failed, ctx.Err()
	}
	if err := jobs.PublishDirectory(output, spec.Output); err != nil {
		return failed, err
	}
	sink.Log("info", "已导出多级 OSGB、PCD 点云、3D Tiles、轻量版、正射影像与建模报告")
	return jobs.Result{Report: report}, nil
}
