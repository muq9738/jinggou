#requires -Version 5.1
<#
.SYNOPSIS
  Windows NVIDIA 轻量路线（COLMAP CUDA geometric.bin + Brush Vulkan + viewer-measure.js）实机验收脚本。
  零 AGPL（无需 OpenMVS），零 PyTorch/gsplat 依赖。

.EXAMPLE
  # 1) 环境预检（不跑重建）
  .\win_colmap_brush_accept.ps1 -Mode check `
    -ColmapExe "C:\Tools\COLMAP\bin\colmap.exe" `
    -BrushExe "C:\Tools\jinggou\brush_app.exe" `
    -PythonExe "C:\Tools\jinggou\venv\Scripts\python.exe" `
    -OrbitDll "C:\Tools\jinggou\orbit_visibility.dll"

  # 2) 单场景或四场景真机验收（使用 gaussian-reconstruct.exe，或自动回退 portable_mvs.py）
  .\win_colmap_brush_accept.ps1 -Mode run `
    -ColmapExe "C:\Tools\COLMAP\bin\colmap.exe" `
    -BrushExe "C:\Tools\jinggou\brush_app.exe" `
    -PythonExe "C:\Tools\jinggou\venv\Scripts\python.exe" `
    -OrbitDll "C:\Tools\jinggou\orbit_visibility.dll" `
    -ReconstructExe "C:\Tools\jinggou\gaussian-reconstruct.exe" `
    -Scenes @("red=D:\data\red\photos", "204=D:\data\204\photos", "692=D:\data\692\photos", "227=D:\data\227\photos") `
    -OutRoot "D:\accept\win-colmap-brush-001"
#>
[CmdletBinding()]
param(
  [ValidateSet("check", "run")]
  [string]$Mode = "check",
  [Parameter(Mandatory = $true)]
  [string]$ColmapExe,
  [Parameter(Mandatory = $true)]
  [string]$BrushExe,
  [Parameter(Mandatory = $true)]
  [string]$PythonExe,
  [Parameter(Mandatory = $true)]
  [string]$OrbitDll,
  [string]$ReconstructExe = "",
  [string[]]$Scenes = @(),
  [string]$OutRoot = "",
  [string]$QueryDir = "",
  [switch]$Smoke,
  [switch]$Guided = $true,
  [switch]$SeparatePriors = $true,
  [switch]$PhotoSheets = $false
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Step([string]$Msg) {
  Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Msg) -ForegroundColor Cyan
}

function Assert-File([string]$Path, [string]$Label) {
  if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
    throw "缺少 $Label : $Path"
  }
  return (Resolve-Path -LiteralPath $Path).Path
}

$ColmapPath = Assert-File $ColmapExe "COLMAP (CUDA) 可执行文件"
$BrushPath  = Assert-File $BrushExe  "Brush CLI 可执行文件"
$PythonPath = Assert-File $PythonExe "Python 虚拟环境解释器"
$OrbitPath  = Assert-File $OrbitDll  "orbit_visibility.dll 动态库"
$ReconstructPath = ""
if ($ReconstructExe -ne "") {
  $ReconstructPath = Assert-File $ReconstructExe "gaussian-reconstruct.exe"
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PortablePy = Join-Path $ScriptDir "portable_mvs.py"
$PickTestJs = Join-Path $ScriptDir "test_mvs_measure.cjs"

# 1. NVIDIA GPU preflight
Write-Step "1/5 检查 NVIDIA GPU 与驱动 (nvidia-smi)"
$gpuInfo = "unknown"
try {
  $gpuLines = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1
  if ($LASTEXITCODE -ne 0) { throw "nvidia-smi exit $LASTEXITCODE" }
  $gpuInfo = ($gpuLines -join "; ").Trim()
  Write-Host "  GPU: $gpuInfo" -ForegroundColor Green
} catch {
  throw "未检测到可用 NVIDIA 驱动 (nvidia-smi 失败): $_"
}

# 2. COLMAP CUDA PatchMatch preflight (isolated child PATH/QT_PLUGIN_PATH)
Write-Step "2/5 检查 COLMAP CUDA PatchMatch 能力"
$oldPath = $env:PATH
$oldQt = $env:QT_PLUGIN_PATH
try {
  $colmapBin = Split-Path -Parent $ColmapPath
  $colmapPlugins = Join-Path (Split-Path -Parent $colmapBin) "plugins"
  $env:PATH = "$colmapBin;$oldPath"
  $env:QT_PLUGIN_PATH = $colmapPlugins
  $colmapHelp = (& $ColmapPath patch_match_stereo -h 2>&1 | Out-String)
} finally {
  $env:PATH = $oldPath
  $env:QT_PLUGIN_PATH = $oldQt
}
if (($colmapHelp -notmatch "PatchMatchStereo\.geom_consistency") -or ($colmapHelp -match "without CUDA")) {
  throw "当前 colmap.exe 不支持 CUDA PatchMatch，请安装带 CUDA 的 Windows COLMAP 发行版。"
}
Write-Host "  COLMAP CUDA PatchMatch: OK" -ForegroundColor Green

# 3. Brush CLI preflight
Write-Step "3/5 检查 Brush CLI (--growth-stop-iter / --match-alpha-weight)"
$brushHelp = (& $BrushPath --help 2>&1 | Out-String)
if (($brushHelp -notmatch "--growth-stop-iter") -or ($brushHelp -notmatch "--match-alpha-weight")) {
  throw "当前 brush_app.exe 缺少 --growth-stop-iter 或 --match-alpha-weight 支持。"
}
Write-Host "  Brush CLI: OK (Windows 训练自动使用 WGPU_BACKEND=vulkan)" -ForegroundColor Green

# 4. Lightweight Python & orbit_visibility.dll preflight (NO torch/gsplat required)
Write-Step "4/5 检查轻量 Python 依赖与 orbit_visibility.dll（无需 PyTorch / gsplat / OpenMVS）"
$pyCheck = @"
import ctypes, cv2, numpy, plyfile, pyproj, scipy.spatial, PIL.Image, pycolmap, sys
from pycolmap import FeatureExtractionOptions, UndistortCameraOptions, stereo_fusion, StereoFusionOptions, create_pose_prior_bundle_adjuster
ctypes.CDLL(sys.argv[1]).observe
print('PYTHON_LIGHTWEIGHT_OK', pycolmap.__version__, numpy.__version__)
"@
$pyOut = (& $PythonPath -I -c $pyCheck $OrbitPath 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $pyOut -notmatch "PYTHON_LIGHTWEIGHT_OK") {
  throw "Python 轻量环境或 orbit_visibility.dll 校验失败:`n$pyOut"
}
Write-Host "  $pyOut" -ForegroundColor Green

# 5. Optional Node.js measurement self-test
Write-Step "5/5 检查 Node.js（用于 viewer-measure.js 单测与离线测距回归）"
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if ($nodeCmd -and (Test-Path -LiteralPath $PickTestJs)) {
  $nodeVer = (& node -v).Trim()
  & node --test $PickTestJs | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "test_mvs_measure.cjs 单测失败" }
  Write-Host "  Node $nodeVer · test_mvs_measure.cjs PASS" -ForegroundColor Green
} else {
  Write-Host "  Node 未安装或未在源码树内运行（跳过 JS 单测）" -ForegroundColor Yellow
}

if ($Mode -eq "check") {
  Write-Host "`n[PASS] Windows NVIDIA 轻量路线预检全部通过！可使用 -Mode run 开始实机重建验收。" -ForegroundColor Green
  exit 0
}

if ($Scenes.Count -eq 0 -or $OutRoot -eq "") {
  throw "-Mode run 必须同时指定 -Scenes @('name=C:\photos', ...) 与 -OutRoot 'D:\accept\run1'"
}
if (-not (Test-Path -LiteralPath $OutRoot)) {
  New-Item -ItemType Directory -Path $OutRoot -Force | Out-Null
}
$OutRoot = (Resolve-Path -LiteralPath $OutRoot).Path

# Configure environment for gaussian-reconstruct.exe (zero OpenMVS, zero PyTorch/gsplat)
$env:JINGGOU_PYTHON = $PythonPath
$env:JINGGOU_BRUSH = $BrushPath
$env:JINGGOU_COLMAP = $ColmapPath
$env:JINGGOU_ORBIT_LIBRARY = $OrbitPath
$env:JINGGOU_MVS_SOURCE = "colmap-cuda"
$env:JINGGOU_MVS_BACKEND = "cuda"
$env:JINGGOU_OPENMVS_BIN = ""
$env:JINGGOU_OPENMVS_BACKEND = ""
$env:JINGGOU_MVS_TOOL = ""
$env:JINGGOU_BRUSH_GUIDED = $(if ($Guided) { "1" } else { "0" })
$env:JINGGOU_SEPARATE_PRIORS = $(if ($SeparatePriors) { "1" } else { "0" })
$env:JINGGOU_PHOTO_SHEETS = $(if ($PhotoSheets) { "1" } else { "0" })

$results = @()

foreach ($entry in $Scenes) {
  $parts = $entry -split "=", 2
  if ($parts.Count -ne 2) { throw "场景参数格式错误，请用 name=path : $entry" }
  $sceneName = $parts[0].Trim()
  $photoDir = (Resolve-Path -LiteralPath $parts[1].Trim()).Path
  $sceneOut = Join-Path $OutRoot $sceneName
  $modelOut = Join-Path $sceneOut "output"
  $logPath  = Join-Path $sceneOut "run.log"
  $vramLog  = Join-Path $sceneOut "nvidia-smi.csv"
  if (Test-Path -LiteralPath $modelOut) {
    throw "输出目录已存在，为防覆盖请使用全新 OutRoot : $modelOut"
  }
  New-Item -ItemType Directory -Path $sceneOut -Force | Out-Null

  Write-Step "开始重建场景 [$sceneName] : $photoDir -> $modelOut"

  # Background VRAM / GPU utilization sampler (every 2s)
  $smiJob = Start-Job -ScriptBlock {
    param($csvPath)
    "timestamp,gpu_util_pct,mem_used_mib,mem_total_mib" | Out-File -FilePath $csvPath -Encoding utf8
    while ($true) {
      $line = & nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null
      if ($line) { ($line -join "`n") | Out-File -FilePath $csvPath -Append -Encoding utf8 }
      Start-Sleep -Seconds 2
    }
  } -ArgumentList $vramLog

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $exitCode = 0
  try {
    if ($ReconstructPath -ne "" -and -not $Smoke) {
      & $ReconstructPath -engine openmvs -quality full -input $photoDir -output $modelOut 2>&1 |
        Tee-Object -FilePath $logPath
      $exitCode = $LASTEXITCODE
    } else {
      Assert-File $PortablePy "portable_mvs.py" | Out-Null
      $pyArgs = @(
        "-I", "-B", "-X", "utf8", "-u", $PortablePy,
        "--input", $photoDir, "--output", $modelOut,
        "--depth-backend", "colmap-cuda", "--mvs-tool", $ColmapPath, "--backend", "cuda",
        "--brush", $BrushPath, "--orbit-library", $OrbitPath, "--complete-structures"
      )
      if ($Guided) { $pyArgs += "--guided" }
      if ($SeparatePriors) { $pyArgs += "--separate-priors" }
      if ($PhotoSheets) { $pyArgs += "--photo-sheets" }
      if ($Smoke) { $pyArgs += "--smoke" }
      & $PythonPath @pyArgs 2>&1 | Tee-Object -FilePath $logPath
      $exitCode = $LASTEXITCODE
    }
  } finally {
    $sw.Stop()
    Stop-Job -Job $smiJob -ErrorAction SilentlyContinue | Out-Null
    Remove-Job -Job $smiJob -Force -ErrorAction SilentlyContinue | Out-Null
  }

  $peakVramMiB = 0
  if (Test-Path -LiteralPath $vramLog) {
    $rows = Import-Csv -Path $vramLog -ErrorAction SilentlyContinue
    if ($rows) {
      $peakVramMiB = ($rows | ForEach-Object { [double]($_.mem_used_mib) } | Measure-Object -Maximum).Maximum
    }
  }

  $reportFile = Join-Path $modelOut "conversion-report.json"
  $status = "FAILED (exit $exitCode)"
  $registered = 0; $splats = 0; $surfacePts = 0; $pmSec = 0; $trainSec = 0; $exportSec = 0; $depthSrc = ""
  if ($exitCode -eq 0 -and (Test-Path -LiteralPath $reportFile)) {
    $rep = Get-Content -LiteralPath $reportFile -Raw -Encoding utf8 | ConvertFrom-Json
    $required = @("tileset.json", "model.glb", "model.spz", "model.ply", "surface.bin", "observed.ply")
    $missing = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $modelOut $_)) })
    if ($missing.Count -eq 0) {
      $status = "PASS"
      $registered = $rep.registered
      $splats = $rep.splats
      $surfacePts = $rep.mvs.count
      $depthSrc = "$($rep.depthSource)/$($rep.depthBackend)"
      if ($rep.stageSeconds) {
        $pmSec = $rep.stageSeconds.patchMatch
        $trainSec = $rep.stageSeconds.training
        $exportSec = $rep.stageSeconds.refinementExport
      }
    } else {
      $status = "MISSING: $($missing -join ',')"
    }
  }

  $results += [PSCustomObject]@{
    scene       = $sceneName
    status      = $status
    depthSource = $depthSrc
    registered  = $registered
    wallSeconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    patchMatchS = $pmSec
    trainingS   = $trainSec
    exportS     = $exportSec
    peakVramMiB = [math]::Round($peakVramMiB, 0)
    splats      = $splats
    surfacePts  = $surfacePts
    outputDir   = $modelOut
  }
}

$summaryJson = Join-Path $OutRoot "acceptance-summary.json"
$summaryMd   = Join-Path $OutRoot "acceptance-summary.md"
$results | ConvertTo-Json -Depth 5 | Out-File -FilePath $summaryJson -Encoding utf8

$md = @()
$md += "# Windows NVIDIA 轻量路线（COLMAP CUDA geometric.bin + Brush）实机验收"
$md += ""
$md += "- 时间：$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
$md += "- GPU：$gpuInfo"
$md += "- 模式：$(if ($Smoke) { 'smoke (120步)' } else { 'full (4200步)' }) · guided=$Guided · separatePriors=$SeparatePriors · photoSheets=$PhotoSheets"
$md += ""
$md += "| 场景 | 状态 | 深度源 | 注册 | 总耗时(s) | PatchMatch(s) | 训练(s) | 导出(s) | 峰值显存(MiB) | 高斯数 | 测量点数 |"
$md += "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
foreach ($r in $results) {
  $md += "| $($r.scene) | $($r.status) | $($r.depthSource) | $($r.registered) | $($r.wallSeconds) | $($r.patchMatchS) | $($r.trainingS) | $($r.exportS) | $($r.peakVramMiB) | $($r.splats) | $($r.surfacePts) |"
}
$md -join "`n" | Out-File -FilePath $summaryMd -Encoding utf8

Write-Host "`n=== 验收汇总 ===" -ForegroundColor Green
$results | Format-Table -AutoSize
Write-Host "已写入：$summaryMd" -ForegroundColor Cyan
if ($results | Where-Object { $_.status -ne "PASS" }) {
  exit 1
}
