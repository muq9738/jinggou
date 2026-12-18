// Package jobs 管理工作台任务：排队、执行、暂停、续转、取消、进度与日志。
//
// 任务状态与日志是唯一事实来源：HTTP 服务、桌面窗口和命令行都只读这份状态，
// 便于同一个转换器在服务器与桌面两种形态下表现一致。
package jobs

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/muq9738/jinggou/app/internal/videoframes"
)

// State 是任务的对外状态。
type State string

// 暂停不是终态；运行中的暂停必须等待转换器确认。
const (
	StateQueued    State = "queued"
	StateRunning   State = "running"
	StatePausing   State = "pausing"
	StatePaused    State = "paused"
	StateSucceeded State = "succeeded"
	StateFailed    State = "failed"
	StateCanceled  State = "canceled"
)

// Terminal 报告该状态是否为终态。
func (s State) Terminal() bool {
	return s == StateSucceeded || s == StateFailed || s == StateCanceled
}

const VideoFrames = "video-frames"
const PhotoParams = "photo-params"
const Gaussian = "gaussian"
const (
	GaussianMesh     = "mesh"
	GaussianCUDA     = "cuda"
	GaussianBrush    = "brush"
	GaussianOpenMVS  = "openmvs"
	GaussianSemantic = "semantic"
)

const (
	TextureEnhanceAuto     = "auto"
	TextureEnhanceOff      = "off"
	TextureEnhanceStandard = "standard"
	TextureEnhanceUpscale  = "upscale"
)

// Spec describes a conversion (the default) or a tool-specific job.
type Spec struct {
	Type            string              `json:"type,omitempty"`
	Quality         string              `json:"quality,omitempty"`
	GaussianEngine  string              `json:"gaussianEngine,omitempty"`
	TextureEnhance  string              `json:"textureEnhance,omitempty"`
	DisableTerrain  bool                `json:"disableTerrain,omitempty"`
	ForceGimbal     bool                `json:"forceGimbal,omitempty"`
	SuperResolution bool                `json:"superResolution,omitempty"`
	Fit4K           bool                `json:"fit4K,omitempty"`
	Region          *videoframes.Region `json:"region,omitempty"`
	Name            string              `json:"name,omitempty"`
	Input           string              `json:"input"`
	Output          string              `json:"output"`
	// OrthophotoOutput, when set, receives the orthophoto instead of <Output>/orthophoto,
	// so the 3D Tiles directory holds only tiles.
	OrthophotoOutput string   `json:"orthophotoOutput,omitempty"`
	Threads          int      `json:"threads"`
	SRS              string   `json:"srs,omitempty"`
	Origin           string   `json:"origin,omitempty"`
	Geometry         string   `json:"geometry"`
	MemoryBudgetMiB  uint64   `json:"memoryBudgetMiB"`
	TexturePixels    bool     `json:"texturePixels,omitempty"`
	EmbedTextures    bool     `json:"embedTextures,omitempty"`
	Preview          bool     `json:"preview,omitempty"`
	RebuildTop       bool     `json:"rebuildTop,omitempty"`
	TopSealDistance  *float64 `json:"topSealDistance,omitempty"`
	TextureFormat    string   `json:"textureFormat,omitempty"`
	DracoSpeed       *int     `json:"dracoSpeed,omitempty"`
	Overwrite        bool     `json:"overwrite,omitempty"`
	SemanticAnalysis bool     `json:"semanticAnalysis,omitempty"`
	SemanticBackend  string   `json:"semanticBackend,omitempty"`
	SemanticExport   bool     `json:"semanticExport,omitempty"`
	SourceJobID      string   `json:"sourceJobId,omitempty"`
}

// Progress 是转换进度的快照。Total 为 0 表示尚无法估算总量。
type Progress struct {
	Stage  string `json:"stage,omitempty"`
	Done   int    `json:"done"`
	Total  int    `json:"total"`
	Unit   string `json:"unit,omitempty"`
	Source string `json:"source,omitempty"`
}

// Line 是一行转换日志。Seq 在单个任务内单调递增，用于断点续查。
type Line struct {
	Seq   int64     `json:"seq"`
	At    time.Time `json:"at"`
	Level string    `json:"level"`
	Text  string    `json:"text"`
}

// Job 是对外可见的任务。
type Job struct {
	ID         string          `json:"id"`
	Spec       Spec            `json:"spec"`
	State      State           `json:"state"`
	CreatedAt  time.Time       `json:"createdAt"`
	StartedAt  *time.Time      `json:"startedAt,omitempty"`
	FinishedAt *time.Time      `json:"finishedAt,omitempty"`
	Progress   Progress        `json:"progress"`
	Error      string          `json:"error,omitempty"`
	ExitCode   *int            `json:"exitCode,omitempty"`
	Report     json.RawMessage `json:"report,omitempty"`
	// CheckpointDir 由任务管理器拥有；用户 Spec 不能指定续转控制。
	CheckpointDir  string     `json:"checkpointDir,omitempty"`
	ResumeRequired bool       `json:"resumeRequired,omitempty"`
	PausedAt       *time.Time `json:"pausedAt,omitempty"`
	// Sequence 是该任务最近一次状态或日志变更的序号，可用于日志断点续查。
	Sequence int64 `json:"sequence"`
}

// Result 是转换器退出后的结果。
type Result struct {
	ExitCode   int
	Report     json.RawMessage
	Paused     bool
	FrameFiles []string
}

// Control 是本次执行的任务私有路径，不属于可提交的转换参数。
type Control struct {
	CheckpointDir string
	PauseFile     string
	Resume        bool
}

// Sink 接收转换过程中产生的进度与日志；实现必须可被并发调用。
type Sink interface {
	Progress(Progress)
	Log(level, text string)
}

// Runner 执行一次转换。ctx 取消时应尽快终止子进程并以 ctx 的错误返回。
type Runner interface {
	Convert(ctx context.Context, spec Spec, control Control, sink Sink) (Result, error)
}

// pauseResumeRunner 只有实际支持合作暂停的 Runner 才实现该能力。
type pauseResumeRunner interface {
	SupportsPauseResume() bool
}

// Notification 是一条可推送给订阅者的变更。
type Notification struct {
	Kind     string `json:"kind"` // state | progress | log
	Sequence int64  `json:"sequence"`
	Job      Job    `json:"job"`
	Line     *Line  `json:"line,omitempty"`
}

// Config 配置 Manager。
type Config struct {
	// DataDir 保存任务索引与日志；为空时不做持久化。
	DataDir string
	// MaxParallel limits concurrent conversions. Zero selects the host default.
	MaxParallel int
	Runner      Runner
	Now         func() time.Time
}

// ErrNotFound 表示任务不存在。
var ErrNotFound = errors.New("任务不存在")

// ErrPauseUnsupported 表示当前转换器不具备暂停与续转能力。
var ErrPauseUnsupported = errors.New("当前转换器不支持暂停与续转")

const (
	maxLinesInMemory = 20000
	subscriberBuffer = 128
)

type record struct {
	job    Job
	seq    int64
	logs   []Line
	cancel context.CancelFunc
	log    *os.File
}

// Manager 是任务队列与状态存储。
type Manager struct {
	cfg Config

	mu        sync.Mutex
	records   map[string]*record
	order     []string
	queues    map[string]*toolQueue
	defaults  ConversionDefaults
	preparing map[string]Spec
	closed    bool
	subs      map[string]map[int]chan Notification
	allSubs   map[int]chan Notification
	nextSub   int
	wg        sync.WaitGroup
	unlock    func()

	cleanupMu        sync.Mutex
	artifactSettings ArtifactSettings // guarded by cleanupMu
	cleaningOutput   string           // guarded by mu, reserved while files are removed
	pauseResume      bool
	workDir          string
	temporary        bool
}

// New 构建 Manager，并在给出 DataDir 时恢复上次的任务索引。
func New(cfg Config) (*Manager, error) {
	if cfg.Runner == nil {
		return nil, errors.New("jobs: 需要 Runner")
	}
	if cfg.MaxParallel < 0 {
		return nil, errors.New("max-parallel 不能为负数")
	}
	if cfg.MaxParallel == 0 {
		cfg.MaxParallel = 1
		if runtime.GOMAXPROCS(0) >= 4 {
			cfg.MaxParallel = 2
		}
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.DataDir != "" {
		absolute, err := filepath.Abs(cfg.DataDir)
		if err != nil {
			return nil, err
		}
		cfg.DataDir = absolute
	}
	m := &Manager{
		cfg:     cfg,
		records: map[string]*record{},
		queues:  make(map[string]*toolQueue), defaults: hostDefaults(cfg.MaxParallel), preparing: make(map[string]Spec),
		subs:    map[string]map[int]chan Notification{},
		allSubs: map[int]chan Notification{},
		workDir: cfg.DataDir, artifactSettings: ArtifactSettings{RetentionDays: defaultRetentionDays},
	}
	if capable, ok := cfg.Runner.(pauseResumeRunner); ok {
		m.pauseResume = capable.SupportsPauseResume()
	}
	if cfg.DataDir == "" && m.pauseResume {
		var err error
		m.workDir, err = os.MkdirTemp("", "osgb-tiles-jobs-")
		if err != nil {
			return nil, err
		}
		m.temporary = true
	}
	if cfg.DataDir != "" {
		if err := os.MkdirAll(filepath.Join(cfg.DataDir, "logs"), 0o755); err != nil {
			return nil, err
		}
		unlock, err := acquireLock(cfg.DataDir)
		if err != nil {
			return nil, err
		}
		m.unlock = unlock
		if err := m.loadArtifactSettings(); err != nil {
			unlock()
			return nil, err
		}
		if err := m.restore(); err != nil {
			unlock()
			return nil, err
		}
	}
	for name, limit := range map[string]int{Conversions: cfg.MaxParallel, VideoFrames: 1, PhotoParams: 1, Gaussian: 1} {
		m.queues[name] = &toolQueue{limit: limit, wake: make(chan struct{}, 1)}
	}
	for _, queue := range m.queues {
		m.wg.Add(1)
		go m.dispatch(queue)
	}
	return m, nil
}

// MaxParallel returns the effective queue limit.
func (m *Manager) MaxParallel() int { return m.cfg.MaxParallel }

// Submit 校验并提交一个任务。校验失败时不产生任务。
func (m *Manager) Submit(spec Spec) (Job, error) {
	if spec.Type == "" {
		if spec.Threads == 0 {
			spec.Threads = m.defaults.Threads
		}
		if spec.MemoryBudgetMiB == 0 {
			spec.MemoryBudgetMiB = m.defaults.MemoryBudgetMiB
		}
	}
	normalized, err := normalize(spec)
	if err != nil {
		return Job{}, err
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return Job{}, errors.New("服务正在关闭")
	}
	if m.cleaningOutput != "" && overlapsJob(m.cleaningOutput, normalized) {
		m.mu.Unlock()
		return Job{}, errors.New("任务路径正在清理产物，请稍后重试")
	}
	for _, existing := range m.records {
		if existing.job.State.Terminal() {
			continue
		}
		if pathsOverlap(existing.job.Spec.Output, normalized.Output) || orthophotoOverlaps(existing.job.Spec, normalized) {
			m.mu.Unlock()
			return Job{}, errors.New("输出目录正被进行中的任务占用")
		}
		if normalized.Overwrite && within(normalized.Output, existing.job.Spec.Input) {
			m.mu.Unlock()
			return Job{}, errors.New("输出目录包含进行中任务的输入目录，无法覆盖")
		}
	}
	for _, reserved := range m.preparing {
		if pathsOverlap(reserved.Output, normalized.Output) || orthophotoOverlaps(reserved, normalized) || within(reserved.Output, normalized.Input) || (normalized.Overwrite && within(normalized.Output, reserved.Input)) {
			m.mu.Unlock()
			return Job{}, errors.New("输出目录正被进行中的任务占用")
		}
	}
	id := newID()
	if normalized.Overwrite {
		// Keep filesystem cleanup outside the scheduler lock while reserving the paths.
		m.preparing[id] = normalized
		m.wg.Add(1)
		m.mu.Unlock()
		err := clearOutputDir(normalized.Output)
		if err == nil && normalized.OrthophotoOutput != "" {
			err = clearOutputDir(normalized.OrthophotoOutput)
		}
		m.mu.Lock()
		delete(m.preparing, id)
		m.wg.Done()
		if err != nil {
			m.mu.Unlock()
			return Job{}, err
		}
		if m.closed {
			m.mu.Unlock()
			return Job{}, errors.New("服务正在关闭")
		}
	}
	rec := &record{job: Job{
		ID:        id,
		Spec:      normalized,
		State:     StateQueued,
		CreatedAt: m.cfg.Now(),
		Progress:  Progress{Stage: "queued", Unit: "files"},
	}}
	m.records[rec.job.ID] = rec
	m.order = append(m.order, rec.job.ID)
	queue := m.queues[normalized.QueueName()]
	queue.pending = append(queue.pending, rec.job.ID)
	if err := m.saveLocked(); err != nil {
		delete(m.records, rec.job.ID)
		m.order = m.order[:len(m.order)-1]
		queue.pending = queue.pending[:len(queue.pending)-1]
		m.mu.Unlock()
		return Job{}, err
	}
	job := rec.job
	m.notifyLocked(rec, "state", nil)
	m.mu.Unlock()
	queue.signal()
	return job, nil
}

// Get 返回一个任务的快照。
func (m *Manager) Get(id string) (Job, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.records[id]
	if !ok {
		return Job{}, ErrNotFound
	}
	return rec.job, nil
}

// List 按提交时间倒序返回全部任务。
func (m *Manager) List() []Job { return m.ListQueue("") }

func (m *Manager) ListQueue(scope string) []Job {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]Job, 0, len(m.order))
	for _, id := range m.order {
		job := m.records[id].job
		if scope == "" || job.Spec.QueueName() == scope {
			out = append(out, job)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].CreatedAt.After(out[j].CreatedAt) })
	return out
}

// Logs 返回 seq 大于 after 的日志，至多 limit 行，并给出可继续查询的游标。
func (m *Manager) Logs(id string, after int64, limit int) ([]Line, int64, error) {
	if limit <= 0 || limit > 5000 {
		limit = 500
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.records[id]
	if !ok {
		return nil, 0, ErrNotFound
	}
	start := sort.Search(len(rec.logs), func(i int) bool { return rec.logs[i].Seq > after })
	end := start + limit
	if end > len(rec.logs) {
		end = len(rec.logs)
	}
	lines := append([]Line(nil), rec.logs[start:end]...)
	return lines, rec.seq, nil
}

// SupportsPauseResume 报告执行器是否支持真实的暂停与续转。
func (m *Manager) SupportsPauseResume() bool { return m.pauseResume }

// Pause 暂停排队任务，或请求转换器在文件边界合作暂停。它不会取消 context。
func (m *Manager) Pause(id string) error {
	m.mu.Lock()
	rec, ok := m.records[id]
	if !ok {
		m.mu.Unlock()
		return ErrNotFound
	}
	if !m.pauseResume || rec.job.Spec.Type == Gaussian {
		m.mu.Unlock()
		return ErrPauseUnsupported
	}
	if m.closed {
		m.mu.Unlock()
		return errors.New("服务正在关闭")
	}
	previous := rec.job
	text := "已请求暂停，等待转换器完成当前文件"
	switch rec.job.State {
	case StateQueued:
		now := m.cfg.Now()
		rec.job.State = StatePaused
		rec.job.PausedAt = &now
		rec.job.Progress.Stage = "paused"
		text = "任务已暂停（排队中，未启动新的转换进程）"
	case StateRunning:
		if rec.job.Spec.Type == PhotoParams {
			m.mu.Unlock()
			return errors.New("图片补参仅支持排队时暂停，运行中可取消")
		}
		rec.job.State = StatePausing
	case StatePausing, StatePaused:
		m.mu.Unlock()
		return nil
	default:
		m.mu.Unlock()
		return fmt.Errorf("任务状态为 %s，无法暂停", rec.job.State)
	}
	// 先保存请求，再创建令牌；持久化失败不向进程发送暂停。
	if err := m.saveLocked(); err != nil {
		rec.job = previous
		m.mu.Unlock()
		return err
	}
	if rec.job.State == StatePausing {
		if err := os.WriteFile(m.pauseFile(id), nil, 0o600); err != nil {
			rec.job = previous
			m.saveLocked()
			m.mu.Unlock()
			return fmt.Errorf("无法建立暂停令牌：%w", err)
		}
	} else {
		m.queues[rec.job.Spec.QueueName()].remove(id)
	}
	line := m.appendLocked(rec, "info", text)
	m.saveLocked()
	m.notifyLocked(rec, "log", &line)
	m.notifyLocked(rec, "state", nil)
	m.mu.Unlock()
	return nil
}

// Resume 把已暂停的任务重新排队；只有已经得到有效暂停结果的任务才续用检查点。
func (m *Manager) Resume(id string) error {
	m.mu.Lock()
	rec, ok := m.records[id]
	if !ok {
		m.mu.Unlock()
		return ErrNotFound
	}
	if !m.pauseResume {
		m.mu.Unlock()
		return ErrPauseUnsupported
	}
	if m.closed {
		m.mu.Unlock()
		return errors.New("服务正在关闭")
	}
	if rec.job.State != StatePaused {
		m.mu.Unlock()
		return fmt.Errorf("任务状态为 %s，无法继续", rec.job.State)
	}
	if err := m.validateCheckpoint(rec.job); err != nil {
		m.mu.Unlock()
		return err
	}
	if err := os.Remove(m.pauseFile(id)); err != nil && !os.IsNotExist(err) {
		m.mu.Unlock()
		return fmt.Errorf("无法移除暂停令牌：%w", err)
	}
	previous := rec.job
	rec.job.State = StateQueued
	rec.job.FinishedAt = nil
	rec.job.ExitCode = nil
	rec.job.Report = nil
	rec.job.Error = ""
	rec.job.Progress.Stage = "queued"
	if err := m.saveLocked(); err != nil {
		rec.job = previous
		m.mu.Unlock()
		return err
	}
	queue := m.queues[rec.job.Spec.QueueName()]
	queue.pending = append(queue.pending, id)
	line := m.appendLocked(rec, "info", "任务继续，已重新排队")
	m.saveLocked()
	m.notifyLocked(rec, "log", &line)
	m.notifyLocked(rec, "state", nil)
	m.mu.Unlock()
	queue.signal()
	return nil
}

// Cancel 取消排队、运行、正在暂停或已暂停的任务；已结束的任务返回错误。
func (m *Manager) Cancel(id string) error {
	m.mu.Lock()
	rec, ok := m.records[id]
	if !ok {
		m.mu.Unlock()
		return ErrNotFound
	}
	if m.closed {
		m.mu.Unlock()
		return errors.New("服务正在关闭")
	}
	var cleanupDirectory string
	switch rec.job.State {
	case StateQueued, StatePaused:
		previous := rec.job
		if rec.job.ResumeRequired {
			if err := m.validateCheckpoint(rec.job); err != nil {
				m.mu.Unlock()
				return err
			}
			cleanupDirectory = rec.job.CheckpointDir
		}
		queue := m.queues[rec.job.Spec.QueueName()]
		queue.remove(id)
		now := m.cfg.Now()
		rec.job.State = StateCanceled
		rec.job.FinishedAt = &now
		rec.job.ResumeRequired = false
		rec.job.Error = "提交方取消了任务"
		if err := m.saveLocked(); err != nil {
			rec.job = previous
			if previous.State == StateQueued {
				queue.pending = append(queue.pending, id)
			}
			m.mu.Unlock()
			return err
		}
	case StateRunning, StatePausing:
		if rec.cancel != nil {
			rec.cancel()
		}
	default:
		m.mu.Unlock()
		return fmt.Errorf("任务已结束（%s），无法取消", rec.job.State)
	}
	// 先持久化取消，再清理；保存失败必须仍可继续原检查点。
	var cleanupErr error
	if cleanupDirectory != "" {
		cleanupErr = os.RemoveAll(cleanupDirectory)
		if cleanupErr == nil {
			cleanupErr = os.RemoveAll(filepath.Dir(m.pauseFile(id)))
		}
		if cleanupErr != nil {
			rec.job.Error = "任务已取消，检查点清理失败：" + cleanupErr.Error()
			m.appendLocked(rec, "error", rec.job.Error)
		}
	}
	line := m.appendLocked(rec, "info", "已请求取消任务")
	m.saveLocked()
	m.notifyLocked(rec, "log", &line)
	m.notifyLocked(rec, "state", nil)
	m.mu.Unlock()
	return cleanupErr
}

// Subscribe 订阅某个任务的变更；返回的函数用于退订。
func (m *Manager) Subscribe(id string) (<-chan Notification, func(), error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.records[id]; !ok {
		return nil, nil, ErrNotFound
	}
	m.nextSub++
	key := m.nextSub
	ch := make(chan Notification, subscriberBuffer)
	if m.subs[id] == nil {
		m.subs[id] = map[int]chan Notification{}
	}
	m.subs[id][key] = ch
	return ch, func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		if subs, ok := m.subs[id]; ok {
			delete(subs, key)
			if len(subs) == 0 {
				delete(m.subs, id)
			}
		}
	}, nil
}

// SubscribeAll 订阅全部任务的状态与进度变更（不含逐行日志），用于桌面托盘、防休眠与系统通知。
func (m *Manager) SubscribeAll() (<-chan Notification, func()) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nextSub++
	key := m.nextSub
	ch := make(chan Notification, subscriberBuffer*2)
	m.allSubs[key] = ch
	return ch, func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		delete(m.allSubs, key)
	}
}

// Close 停止接收新任务、取消运行中的转换并关闭日志文件。
func (m *Manager) Close() {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.closed = true
	for _, rec := range m.records {
		if rec.cancel != nil {
			rec.cancel()
		}
	}
	m.mu.Unlock()
	for _, queue := range m.queues {
		queue.signal()
	}
	m.wg.Wait()
	m.mu.Lock()
	for _, rec := range m.records {
		if rec.log != nil {
			rec.log.Close()
			rec.log = nil
		}
	}
	if m.unlock != nil {
		m.unlock()
		m.unlock = nil
	}
	if m.temporary {
		os.RemoveAll(m.workDir)
	}
	m.mu.Unlock()
}

func (m *Manager) dispatch(queue *toolQueue) {
	defer m.wg.Done()
	for {
		m.mu.Lock()
		if m.closed {
			m.mu.Unlock()
			return
		}
		if queue.running >= queue.limit || len(queue.pending) == 0 {
			m.mu.Unlock()
			<-queue.wake
			continue
		}
		id := queue.pending[0]
		queue.pending = queue.pending[1:]
		rec := m.records[id]
		if rec == nil || rec.job.State != StateQueued {
			m.mu.Unlock()
			continue
		}
		control, err := m.prepareControl(rec)
		if err != nil {
			now := m.cfg.Now()
			rec.job.State = StateFailed
			rec.job.FinishedAt = &now
			rec.job.Error = err.Error()
			line := m.appendLocked(rec, "error", "无法启动任务："+err.Error())
			m.saveLocked()
			m.notifyLocked(rec, "log", &line)
			m.notifyLocked(rec, "state", nil)
			m.mu.Unlock()
			continue
		}
		ctx, cancel := context.WithCancel(context.Background())
		rec.cancel = cancel
		now := m.cfg.Now()
		rec.job.State = StateRunning
		if rec.job.StartedAt == nil {
			rec.job.StartedAt = &now
		}
		rec.job.Progress.Stage = "starting"
		rec.job.Progress.Unit = "files"
		queue.running++
		line := m.appendLocked(rec, "info", "开始执行任务")
		m.saveLocked()
		m.notifyLocked(rec, "log", &line)
		m.notifyLocked(rec, "state", nil)
		m.mu.Unlock()
		m.wg.Add(1)
		go m.execute(ctx, rec, control, cancel)
	}
}

func (m *Manager) checkpointDir(id string) string {
	return filepath.Join(m.workDir, "checkpoints", id)
}

func (m *Manager) pauseFile(id string) string {
	return filepath.Join(m.workDir, "controls", id, "pause")
}

func (m *Manager) validateCheckpoint(job Job) error {
	if job.CheckpointDir != "" && job.CheckpointDir != m.checkpointDir(job.ID) {
		return errors.New("检查点路径不属于本任务，拒绝继续")
	}
	if !job.ResumeRequired {
		return nil
	}
	if job.CheckpointDir == "" {
		return errors.New("任务缺少续转检查点")
	}
	info, err := os.Lstat(job.CheckpointDir)
	if err != nil {
		return fmt.Errorf("续转检查点不可用：%w", err)
	}
	if !info.IsDir() {
		return errors.New("续转检查点必须是本任务的目录")
	}
	return nil
}

func (m *Manager) prepareControl(rec *record) (Control, error) {
	if !m.pauseResume || rec.job.Spec.Type == Gaussian {
		if rec.job.ResumeRequired {
			return Control{}, ErrPauseUnsupported
		}
		return Control{}, nil
	}
	if err := m.validateCheckpoint(rec.job); err != nil {
		return Control{}, err
	}
	if err := os.MkdirAll(filepath.Dir(m.checkpointDir(rec.job.ID)), 0o700); err != nil {
		return Control{}, err
	}
	pauseFile := m.pauseFile(rec.job.ID)
	if err := os.MkdirAll(filepath.Dir(pauseFile), 0o700); err != nil {
		return Control{}, err
	}
	if err := os.Remove(pauseFile); err != nil && !os.IsNotExist(err) {
		return Control{}, err
	}
	rec.job.CheckpointDir = m.checkpointDir(rec.job.ID)
	return Control{CheckpointDir: rec.job.CheckpointDir, PauseFile: pauseFile, Resume: rec.job.ResumeRequired}, nil
}

func (m *Manager) execute(ctx context.Context, rec *record, control Control, cancel context.CancelFunc) {
	defer m.wg.Done()
	defer cancel()
	sink := &recordSink{manager: m, rec: rec}
	result, err := m.cfg.Runner.Convert(ctx, rec.job.Spec, control, sink)
	if err == nil && !result.Paused && rec.job.Spec.OrthophotoOutput != "" {
		report, moveErr := separateOrthophoto(rec.job.Spec, result.Report)
		if moveErr != nil {
			sink.Log("warn", "正射影像未能移到单独目录："+moveErr.Error())
		}
		result.Report = report
		if rec.job.Spec.GaussianEngine == GaussianMesh && moveErr == nil {
			path := filepath.Join(rec.job.Spec.Output, "conversion-report.json")
			if writeErr := os.WriteFile(path, report, 0644); writeErr != nil {
				sink.Log("warn", "未能更新建模报告中的正射影像路径："+writeErr.Error())
			}
		}
	}
	if err == nil && !result.Paused && m.cfg.DataDir != "" {
		if manifestErr := m.recordArtifacts(rec.job.ID, rec.job.Spec, result.FrameFiles); manifestErr != nil {
			sink.Log("warn", "无法登记产物清单："+manifestErr.Error())
		}
	}

	m.mu.Lock()
	queue := m.queues[rec.job.Spec.QueueName()]
	queue.running--
	now := m.cfg.Now()
	rec.cancel = nil
	rec.job.FinishedAt = &now
	code := result.ExitCode
	switch {
	case rec.job.State == StateCanceled:
		// Cancel 已经写入终态。
	case ctx.Err() != nil:
		rec.job.State = StateCanceled
		rec.job.ResumeRequired = false
		rec.job.Error = "任务被取消"
	case err != nil:
		rec.job.State = StateFailed
		rec.job.Error = err.Error()
		rec.job.ExitCode = &code
	case result.Paused:
		rec.job.State = StatePaused
		rec.job.FinishedAt = nil
		rec.job.PausedAt = &now
		rec.job.ExitCode = &code
		rec.job.Report = result.Report
		rec.job.ResumeRequired = true
		rec.job.Progress.Stage = "paused"
	default:
		rec.job.State = StateSucceeded
		rec.job.ExitCode = &code
		rec.job.ResumeRequired = false
		rec.job.Progress.Stage = "done"
		rec.job.Progress.Done = rec.job.Progress.Total
		if len(result.Report) > 0 {
			rec.job.Report = result.Report
		}
	}
	level, message := "info", fmt.Sprintf("任务状态：%s", rec.job.State)
	if rec.job.State == StateFailed {
		level, message = "error", rec.job.Error
	}
	line := m.appendLocked(rec, level, message)
	if err := m.saveLocked(); err != nil {
		m.appendLocked(rec, "error", "无法持久化任务状态："+err.Error())
	}
	m.notifyLocked(rec, "log", &line)
	m.notifyLocked(rec, "state", nil)
	m.mu.Unlock()
	queue.signal()
}

type recordSink struct {
	manager *Manager
	rec     *record
}

func (s *recordSink) Progress(p Progress) {
	s.manager.mu.Lock()
	if s.rec.job.State != StateRunning && s.rec.job.State != StatePausing {
		s.manager.mu.Unlock()
		return
	}
	s.rec.job.Progress = p
	s.manager.notifyLocked(s.rec, "progress", nil)
	s.manager.mu.Unlock()
}

func (s *recordSink) Log(level, text string) {
	s.manager.log(s.rec, level, text)
}

func (m *Manager) log(rec *record, level, text string) {
	m.mu.Lock()
	rec.seq++
	line := Line{Seq: rec.seq, At: m.cfg.Now(), Level: normalizeLevel(level), Text: text}
	rec.logs = append(rec.logs, line)
	if len(rec.logs) > maxLinesInMemory {
		rec.logs = append([]Line(nil), rec.logs[len(rec.logs)-maxLinesInMemory/2:]...)
	}
	rec.job.Sequence = rec.seq
	m.persistLineLocked(rec, line)
	m.notifyLocked(rec, "log", &line)
	m.mu.Unlock()
}

func (m *Manager) appendLocked(rec *record, level, text string) Line {
	rec.seq++
	line := Line{Seq: rec.seq, At: m.cfg.Now(), Level: level, Text: text}
	rec.logs = append(rec.logs, line)
	rec.job.Sequence = rec.seq
	m.persistLineLocked(rec, line)
	return line
}

func (m *Manager) persistLineLocked(rec *record, line Line) {
	if m.cfg.DataDir == "" {
		return
	}
	if rec.log == nil {
		file, err := os.OpenFile(filepath.Join(m.cfg.DataDir, "logs", rec.job.ID+".log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return
		}
		rec.log = file
	}
	payload, err := json.Marshal(line)
	if err != nil {
		return
	}
	rec.log.Write(append(payload, '\n'))
}

// notifyLocked 与变更使用同一把锁，保证并发 stdout/stderr 和状态通知按序发布。
func (m *Manager) notifyLocked(rec *record, kind string, line *Line) {
	note := Notification{Kind: kind, Sequence: rec.seq, Job: rec.job, Line: line}
	for _, ch := range m.subs[rec.job.ID] {
		select {
		case ch <- note:
		default:
			// 订阅者落后时丢弃，事件流按日志序号与任务快照补发。
		}
	}
	if kind != "log" {
		summary := Notification{Kind: kind, Sequence: rec.seq, Job: rec.job}
		for _, ch := range m.allSubs {
			select {
			case ch <- summary:
			default:
				if kind == "state" {
					// 状态跃迁优先于积压的进度事件：腾出一个槽位再投递。
					select {
					case <-ch:
					default:
					}
					select {
					case ch <- summary:
					default:
					}
				}
			}
		}
	}
	// 终态之后通常不再写日志：及时释放句柄，避免历史任务长期占用文件（Windows 上会阻止删除）。
	// 若之后仍有日志写入，persistLineLocked 会按需重新打开。
	if kind == "state" && rec.job.State.Terminal() && rec.log != nil {
		rec.log.Close()
		rec.log = nil
	}
}

type persisted struct {
	Jobs []Job `json:"jobs"`
}

func (m *Manager) saveLocked() error {
	if m.cfg.DataDir == "" {
		return nil
	}
	all := make([]Job, 0, len(m.order))
	for _, id := range m.order {
		all = append(all, m.records[id].job)
	}
	payload, err := json.MarshalIndent(persisted{Jobs: all}, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(m.cfg.DataDir, "jobs.json")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, payload, 0o644); err != nil {
		return fmt.Errorf("无法保存任务索引：%w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("无法更新任务索引：%w", err)
	}
	return nil
}

func (m *Manager) restore() error {
	path := filepath.Join(m.cfg.DataDir, "jobs.json")
	bytes, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	var stored persisted
	if err := json.Unmarshal(bytes, &stored); err != nil {
		return fmt.Errorf("任务索引损坏：%w", err)
	}
	now := m.cfg.Now()
	for _, job := range stored.Jobs {
		if job.ID == "" || job.ID == "." || job.ID == ".." || filepath.Base(job.ID) != job.ID {
			return errors.New("任务索引含无效任务 ID")
		}
		rec := &record{job: job, seq: job.Sequence}
		if !job.State.Terminal() && job.State != StatePaused {
			rec.job.State = StateFailed
			rec.job.FinishedAt = &now
			rec.job.Error = "服务重启，任务已中断；请重新提交"
		}
		lines, err := readLogFile(filepath.Join(m.cfg.DataDir, "logs", job.ID+".log"))
		if err == nil {
			rec.logs = lines
			if len(rec.logs) > maxLinesInMemory {
				rec.logs = rec.logs[len(rec.logs)-maxLinesInMemory:]
			}
			if last := len(rec.logs); last > 0 && rec.logs[last-1].Seq > rec.seq {
				rec.seq = rec.logs[last-1].Seq
				rec.job.Sequence = rec.seq
			}
		}
		if job.State == StatePaused {
			if err := m.validateCheckpoint(job); err != nil {
				rec.job.State = StateFailed
				rec.job.FinishedAt = &now
				rec.job.Error = err.Error()
			}
		}
		if rec.job.State == StateFailed && job.State != StateFailed {
			m.appendLocked(rec, "error", rec.job.Error)
		}
		m.records[job.ID] = rec
		m.order = append(m.order, job.ID)
	}
	return m.saveLocked()
}

func readLogFile(path string) ([]Line, error) {
	bytes, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	lines := make([]Line, 0, 64)
	for _, raw := range strings.Split(string(bytes), "\n") {
		if strings.TrimSpace(raw) == "" {
			continue
		}
		var line Line
		if err := json.Unmarshal([]byte(raw), &line); err != nil {
			continue
		}
		lines = append(lines, line)
	}
	return lines, nil
}

// Resolve existing ancestors before checking that staging and input cannot overlap.
func resolveOutputPath(path string) (string, error) {
	_, err := os.Lstat(path)
	if err == nil {
		return filepath.EvalSymlinks(path)
	}
	if !os.IsNotExist(err) || filepath.Dir(path) == path {
		return "", err
	}
	parent, err := resolveOutputPath(filepath.Dir(path))
	if err != nil {
		return "", err
	}
	return filepath.Join(parent, filepath.Base(path)), nil
}

func normalizeOrthophoto(spec *Spec, input, output string) error {
	if spec.OrthophotoOutput != "" {
		ortho, err := filepath.Abs(spec.OrthophotoOutput)
		if err != nil {
			return err
		}
		if filepath.Dir(ortho) == ortho || pathsOverlap(ortho, output) || pathsOverlap(ortho, input) {
			return errors.New("正射影像目录需独立于输入和输出目录")
		}
		// Overwrite clears this directory; compare resolved paths so a symlink cannot reach the input.
		if real, err := resolveOutputPath(ortho); err == nil {
			if realInput, err := filepath.EvalSymlinks(input); err == nil && (pathsOverlap(real, realInput) || pathsOverlap(real, output)) {
				return errors.New("正射影像目录需独立于输入和输出目录")
			}
		}
		if info, err := os.Lstat(ortho); err == nil {
			if !info.IsDir() {
				return errors.New("正射影像路径已存在且不是目录")
			}
			if entries, err := os.ReadDir(ortho); err != nil {
				return err
			} else if len(entries) > 0 && !spec.Overwrite {
				return errors.New("正射影像目录必须为空或尚不存在，避免覆盖已有成果")
			}
		} else if !os.IsNotExist(err) {
			return err
		}
		spec.OrthophotoOutput = ortho
	}
	return nil
}

func normalize(spec Spec) (Spec, error) {
	if strings.TrimSpace(spec.Input) == "" {
		return Spec{}, errors.New("缺少输入目录")
	}
	if strings.TrimSpace(spec.Output) == "" {
		return Spec{}, errors.New("缺少输出目录")
	}
	input, err := filepath.Abs(spec.Input)
	if err != nil {
		return Spec{}, err
	}
	output, err := filepath.Abs(spec.Output)
	if err != nil {
		return Spec{}, err
	}
	if spec.Type != Gaussian && (spec.Quality != "" || spec.DisableTerrain || spec.GaussianEngine != "" || spec.TextureEnhance != "" || spec.SemanticAnalysis || spec.SemanticBackend != "" || spec.SemanticExport || spec.SourceJobID != "") {
		return Spec{}, errors.New("quality、gaussianEngine、textureEnhance、disableTerrain 与语义分析选项仅适用于高斯建模")
	}
	spec.SemanticBackend = strings.TrimSpace(spec.SemanticBackend)
	spec.SourceJobID = strings.TrimSpace(spec.SourceJobID)
	if spec.Type == Gaussian {
		if spec.GaussianEngine != "" && spec.GaussianEngine != GaussianMesh && spec.GaussianEngine != GaussianCUDA && spec.GaussianEngine != GaussianBrush && spec.GaussianEngine != GaussianOpenMVS && spec.GaussianEngine != GaussianSemantic {
			return Spec{}, errors.New("未知的照片建模引擎")
		}
		if spec.SemanticBackend != "" &&
			spec.SemanticBackend != "balanced" &&
			spec.SemanticBackend != "detailed" &&
			spec.SemanticBackend != "quick" &&
			spec.SemanticBackend != "native_aerial" &&
			spec.SemanticBackend != "hybrid" &&
			spec.SemanticBackend != "mask2former" {
			return Spec{}, errors.New("semanticBackend 必须为 balanced、detailed、quick、native_aerial、hybrid 或 mask2former")
		}
		if spec.TextureEnhance != "" {
			if spec.GaussianEngine != "" && spec.GaussianEngine != GaussianMesh {
				return Spec{}, errors.New("textureEnhance 仅适用于实景网格（mesh）引擎")
			}
			switch spec.TextureEnhance {
			case TextureEnhanceAuto, TextureEnhanceOff, TextureEnhanceStandard, TextureEnhanceUpscale:
			default:
				return Spec{}, errors.New("textureEnhance 必须为 auto、off、standard 或 upscale")
			}
		}
		if spec.GaussianEngine != "" && spec.GaussianEngine != GaussianBrush && spec.DisableTerrain {
			return Spec{}, errors.New("disableTerrain 只适用于 Brush 模式")
		}
		if spec.GaussianEngine == GaussianSemantic {
			if spec.SourceJobID == "" {
				return Spec{}, errors.New("独立语义分析任务必须关联 sourceJobId")
			}
			if spec.Quality == "" {
				spec.Quality = "standard"
			}
			spec.SemanticAnalysis = true
		} else if spec.GaussianEngine == GaussianOpenMVS {
			if spec.Quality != "" && spec.Quality != "full" {
				return Spec{}, errors.New("OpenMVS 仅支持 full 完整重建")
			}
			spec.Quality = "full"
		} else {
			if spec.Quality == "" {
				spec.Quality = "standard"
			}
			if spec.Quality != "quick" && spec.Quality != "balanced" && spec.Quality != "standard" && spec.Quality != "high" {
				return Spec{}, errors.New("高斯质量必须为 quick、balanced、standard 或 high")
			}
		}
		if spec.ForceGimbal || spec.Preview || spec.Geometry != "" || spec.TextureFormat != "" ||
			spec.RebuildTop || spec.TopSealDistance != nil || spec.DracoSpeed != nil ||
			spec.SRS != "" || spec.Origin != "" || spec.Threads != 0 || spec.MemoryBudgetMiB != 0 ||
			spec.TexturePixels || spec.EmbedTextures {
			return Spec{}, errors.New("高斯建模不接受补参或网格转换选项")
		}
	}
	if spec.Type != "" && spec.OrthophotoOutput != "" && spec.GaussianEngine != GaussianMesh {
		return Spec{}, errors.New("orthophotoOutput 仅适用于格式转换或实景网格建模")
	}
	if spec.Type == PhotoParams || spec.Type == Gaussian {
		tool := "图片补参"
		if spec.Type == Gaussian {
			tool = "照片建模"
		}
		if spec.SuperResolution || spec.Fit4K || spec.Overwrite {
			return Spec{}, errors.New(tool + "不接受选区、超分或覆盖选项")
		}
		input, err = filepath.EvalSymlinks(input)
		if err != nil {
			return Spec{}, err
		}
		info, err := os.Stat(input)
		if err != nil {
			return Spec{}, err
		}
		isMP4 := info.Mode().IsRegular() && strings.EqualFold(filepath.Ext(input), ".mp4")
		if isMP4 {
			if spec.Type != Gaussian || spec.GaussianEngine != GaussianMesh {
				return Spec{}, errors.New("MP4 视频直通建模仅支持实景网格（mesh）引擎")
			}
			if !videoframes.ValidInput(input) {
				return Spec{}, errors.New("输入必须是可读取的 MP4 文件")
			}
			if spec.Region != nil && !spec.Region.Valid() {
				return Spec{}, errors.New("视频目标选区无效")
			}
		} else {
			if spec.Region != nil {
				return Spec{}, errors.New(tool + "不接受选区、超分或覆盖选项")
			}
			if !info.IsDir() {
				return Spec{}, errors.New("图片输入必须是目录")
			}
		}
		output, err = resolveOutputPath(output)
		if err != nil {
			return Spec{}, err
		}
		if spec.GaussianEngine == GaussianSemantic {
			if filepath.Dir(output) == output {
				return Spec{}, errors.New("语义分析输出目录不能是根目录")
			}
		} else {
			if pathsOverlap(input, output) || filepath.Dir(output) == output {
				return Spec{}, errors.New("请使用独立的" + tool + "输出目录")
			}
			entries, err := os.ReadDir(output)
			if err != nil && !os.IsNotExist(err) {
				return Spec{}, err
			}
			if len(entries) != 0 {
				return Spec{}, errors.New(tool + "输出目录必须为空或尚不存在")
			}
		}
		if err := normalizeOrthophoto(&spec, input, output); err != nil {
			return Spec{}, err
		}
		spec.Input, spec.Output = input, output
		spec.Name = strings.TrimSpace(spec.Name)
		if spec.Name == "" || isGenericTaskSegment(spec.Name) {
			if isMP4 {
				base := strings.TrimSuffix(filepath.Base(input), filepath.Ext(input))
				if !isGenericTaskSegment(base) {
					spec.Name = base
				} else if inferred := InferTaskName(strings.TrimSuffix(input, filepath.Ext(input)), output); inferred != "" {
					spec.Name = inferred
				} else {
					spec.Name = base
				}
			} else if inferred := InferTaskName(input, output); inferred != "" {
				spec.Name = inferred
			} else {
				spec.Name = filepath.Base(input)
			}
		}
		return spec, nil
	}
	if spec.ForceGimbal {
		return Spec{}, errors.New("forceGimbal 仅适用于图片补参")
	}
	if spec.Type == VideoFrames {
		if !videoframes.ValidInput(input) {
			return Spec{}, errors.New("输入必须是可读取的 MP4 文件")
		}
		if spec.Region != nil && !spec.Region.Valid() {
			return Spec{}, errors.New("视频目标选区无效")
		}
		if spec.Overwrite {
			return Spec{}, errors.New("视频抽帧不支持清空输出目录")
		}
		if filepath.Dir(output) == output {
			return Spec{}, errors.New("输出目录不能是根目录")
		}
		if info, err := os.Stat(output); err == nil && !info.IsDir() {
			return Spec{}, errors.New("输出位置必须是目录")
		} else if err != nil && !os.IsNotExist(err) {
			return Spec{}, err
		}
		spec.Input, spec.Output = input, output
		spec.Name = strings.TrimSpace(spec.Name)
		if spec.Name == "" {
			spec.Name = strings.TrimSuffix(filepath.Base(input), filepath.Ext(input))
		}
		return spec, nil
	}
	if spec.Type != "" || spec.Region != nil || spec.SuperResolution || spec.Fit4K {
		return Spec{}, errors.New("任务类型或选区不适用于格式转换")
	}
	if err := normalizeOrthophoto(&spec, input, output); err != nil {
		return Spec{}, err
	}
	info, err := os.Stat(input)
	if err != nil {
		return Spec{}, fmt.Errorf("输入目录不可用：%w", err)
	}
	if !info.IsDir() && (!info.Mode().IsRegular() || !strings.EqualFold(filepath.Ext(input), ".osgb")) {
		return Spec{}, errors.New("输入必须是 OSGB 目录或索引 .osgb 文件")
	}
	if entries, err := os.ReadDir(input); err == nil && len(entries) == 0 {
		return Spec{}, errors.New("输入目录为空")
	}
	if filepath.Dir(output) == output {
		return Spec{}, errors.New("输出目录不能是根目录")
	}
	if samePath(input, output) {
		return Spec{}, errors.New("输出目录不能与输入目录相同")
	}
	if within(output, input) {
		return Spec{}, errors.New("输出目录不能包含输入目录")
	}
	if stat, err := os.Lstat(output); err == nil {
		if stat.Mode()&os.ModeSymlink != 0 {
			if spec.Overwrite {
				return Spec{}, errors.New("输出路径是符号链接，拒绝覆盖")
			}
			stat, err = os.Stat(output)
			if err != nil {
				return Spec{}, err
			}
		}
		if os.SameFile(info, stat) {
			return Spec{}, errors.New("输出目录不能与输入目录相同")
		}
		if !stat.IsDir() {
			return Spec{}, errors.New("输出路径已存在且不是目录")
		}
		if spec.Overwrite {
			if realInput, err := filepath.EvalSymlinks(input); err == nil {
				if realOutput, err := filepath.EvalSymlinks(output); err == nil {
					if samePath(realInput, realOutput) {
						return Spec{}, errors.New("输出目录不能与输入目录相同")
					}
					if within(realOutput, realInput) {
						return Spec{}, errors.New("输出目录不能包含输入目录")
					}
				}
			}
		}
		entries, err := os.ReadDir(output)
		if err != nil {
			return Spec{}, err
		}
		if len(entries) > 0 && !spec.Overwrite {
			return Spec{}, errors.New("输出目录必须为空或尚不存在，避免覆盖已有成果")
		}
	} else if !os.IsNotExist(err) {
		return Spec{}, err
	}
	if spec.Geometry == "" {
		spec.Geometry = "meshopt"
	}
	if spec.TextureFormat == "" {
		spec.TextureFormat = "original"
	}
	if spec.TextureFormat != "original" && spec.TextureFormat != "uastc" && spec.TextureFormat != "etc1s" {
		return spec, errors.New("textureFormat 必须为 original/uastc/etc1s")
	}
	if spec.DracoSpeed != nil && *spec.DracoSpeed != 0 && *spec.DracoSpeed != 5 && *spec.DracoSpeed != 10 {
		return spec, errors.New("dracoSpeed 必须为 0/5/10")
	}
	if spec.Geometry != "raw" && spec.Geometry != "meshopt" && spec.Geometry != "draco" {
		return Spec{}, errors.New("geometry 必须为 raw/meshopt/draco")
	}
	if spec.MemoryBudgetMiB > ^uint64(0)/(1<<20) {
		return Spec{}, errors.New("内存预算过大")
	}
	if spec.Threads < 0 {
		return Spec{}, errors.New("线程数必须为 1..64")
	}
	if spec.Threads == 0 {
		spec.Threads = 2
	}
	if spec.Threads > 64 {
		return Spec{}, errors.New("线程数不能超过 64")
	}
	spec.Input = input
	spec.Output = output
	spec.Name = strings.TrimSpace(spec.Name)
	if spec.Name == "" || isGenericTaskSegment(spec.Name) {
		if inferred := InferTaskName(input, output); inferred != "" {
			spec.Name = inferred
		}
	}
	spec.SRS = strings.TrimSpace(spec.SRS)
	spec.Origin = strings.TrimSpace(spec.Origin)
	return spec, nil
}

func normalizePathForCompare(path string) string {
	cleaned := filepath.Clean(path)
	if runtime.GOOS == "windows" {
		return strings.ToLower(cleaned)
	}
	return cleaned
}

func samePath(a, b string) bool {
	return normalizePathForCompare(a) == normalizePathForCompare(b)
}

func within(parent, child string) bool {
	relative, err := filepath.Rel(normalizePathForCompare(parent), normalizePathForCompare(child))
	if err != nil {
		return false
	}
	if relative == "." {
		return true
	}
	if relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) || filepath.IsAbs(relative) {
		return false
	}
	return true
}

func pathsOverlap(a, b string) bool {
	return samePath(a, b) || within(a, b) || within(b, a)
}

// clearOutputDir 在允许覆盖的场景下同步清空已有输出目录，确保返回前旧成果（如 tileset.json）已移除。
func clearOutputDir(output string) error {
	info, err := os.Lstat(output)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("无法检查已有输出目录：%w", err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return errors.New("输出路径是符号链接，拒绝覆盖")
	}
	if !info.IsDir() {
		return errors.New("输出路径已存在且不是目录")
	}
	entries, err := os.ReadDir(output)
	if err != nil {
		return fmt.Errorf("无法读取已有输出目录：%w", err)
	}
	for _, entry := range entries {
		if err := os.RemoveAll(filepath.Join(output, entry.Name())); err != nil {
			return fmt.Errorf("无法清空已有输出目录：%w", err)
		}
	}
	if err := os.Remove(output); err != nil && !os.IsNotExist(err) {
		// Windows 下若目录本身被资源管理器等短暂占用但内部已清空，保留空目录供转换器直接发布。
		remaining, readErr := os.ReadDir(output)
		if readErr != nil || len(remaining) > 0 {
			return fmt.Errorf("无法移除已有输出目录：%w", err)
		}
	}
	return nil
}

func normalizeLevel(level string) string {
	switch strings.ToLower(strings.TrimSpace(level)) {
	case "error", "err":
		return "error"
	case "warn", "warning":
		return "warn"
	case "debug":
		return "debug"
	default:
		return "info"
	}
}

var genericTaskSegments = map[string]struct{}{
	"out": {}, "output": {}, "outputs": {},
	"3dtiles": {}, "3d_tiles": {}, "tiles_3d": {}, "tiles": {}, "tileset": {},
	"b3dm": {}, "b3dms": {}, "glb": {}, "gltf": {},
	"result": {}, "results": {}, "dist": {}, "build": {}, "export": {},
	"terra_osgbs": {}, "terra_osgb": {}, "terra_b3dms": {}, "terra_b3dm": {}, "terra_pcd": {},
	"osgb": {}, "osgbs": {}, "pcd": {}, "data": {}, "model": {}, "models": {}, "pc": {},
	"block": {}, "blocks": {}, "production": {}, "productions": {},
	"photos": {}, "photo": {}, "images": {}, "image": {}, "frames": {},
	"jinggou_out": {}, "mesh": {}, "gaussian": {}, "orthophoto": {},
}

func isAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func isDriveRootSegment(s string) bool {
	return len(s) == 2 && s[1] == ':' && ((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= 'A' && s[0] <= 'Z'))
}

func isGenericTaskSegment(seg string) bool {
	s := strings.TrimSpace(seg)
	if s == "" || s == "." || s == ".." || isDriveRootSegment(s) || isAllDigits(s) {
		return true
	}
	lower := strings.ToLower(s)
	if _, ok := genericTaskSegments[lower]; ok {
		return true
	}
	for _, suffix := range []string{"-3dtiles", "_3dtiles", "-mesh", "_mesh", "-gaussian", "_gaussian"} {
		if base, ok := strings.CutSuffix(lower, suffix); ok && isGenericTaskSegment(base) {
			return true
		}
	}
	return false
}

func cleanTaskSegment(seg string) string {
	s := strings.TrimSpace(seg)
	for _, marker := range []string{"-prepared-", "-frames-"} {
		idx := strings.LastIndex(strings.ToLower(s), marker)
		if idx <= 0 {
			continue
		}
		tail := s[idx+len(marker):]
		if len(tail) >= 16 && isHexString(tail) {
			return strings.TrimSpace(s[:idx])
		}
	}
	return s
}

func isHexString(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

func splitPathSegments(p string) []string {
	parts := strings.FieldsFunc(p, func(r rune) bool { return r == '/' || r == '\\' })
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func pickProjectSegment(rawPath string, stripOsgbFile bool) string {
	segs := splitPathSegments(rawPath)
	if stripOsgbFile && len(segs) > 0 && strings.HasSuffix(strings.ToLower(segs[len(segs)-1]), ".osgb") {
		segs = segs[:len(segs)-1]
	}
	for i := len(segs) - 1; i >= 0; i-- {
		cleaned := cleanTaskSegment(segs[i])
		if !isGenericTaskSegment(cleaned) {
			return cleaned
		}
	}
	return ""
}

// InferTaskName 从输出/输入路径中提取有意义的项目名称，跳过诸如 out、photos、jinggou_out、terra_osgbs、models、pc、0 等通用层级。
func InferTaskName(input, output string) string {
	outSegs := splitPathSegments(output)
	if len(outSegs) > 0 {
		last := cleanTaskSegment(outSegs[len(outSegs)-1])
		if !isGenericTaskSegment(last) {
			return last
		}
	}
	if name := pickProjectSegment(output, false); name != "" {
		return name
	}
	if name := pickProjectSegment(input, true); name != "" {
		return name
	}
	if len(outSegs) > 0 {
		return outSegs[len(outSegs)-1]
	}
	inSegs := splitPathSegments(input)
	if len(inSegs) > 0 {
		return inSegs[len(inSegs)-1]
	}
	return ""
}

func newID() string {
	buf := make([]byte, 8)
	if _, err := rand.Read(buf); err != nil {
		return fmt.Sprintf("job-%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(buf)
}
