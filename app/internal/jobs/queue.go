package jobs

import (
	"runtime"

	"github.com/pbnjay/memory"
)

// Each tool owns a FIFO, worker slots and a wakeup signal. History, events and
// output-path reservations remain shared so the overview and old IDs stay valid.
type toolQueue struct {
	pending []string
	running int
	limit   int
	wake    chan struct{}
}

func (q *toolQueue) signal() {
	select {
	case q.wake <- struct{}{}:
	default:
	}
}

func (q *toolQueue) remove(id string) {
	for i, queued := range q.pending {
		if queued == id {
			q.pending = append(q.pending[:i], q.pending[i+1:]...)
			return
		}
	}
}

const Conversions = "conversions"

// QueueName maps the empty conversion type in persisted specs to its public route.
func (s Spec) QueueName() string {
	if s.Type == "" {
		return Conversions
	}
	return s.Type
}

type ConversionDefaults struct {
	Threads         int    `json:"threads"`
	MemoryBudgetMiB uint64 `json:"memoryBudgetMiB"`
}

func hostDefaults(slots int) ConversionDefaults {
	// Leave CPU time for video decoding and single-threaded photo preparation.
	threads := min(2, max(1, (runtime.GOMAXPROCS(0)-2)/slots))
	ramMiB := memory.TotalMemory() >> 20
	if ramMiB == 0 {
		ramMiB = 4096
	}
	// Reserve at least half of host RAM for other queues and the OS. The native
	// budget throttles additional files, but a single large file can exceed it.
	budget := max(uint64(1), min(uint64(2048), ramMiB/2/uint64(slots)))
	return ConversionDefaults{Threads: threads, MemoryBudgetMiB: budget}
}

func (m *Manager) ConversionDefaults() ConversionDefaults { return m.defaults }
func (m *Manager) QueueLimits() map[string]int {
	limits := make(map[string]int, len(m.queues))
	for name, queue := range m.queues {
		limits[name] = queue.limit
	}
	return limits
}
