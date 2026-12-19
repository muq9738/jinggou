package gaussian

import (
	"errors"
	"strings"
)

// MsgArgs holds interpolation parameters for a backend i18n message key.
// Placeholders use "{name}" syntax matching app/web/i18n.js.
type MsgArgs map[string]string

// formatTemplate replaces every "{key}" token in tpl with args[key].
func formatTemplate(tpl string, args MsgArgs) string {
	if len(args) == 0 || !strings.Contains(tpl, "{") {
		return tpl
	}
	out := tpl
	for k, v := range args {
		out = strings.ReplaceAll(out, "{"+k+"}", v)
	}
	return out
}

// CodedError carries a stable i18n key and arguments alongside a Chinese
// fallback string so the UI can translate backend errors into any locale.
type CodedError struct {
	Key  string
	Args MsgArgs
	Zh   string
	Err  error
}

func (e *CodedError) Error() string {
	msg := formatTemplate(e.Zh, e.Args)
	if e.Err != nil {
		if msg == "" {
			return e.Err.Error()
		}
		return msg + "：" + e.Err.Error()
	}
	return msg
}

func (e *CodedError) Unwrap() error { return e.Err }

func codedErr(key, zhTpl string, args MsgArgs, wrapped error) error {
	var copied MsgArgs
	if len(args) > 0 {
		copied = make(MsgArgs, len(args))
		for k, v := range args {
			copied[k] = v
		}
	}
	return &CodedError{Key: key, Args: copied, Zh: zhTpl, Err: wrapped}
}

// ExtractCodedError returns the key, args, and Chinese text if err wraps a *CodedError.
func ExtractCodedError(err error) (key string, args MsgArgs, ok bool) {
	var ce *CodedError
	if errors.As(err, &ce) && ce.Key != "" {
		return ce.Key, ce.Args, true
	}
	return "", nil, false
}

func (st *ComponentStatus) setDetail(key, zhTpl string, args MsgArgs) {
	st.DetailKey = key
	if len(args) > 0 {
		st.DetailArgs = args
	} else {
		st.DetailArgs = nil
	}
	st.Detail = formatTemplate(zhTpl, args)
}

func cloneArgs(args MsgArgs) MsgArgs {
	if len(args) == 0 {
		return nil
	}
	out := make(MsgArgs, len(args))
	for k, v := range args {
		out[k] = v
	}
	return out
}

func (m *RuntimeManager) setStageKey(stage, key, zhTpl string, args MsgArgs, percent int) {
	m.mu.Lock()
	m.task.Stage = stage
	m.task.MessageKey = key
	m.task.MessageArgs = cloneArgs(args)
	m.task.Message = formatTemplate(zhTpl, args)
	if percent >= 0 {
		m.task.Percent = percent
	}
	m.mu.Unlock()
}

func meshErrorKeyFor(msg string) (string, MsgArgs) {
	switch {
	case strings.Contains(msg, "一键下载 OpenMVS"):
		return "be.mesh.needOpenMVS", nil
	case strings.Contains(msg, "texrecon") || strings.Contains(msg, "TextureMesh"):
		return "be.mesh.needTexturer", nil
	default:
		return "be.mesh.detail", MsgArgs{"detail": msg}
	}
}

func cudaErrorKeyFor(msg string) (string, MsgArgs) {
	switch {
	case strings.Contains(msg, "colmap.exe"):
		return "be.cuda.needColmapExe", nil
	case strings.Contains(msg, "COLMAP 路径无效"):
		return "be.cuda.invalidColmapPath", nil
	case strings.Contains(msg, "CUDA PatchMatch"):
		return "be.cuda.needColmapCuda", nil
	case strings.Contains(msg, "PyTorch、gsplat"):
		return "be.cuda.needPyDeps", nil
	default:
		return "be.cuda.detail", MsgArgs{"detail": msg}
	}
}
