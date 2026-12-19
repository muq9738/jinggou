package gaussian

import (
	"errors"
	"strings"
	"testing"
)

func TestCodedErrorAndFormatTemplate(t *testing.T) {
	inner := errors.New("disk full")
	err := codedErr("be.test.sample", "无法处理 {name}", MsgArgs{"name": "colmap"}, inner)
	if !strings.Contains(err.Error(), "无法处理 colmap") || !strings.Contains(err.Error(), "disk full") {
		t.Fatalf("unexpected error string: %q", err.Error())
	}
	if !errors.Is(err, inner) {
		t.Fatal("expected Unwrap to preserve inner error")
	}
	key, args, ok := ExtractCodedError(err)
	if !ok || key != "be.test.sample" || args["name"] != "colmap" {
		t.Fatalf("unexpected extracted coded error: ok=%v key=%q args=%v", ok, key, args)
	}
	var st ComponentStatus
	st.setDetail("be.python.ready", "Python {ver}（基础依赖齐全）", MsgArgs{"ver": "3.11.8"})
	if st.DetailKey != "be.python.ready" || st.DetailArgs["ver"] != "3.11.8" || !strings.Contains(st.Detail, "3.11.8") {
		t.Fatalf("unexpected ComponentStatus detail: %+v", st)
	}
	if k, _ := meshErrorKeyFor("请在「引擎管理」中一键下载 OpenMVS v2.4.0"); k != "be.mesh.needOpenMVS" {
		t.Fatalf("unexpected mesh key: %q", k)
	}
	if k, _ := cudaErrorKeyFor("请通过 JINGGOU_COLMAP 指定支持 CUDA PatchMatch 的 COLMAP"); k != "be.cuda.needColmapCuda" {
		t.Fatalf("unexpected cuda key: %q", k)
	}
}
