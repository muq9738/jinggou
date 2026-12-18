package gaussian

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestResolveAndInspectSemanticRuntime(t *testing.T) {
	rt, err := DiscoverSemantic(context.Background(), "", t.TempDir(), nil)
	if err != nil {
		t.Skipf("no native or python semantic runtime present on host: %v", err)
	}
	if rt.Device == "" {
		t.Fatal("expected non-empty semantic compute device")
	}

	mgr := NewRuntimeManager("", t.TempDir(), nil)
	defer mgr.Close()
	st := mgr.Inspect(context.Background())
	if !st.Semantic.Ready {
		t.Fatalf("expected RuntimeStatus.Semantic.Ready=true, got detail=%q", st.Semantic.Detail)
	}
	wantPath := filepath.Clean(rt.Python)
	if rt.IsNative {
		wantPath = filepath.Clean(rt.NativeBin)
	}
	if st.Semantic.Path != wantPath {
		t.Fatalf("expected semantic runtime path %q, got %q", wantPath, st.Semantic.Path)
	}
}

func TestDiscoverSemanticNativeZeroPython(t *testing.T) {
	nativeBin := ResolveSemanticNativeBin("", t.TempDir(), RuntimeSettings{})
	modelsDir := ResolveSemanticModelsDir("", t.TempDir(), RuntimeSettings{})
	if nativeBin == "" || modelsDir == "" {
		t.Skip("native jinggou-semantic binary or exported static ONNX models not present on host")
	}
	t.Setenv("JINGGOU_SEMANTIC_PYTHON", filepath.Join(t.TempDir(), "no-python"))
	rt, err := DiscoverSemantic(context.Background(), "", t.TempDir(), nil)
	if err != nil {
		t.Fatalf("expected native zero-Python discovery to succeed, got err: %v", err)
	}
	if !rt.IsNative || !rt.NativeReady2D {
		t.Fatalf("expected IsNative=true and NativeReady2D=true, got %+v", rt)
	}
	if rt.Python != "" {
		t.Fatalf("expected empty Python path in native mode, got %q", rt.Python)
	}
	if len(rt.Models) < 2 {
		t.Fatalf("expected >=2 exported native models, got %v", rt.Models)
	}
}

func TestResolveNativeSemanticDevicePrefersGPU2DOverCpuSimd3D(t *testing.T) {
	// Windows machine without uav_semantic_cuda.dll reports Accelerator=cpu_simd but Preferred2DEP=CUDA.
	// DiscoverSemantic must not lock 2D inference to cpu_simd.
	got := resolveNativeSemanticDevice("auto", nativeSemanticCaps{
		Accelerator:   "cpu_simd",
		Preferred2DEP: "CUDA",
	})
	if got != "cuda" {
		t.Fatalf("expected device=cuda for Windows cpu_simd+CUDA, got %q", got)
	}

	gotTrt := resolveNativeSemanticDevice("", nativeSemanticCaps{
		Accelerator:   "cpu_simd",
		Preferred2DEP: "TensorRT",
	})
	if gotTrt != "tensorrt" {
		t.Fatalf("expected device=tensorrt, got %q", gotTrt)
	}

	gotCPU := resolveNativeSemanticDevice("cpu", nativeSemanticCaps{
		Accelerator:   "cpu_simd",
		Preferred2DEP: "CUDA",
	})
	if gotCPU != "cpu" {
		t.Fatalf("expected explicit cpu override to be preserved, got %q", gotCPU)
	}

	gotMetal := resolveNativeSemanticDevice("auto", nativeSemanticCaps{
		Accelerator:   "apple_metal",
		Preferred2DEP: "Metal-MPSGraph(W8A16)",
	})
	if gotMetal != "apple_metal" {
		t.Fatalf("expected apple_metal on macOS, got %q", gotMetal)
	}
}

func TestResolveWindowsSemanticOrtLibOrder(t *testing.T) {
	t.Setenv("UAV_SEMANTIC_ORT_LIB", "")
	tmp := t.TempDir()
	modelsDir := filepath.Join(tmp, "models")
	ortDir := filepath.Join(modelsDir, "ort")
	colmapDir := filepath.Join(tmp, "rt", "colmap", "bin")
	if err := os.MkdirAll(ortDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(colmapDir, 0o755); err != nil {
		t.Fatal(err)
	}
	colmapOrt := filepath.Join(colmapDir, "onnxruntime.dll")
	if err := os.WriteFile(colmapOrt, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := RuntimeSettings{RuntimeDir: filepath.Join(tmp, "rt")}
	if got := resolveWindowsSemanticOrtLib("", tmp, modelsDir, cfg); got != colmapOrt {
		t.Fatalf("expected fallback to colmap ORT %q, got %q", colmapOrt, got)
	}
	modelOrt := filepath.Join(ortDir, "onnxruntime.dll")
	if err := os.WriteFile(modelOrt, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := resolveWindowsSemanticOrtLib("", tmp, modelsDir, cfg); got != modelOrt {
		t.Fatalf("expected models/ort/onnxruntime.dll %q to take priority over colmap, got %q", modelOrt, got)
	}
}
