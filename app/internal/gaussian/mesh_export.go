package gaussian

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func exportMesh(work, obj, dense string, geo json.RawMessage, jpeg, threads string, convert func(any, ...string) error) (map[string]any, error) {
	return exportMeshWithOptions(work, obj, dense, geo, jpeg, threads, 0, convert)
}

func exportMeshWithOptions(work, obj, dense string, geo json.RawMessage, jpeg, threads string, pcdSpacingMeters float64, convert func(any, ...string) error) (map[string]any, error) {
	output := filepath.Join(work, "output")
	tilesDir := filepath.Join(output, "3dtiles")
	osgb, pcd := filepath.Join(work, "osgb"), filepath.Join(work, "pcd")
	if err := os.MkdirAll(output, 0o755); err != nil {
		return nil, err
	}
	args := []string{"--mesh-to-osgb", obj, osgb, "--input-ply", dense, "--output-pcd", pcd, "--leaf-size", "16", "--jpeg-quality", jpeg, "--threads", threads}
	if pcdSpacingMeters > 0 {
		args = append(args, "--pcd-spacing", fmt.Sprintf("%.5f", pcdSpacingMeters))
	}
	if len(geo) > 0 && string(geo) != "null" {
		var ref struct{ Transform []json.Number }
		if err := json.Unmarshal(geo, &ref); err != nil {
			return nil, err
		}
		if len(ref.Transform) != 16 {
			return nil, fmt.Errorf("无效的 ENU 变换矩阵")
		}
		values := make([]string, 16)
		for i, v := range ref.Transform {
			values[i] = v.String()
		}
		args = append(args, "--enu-frame", strings.Join(values, ","))
	}
	var mesh map[string]any
	if err := convert(&mesh, args...); err != nil {
		return nil, err
	}
	cloud, ok := mesh["pcd"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("点云导出报告缺失")
	}
	if err := convert(nil, osgb, tilesDir, "--geometry", "draco", "--embed-textures", "--rebuild-top", "--preview", "--ortho-resolution", "0.02", "--threads", threads); err != nil {
		return nil, err
	}
	tilesReport := filepath.Join(tilesDir, "conversion-report.json")
	data, err := os.ReadFile(tilesReport)
	if err != nil {
		return nil, err
	}
	var report map[string]any
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err = decoder.Decode(&report); err != nil {
		return nil, err
	}
	for _, key := range []string{"preview", "orthophoto"} {
		product, _ := report[key].(map[string]any)
		if product["status"] != "complete" {
			return nil, fmt.Errorf("%s 导出失败: %v", key, product)
		}
	}
	// Keep 3dtiles/ dedicated to tiles and preview/ so callers can upload it directly.
	_ = os.Remove(tilesReport)
	orthoSrc := filepath.Join(tilesDir, "orthophoto")
	if _, statErr := os.Stat(orthoSrc); statErr == nil {
		if err = os.Rename(orthoSrc, filepath.Join(output, "orthophoto")); err != nil {
			return nil, err
		}
	} else if !os.IsNotExist(statErr) {
		return nil, statErr
	}
	if ortho, ok := report["orthophoto"].(map[string]any); ok {
		ortho["directory"] = "orthophoto"
	}
	if preview, ok := report["preview"].(map[string]any); ok {
		preview["entry"] = "3dtiles/preview/tileset.json"
	}
	root, err := os.Stat(osgb)
	if err != nil {
		return nil, err
	}
	for _, record := range meshObjects(report, "records") {
		if src, _ := record["source"].(string); src != "" {
			rel, ok := relativeToDir(root, src)
			if !ok {
				return nil, fmt.Errorf("无效的 OSGB 来源路径: %s", src)
			}
			record["source"] = filepath.ToSlash(filepath.Join("osgb", rel))
		}
		for _, content := range meshObjects(record, "content") {
			for _, image := range meshObjects(content, "images") {
				if name, _ := image["sourceName"].(string); name != "" {
					image["sourceName"] = filepath.Base(name)
				}
			}
		}
	}
	for _, dir := range []string{osgb, pcd} {
		if err = os.Rename(dir, filepath.Join(output, filepath.Base(dir))); err != nil {
			return nil, err
		}
	}
	report["tilesDir"] = "3dtiles"
	report["tilesEntry"] = "3dtiles/tileset.json"
	mesh["osgbDir"] = "osgb"
	cloud["dir"] = "pcd"
	cloud["file"] = "pcd/cloud_merged.pcd"
	cloud["metadata"] = "pcd/metadata.xml"
	report["mesh"] = mesh
	return report, nil
}

// The converter reports canonical paths (symlinks, junctions and subst drives
// resolved by the C++ runtime), so match the root by file identity, not by prefix.
func relativeToDir(root os.FileInfo, path string) (string, bool) {
	for dir := filepath.Dir(path); ; dir = filepath.Dir(dir) {
		if info, err := os.Stat(dir); err == nil && os.SameFile(root, info) {
			rel, err := filepath.Rel(dir, path)
			return rel, err == nil && filepath.IsLocal(rel)
		}
		if filepath.Dir(dir) == dir {
			return "", false
		}
	}
}

func meshObjects(parent map[string]any, key string) []map[string]any {
	items, _ := parent[key].([]any)
	out := make([]map[string]any, 0, len(items))
	for _, item := range items {
		if v, ok := item.(map[string]any); ok {
			out = append(out, v)
		}
	}
	return out
}
