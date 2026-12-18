package gaussian

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestExportSemanticSurveyGeneratesCSVGeoJSONDXF(t *testing.T) {
	semDir := t.TempDir()
	manifest := `{
  "schema": "uavtools.semantic_assets.v1",
  "scene_id": "TEST_SURVEY_01",
  "coordinate_frame": {
    "type": "local_enu_z_up",
    "enu_to_ecef_column_major": [
      -0.8660254, 0.5, 0.0, 0.0,
      -0.25, -0.4330127, 0.8660254, 0.0,
      0.4330127, 0.75, 0.5, 0.0,
      -2765000.0, 4789000.0, 3170000.0, 1.0
    ]
  },
  "instances": [
    {
      "instance_id": 101,
      "object_id": "building_001",
      "semantic_class_id": 5,
      "semantic_class_key": "building",
      "parent_instance_id": null,
      "children_instance_ids": [102],
      "bbox_min": [0, 0, 0],
      "bbox_max": [12, 8, 6.5],
      "oriented_bbox": {"center": [6, 4, 3.25], "extent": [12, 8, 6.5], "yaw_rad": 0.1},
      "area_m2": 96.0,
      "confidence": 0.94,
      "effective_views": 18
    },
    {
      "instance_id": 102,
      "object_id": "roof_001",
      "semantic_class_id": 6,
      "semantic_class_key": "roof",
      "parent_instance_id": 101,
      "children_instance_ids": [103],
      "bbox_min": [0, 0, 6.0],
      "bbox_max": [12, 8, 7.2],
      "oriented_bbox": {"center": [6, 4, 6.6], "extent": [12, 8, 1.2], "yaw_rad": 0.1},
      "area_m2": 96.0,
      "confidence": 0.92,
      "effective_views": 16
    },
    {
      "instance_id": 103,
      "object_id": "solar_panel_001",
      "semantic_class_id": 7,
      "semantic_class_key": "solar_panel",
      "parent_instance_id": 102,
      "children_instance_ids": [],
      "bbox_min": [2, 1, 7.2],
      "bbox_max": [10, 5, 7.5],
      "oriented_bbox": {"center": [6, 3, 7.35], "extent": [8, 4, 0.3], "yaw_rad": 0.1},
      "area_m2": 32.0,
      "confidence": 0.89,
      "effective_views": 14
    },
    {
      "instance_id": 104,
      "object_id": "tree_canopy_001",
      "semantic_class_id": 8,
      "semantic_class_key": "tree_canopy",
      "parent_instance_id": null,
      "children_instance_ids": [],
      "bbox_min": [11, 2, 0],
      "bbox_max": [17, 8, 9.5],
      "oriented_bbox": {"center": [14, 5, 4.75], "extent": [6, 6, 9.5], "yaw_rad": 0.0},
      "area_m2": 28.0,
      "confidence": 0.88,
      "effective_views": 12
    }
  ]
}`
	if err := os.WriteFile(filepath.Join(semDir, "semantic_manifest.json"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}

	res, err := ExportSemanticSurvey(semDir)
	if err != nil {
		t.Fatalf("ExportSemanticSurvey failed: %v", err)
	}
	if !res.Georeferenced {
		t.Fatal("expected georeferenced=true for ECEF matrix")
	}
	if res.Summary.BuildingCount != 1 || res.Summary.RoofCount != 1 || res.Summary.SolarCount != 1 || res.Summary.TreeCount != 1 {
		t.Fatalf("unexpected summary counts: %+v", res.Summary)
	}
	if res.Summary.RoofAreaM2 != 96.0 || res.Summary.SolarAreaM2 != 32.0 {
		t.Fatalf("unexpected summary areas: %+v", res.Summary)
	}
	if res.Summary.ShadedRoofCount != 1 {
		t.Fatalf("expected nearby taller tree to trigger roof shading hint, got %+v", res.Summary)
	}

	csvRaw, err := os.ReadFile(filepath.Join(semDir, res.CSV))
	if err != nil {
		t.Fatalf("missing CSV: %v", err)
	}
	if !strings.HasPrefix(string(csvRaw), "\xef\xbb\xbf对象编号,") || !strings.Contains(string(csvRaw), "solar_panel_001") {
		t.Fatalf("unexpected CSV content:\n%s", string(csvRaw))
	}

	gjRaw, err := os.ReadFile(filepath.Join(semDir, res.GeoJSON))
	if err != nil {
		t.Fatalf("missing GeoJSON: %v", err)
	}
	var fc map[string]any
	if err := json.Unmarshal(gjRaw, &fc); err != nil {
		t.Fatalf("invalid GeoJSON: %v", err)
	}
	if fc["type"] != "FeatureCollection" || len(fc["features"].([]any)) != 4 {
		t.Fatalf("unexpected GeoJSON features: %+v", fc)
	}

	dxfRaw, err := os.ReadFile(filepath.Join(semDir, res.DXF))
	if err != nil {
		t.Fatalf("missing DXF: %v", err)
	}
	if !strings.Contains(string(dxfRaw), "SOLAR_PANEL") || !strings.Contains(string(dxfRaw), "POLYLINE") || !strings.Contains(string(dxfRaw), "EOF") {
		t.Fatalf("unexpected DXF content")
	}
}
