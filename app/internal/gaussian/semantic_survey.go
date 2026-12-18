package gaussian

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// SurveyExportResult describes the generated survey ledger and vector footprints.
type SurveyExportResult struct {
	SceneID        string         `json:"scene_id"`
	GeneratedAt    string         `json:"generated_at"`
	Georeferenced  bool           `json:"georeferenced"`
	CSV            string         `json:"csv"`
	GeoJSON        string         `json:"geojson"`
	DXF            string         `json:"dxf"`
	InstanceCount  int            `json:"instance_count"`
	Summary        SurveySummary  `json:"summary"`
	ElapsedSeconds float64        `json:"elapsed_seconds"`
}

// SurveySummary aggregates high-level asset counts and surface areas for business reporting.
type SurveySummary struct {
	BuildingCount   int     `json:"building_count"`
	BuildingAreaM2  float64 `json:"building_area_m2"`
	RoofCount       int     `json:"roof_count"`
	RoofAreaM2      float64 `json:"roof_area_m2"`
	SolarCount      int     `json:"solar_count"`
	SolarAreaM2     float64 `json:"solar_area_m2"`
	TreeCount       int     `json:"tree_count"`
	TreeAreaM2      float64 `json:"tree_area_m2"`
	VehicleCount    int     `json:"vehicle_count"`
	CourtyardCount  int     `json:"courtyard_count"`
	ShadedRoofCount int     `json:"shaded_roof_count"`
}

type surveyManifest struct {
	SceneID         string                 `json:"scene_id"`
	CoordinateFrame map[string]any         `json:"coordinate_frame"`
	Instances       []surveyInstanceRecord `json:"instances"`
}

type surveyInstanceRecord struct {
	InstanceID          int            `json:"instance_id"`
	ObjectID            string         `json:"object_id"`
	SemanticClassID     int            `json:"semantic_class_id"`
	SemanticClassKey    string         `json:"semantic_class_key"`
	ParentInstanceID    *int           `json:"parent_instance_id"`
	ChildrenInstanceIDs []int          `json:"children_instance_ids"`
	BBoxMin             []float64      `json:"bbox_min"`
	BBoxMax             []float64      `json:"bbox_max"`
	OrientedBBox        *surveyOBB     `json:"oriented_bbox"`
	AreaM2              float64        `json:"area_m2"`
	Confidence          float64        `json:"confidence"`
	EffectiveViews      int            `json:"effective_views"`
	QualityHint         string         `json:"quality_hint"`
}

type surveyOBB struct {
	Center []float64 `json:"center"`
	Extent []float64 `json:"extent"`
	YawRad float64   `json:"yaw_rad"`
}

var surveyClassNameZh = map[int]string{
	0:  "未知/遮挡",
	1:  "裸地/地形",
	2:  "道路/硬化地面",
	3:  "院落/围墙",
	4:  "水体",
	5:  "建筑物主体",
	6:  "屋顶",
	7:  "光伏板",
	8:  "树木/树冠",
	9:  "灌木/草地",
	10: "车辆",
	11: "人员/可移动",
	12: "低支持度异常",
}

var surveyDxfLayer = map[int]struct {
	name  string
	color int
}{
	3:  {"COURTYARD_WALL", 42},
	5:  {"BUILDING", 30},
	6:  {"ROOF", 50},
	7:  {"SOLAR_PANEL", 5},
	8:  {"TREE_CANOPY", 3},
	10: {"VEHICLE", 6},
	11: {"PERSON_MOVABLE", 2},
}

func extractEnuToEcef(cf map[string]any) ([16]float64, bool) {
	var m [16]float64
	if cf == nil {
		return m, false
	}
	raw, ok := cf["enu_to_ecef_column_major"].([]any)
	if !ok || len(raw) != 16 {
		return m, false
	}
	for i := 0; i < 16; i++ {
		f, ok := raw[i].(float64)
		if !ok || math.IsNaN(f) || math.IsInf(f, 0) {
			return m, false
		}
		m[i] = f
	}
	// Georeferenced ECEF translation sits near Earth radius (~6.37e6 m).
	tx, ty, tz := m[12], m[13], m[14]
	if math.Sqrt(tx*tx+ty*ty+tz*tz) < 1e6 {
		return m, false
	}
	return m, true
}

func enuToWGS84(m [16]float64, x, y, z float64) (lon, lat, alt float64) {
	// Column-major 4x4 matrix * [x, y, z, 1]^T
	ex := m[0]*x + m[4]*y + m[8]*z + m[12]
	ey := m[1]*x + m[5]*y + m[9]*z + m[13]
	ez := m[2]*x + m[6]*y + m[10]*z + m[14]

	const a = 6378137.0
	const f = 1.0 / 298.257223563
	const e2 = f * (2.0 - f)
	lon = math.Atan2(ey, ex)
	p := math.Hypot(ex, ey)
	lat = math.Atan2(ez, p*(1.0-e2))
	for i := 0; i < 6; i++ {
		sinLat := math.Sin(lat)
		n := a / math.Sqrt(1.0-e2*sinLat*sinLat)
		alt = p/math.Cos(lat) - n
		lat = math.Atan2(ez, p*(1.0-e2*n/(n+alt)))
	}
	sinLat := math.Sin(lat)
	n := a / math.Sqrt(1.0-e2*sinLat*sinLat)
	alt = p/math.Cos(lat) - n
	return lon * 180.0 / math.Pi, lat * 180.0 / math.Pi, alt
}

func instanceFootprintXY(rec surveyInstanceRecord) (corners [][2]float64, cx, cy, zMin, zMax, length, width float64) {
	if len(rec.BBoxMin) == 3 && len(rec.BBoxMax) == 3 {
		zMin = rec.BBoxMin[2]
		zMax = rec.BBoxMax[2]
		cx = 0.5 * (rec.BBoxMin[0] + rec.BBoxMax[0])
		cy = 0.5 * (rec.BBoxMin[1] + rec.BBoxMax[1])
		length = math.Abs(rec.BBoxMax[0] - rec.BBoxMin[0])
		width = math.Abs(rec.BBoxMax[1] - rec.BBoxMin[1])
	}
	if rec.OrientedBBox != nil && len(rec.OrientedBBox.Center) >= 2 && len(rec.OrientedBBox.Extent) >= 2 {
		cx = rec.OrientedBBox.Center[0]
		cy = rec.OrientedBBox.Center[1]
		ex := math.Max(0.05, math.Abs(rec.OrientedBBox.Extent[0]))
		ey := math.Max(0.05, math.Abs(rec.OrientedBBox.Extent[1]))
		if ex >= ey {
			length, width = ex, ey
		} else {
			length, width = ey, ex
		}
		hx, hy := 0.5*ex, 0.5*ey
		c, s := math.Cos(rec.OrientedBBox.YawRad), math.Sin(rec.OrientedBBox.YawRad)
		local := [][2]float64{{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}}
		corners = make([][2]float64, 0, 5)
		for _, pt := range local {
			rx := cx + pt[0]*c - pt[1]*s
			ry := cy + pt[0]*s + pt[1]*c
			corners = append(corners, [2]float64{rx, ry})
		}
		corners = append(corners, corners[0])
		return
	}
	if len(rec.BBoxMin) == 3 && len(rec.BBoxMax) == 3 {
		x0, y0 := rec.BBoxMin[0], rec.BBoxMin[1]
		x1, y1 := rec.BBoxMax[0], rec.BBoxMax[1]
		corners = [][2]float64{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}}
		return
	}
	corners = [][2]float64{{0, 0}, {0.1, 0}, {0.1, 0.1}, {0, 0.1}, {0, 0}}
	return
}

func roundN(v float64, digits int) float64 {
	p := math.Pow10(digits)
	return math.Round(v*p) / p
}

// ExportSemanticSurvey generates Excel-compatible CSV ledger, GeoJSON vector footprints,
// and AutoCAD DXF layer drawings directly from semantic_manifest.json without Python.
func ExportSemanticSurvey(semanticDir string) (SurveyExportResult, error) {
	t0 := time.Now()
	manifestPath := filepath.Join(semanticDir, "semantic_manifest.json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return SurveyExportResult{}, fmt.Errorf("读取 semantic_manifest.json 失败：%w", err)
	}
	var man surveyManifest
	if err := json.Unmarshal(raw, &man); err != nil {
		return SurveyExportResult{}, fmt.Errorf("解析 semantic_manifest.json 失败：%w", err)
	}

	mat, georef := extractEnuToEcef(man.CoordinateFrame)

	byID := make(map[int]surveyInstanceRecord, len(man.Instances))
	type treeInfo struct {
		cx, cy, zMax, radius float64
	}
	var trees []treeInfo
	for _, rec := range man.Instances {
		byID[rec.InstanceID] = rec
		if rec.SemanticClassID == 8 {
			_, cx, cy, _, zMax, l, w := instanceFootprintXY(rec)
			trees = append(trees, treeInfo{cx: cx, cy: cy, zMax: zMax, radius: 0.5 * math.Max(l, w)})
		}
	}

	// Deterministic sort: class priority (building -> roof -> solar -> courtyard -> tree -> vehicle), then area descending.
	classRank := map[int]int{5: 1, 6: 2, 7: 3, 3: 4, 8: 5, 10: 6, 11: 7}
	sorted := make([]surveyInstanceRecord, len(man.Instances))
	copy(sorted, man.Instances)
	sort.Slice(sorted, func(i, j int) bool {
		ri := classRank[sorted[i].SemanticClassID]
		if ri == 0 {
			ri = 99
		}
		rj := classRank[sorted[j].SemanticClassID]
		if rj == 0 {
			rj = 99
		}
		if ri != rj {
			return ri < rj
		}
		if sorted[i].AreaM2 != sorted[j].AreaM2 {
			return sorted[i].AreaM2 > sorted[j].AreaM2
		}
		return sorted[i].InstanceID < sorted[j].InstanceID
	})

	surveyDir := filepath.Join(semanticDir, "exports", "survey")
	if err := os.MkdirAll(surveyDir, 0o755); err != nil {
		return SurveyExportResult{}, err
	}

	// 1) CSV Ledger (UTF-8 BOM for direct Excel opening on Windows/macOS)
	var csvBuf bytes.Buffer
	csvBuf.Write([]byte{0xEF, 0xBB, 0xBF})
	cw := csv.NewWriter(&csvBuf)
	_ = cw.Write([]string{
		"对象编号", "实例ID", "语义类别", "类别键", "所属父对象",
		"投影面积(m²)", "估算高度(m)", "长(m)", "宽(m)",
		"中心东向X(m)", "中心北向Y(m)", "底高Z(m)", "顶高Z(m)",
		"经度(WGS84)", "纬度(WGS84)", "置信度(%)", "有效视角数", "遮挡与质检提示",
	})

	// 2) GeoJSON features
	features := make([]map[string]any, 0, len(sorted))

	// 3) DXF buffer (AC1009 / R12 ASCII)
	var dxf bytes.Buffer
	dxf.WriteString("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC\n")
	dxf.WriteString("0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n8\n")
	for _, layer := range []struct {
		name  string
		color int
	}{
		{"BUILDING", 30}, {"ROOF", 50}, {"SOLAR_PANEL", 5},
		{"TREE_CANOPY", 3}, {"COURTYARD_WALL", 42}, {"VEHICLE", 6},
		{"PERSON_MOVABLE", 2}, {"LABELS", 7},
	} {
		fmt.Fprintf(&dxf, "0\nLAYER\n2\n%s\n70\n0\n62\n%d\n6\nCONTINUOUS\n", layer.name, layer.color)
	}
	dxf.WriteString("0\nENDTAB\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n")

	var summary SurveySummary
	for _, rec := range sorted {
		corners, cx, cy, zMin, zMax, length, width := instanceFootprintXY(rec)
		height := math.Max(0, zMax-zMin)
		parentOID := ""
		if rec.ParentInstanceID != nil {
			if p, ok := byID[*rec.ParentInstanceID]; ok {
				parentOID = p.ObjectID
			}
		}

		// Shading check for roofs and solar panels
		var hints []string
		if strings.TrimSpace(rec.QualityHint) != "" {
			hints = append(hints, rec.QualityHint)
		}
		if rec.SemanticClassID == 6 || rec.SemanticClassID == 7 {
			shaded := false
			for _, tr := range trees {
				dist := math.Hypot(tr.cx-cx, tr.cy-cy)
				if dist <= tr.radius+6.5 && tr.zMax >= zMax-0.5 {
					shaded = true
					break
				}
			}
			if shaded {
				hints = append(hints, "邻近高大树冠可能产生遮挡")
				if rec.SemanticClassID == 6 {
					summary.ShadedRoofCount++
				}
			}
		}
		hintText := strings.Join(hints, "；")

		switch rec.SemanticClassID {
		case 5:
			summary.BuildingCount++
			summary.BuildingAreaM2 += rec.AreaM2
		case 6:
			summary.RoofCount++
			summary.RoofAreaM2 += rec.AreaM2
		case 7:
			summary.SolarCount++
			summary.SolarAreaM2 += rec.AreaM2
		case 8:
			summary.TreeCount++
			summary.TreeAreaM2 += rec.AreaM2
		case 10:
			summary.VehicleCount++
		case 3:
			summary.CourtyardCount++
		}

		lonStr, latStr := "", ""
		var lonVal, latVal float64
		if georef {
			lonVal, latVal, _ = enuToWGS84(mat, cx, cy, zMax)
			lonStr = fmt.Sprintf("%.7f", lonVal)
			latStr = fmt.Sprintf("%.7f", latVal)
		}

		zhName := surveyClassNameZh[rec.SemanticClassID]
		if zhName == "" {
			zhName = rec.SemanticClassKey
		}

		_ = cw.Write([]string{
			rec.ObjectID,
			fmt.Sprintf("%d", rec.InstanceID),
			zhName,
			rec.SemanticClassKey,
			parentOID,
			fmt.Sprintf("%.2f", rec.AreaM2),
			fmt.Sprintf("%.2f", height),
			fmt.Sprintf("%.2f", length),
			fmt.Sprintf("%.2f", width),
			fmt.Sprintf("%.3f", cx),
			fmt.Sprintf("%.3f", cy),
			fmt.Sprintf("%.3f", zMin),
			fmt.Sprintf("%.3f", zMax),
			lonStr,
			latStr,
			fmt.Sprintf("%.1f", rec.Confidence*100.0),
			fmt.Sprintf("%d", rec.EffectiveViews),
			hintText,
		})

		// GeoJSON ring
		ring := make([][]float64, 0, len(corners))
		for _, pt := range corners {
			if georef {
				lo, la, _ := enuToWGS84(mat, pt[0], pt[1], zMax)
				ring = append(ring, []float64{roundN(lo, 7), roundN(la, 7)})
			} else {
				ring = append(ring, []float64{roundN(pt[0], 3), roundN(pt[1], 3)})
			}
		}
		props := map[string]any{
			"instance_id":        rec.InstanceID,
			"object_id":          rec.ObjectID,
			"semantic_class_id":  rec.SemanticClassID,
			"semantic_class_key": rec.SemanticClassKey,
			"semantic_class_zh":  zhName,
			"parent_object_id":   parentOID,
			"area_m2":            roundN(rec.AreaM2, 2),
			"height_m":           roundN(height, 2),
			"length_m":           roundN(length, 2),
			"width_m":            roundN(width, 2),
			"z_min_m":            roundN(zMin, 3),
			"z_max_m":            roundN(zMax, 3),
			"confidence":         roundN(rec.Confidence, 4),
			"effective_views":    rec.EffectiveViews,
			"hint":               hintText,
		}
		if georef {
			props["center_lon"] = roundN(lonVal, 7)
			props["center_lat"] = roundN(latVal, 7)
		}
		features = append(features, map[string]any{
			"type": "Feature",
			"id":   rec.ObjectID,
			"geometry": map[string]any{
				"type":        "Polygon",
				"coordinates": [][][]float64{ring},
			},
			"properties": props,
		})

		// DXF closed POLYLINE + TEXT label
		layer := "BUILDING"
		if l, ok := surveyDxfLayer[rec.SemanticClassID]; ok {
			layer = l.name
		}
		fmt.Fprintf(&dxf, "0\nPOLYLINE\n8\n%s\n66\n1\n70\n1\n10\n0.0\n20\n0.0\n30\n%.3f\n", layer, zMax)
		for i := 0; i < len(corners)-1; i++ {
			fmt.Fprintf(&dxf, "0\nVERTEX\n8\n%s\n10\n%.3f\n20\n%.3f\n30\n%.3f\n", layer, corners[i][0], corners[i][1], zMax)
		}
		fmt.Fprintf(&dxf, "0\nSEQEND\n8\n%s\n", layer)
		if rec.AreaM2 >= 4.0 {
			label := fmt.Sprintf("%s %.1fm2", rec.ObjectID, rec.AreaM2)
			fmt.Fprintf(&dxf, "0\nTEXT\n8\nLABELS\n10\n%.3f\n20\n%.3f\n30\n%.3f\n40\n0.6\n1\n%s\n", cx, cy, zMax+0.2, label)
		}
	}
	cw.Flush()
	dxf.WriteString("0\nENDSEC\n0\nEOF\n")

	summary.BuildingAreaM2 = roundN(summary.BuildingAreaM2, 2)
	summary.RoofAreaM2 = roundN(summary.RoofAreaM2, 2)
	summary.SolarAreaM2 = roundN(summary.SolarAreaM2, 2)
	summary.TreeAreaM2 = roundN(summary.TreeAreaM2, 2)

	csvPath := filepath.Join(surveyDir, "asset_ledger.csv")
	geojsonPath := filepath.Join(surveyDir, "asset_footprints.geojson")
	dxfPath := filepath.Join(surveyDir, "asset_footprints.dxf")

	if err := os.WriteFile(csvPath, csvBuf.Bytes(), 0o644); err != nil {
		return SurveyExportResult{}, err
	}

	crsNote := "Local ENU meters (not georeferenced)"
	if georef {
		crsNote = "WGS84 EPSG:4326 (lon, lat)"
	}
	fc := map[string]any{
		"type":          "FeatureCollection",
		"name":          man.SceneID + "_semantic_footprints",
		"georeferenced": georef,
		"crs_note":      crsNote,
		"summary":       summary,
		"features":      features,
	}
	gjBytes, err := json.MarshalIndent(fc, "", "  ")
	if err != nil {
		return SurveyExportResult{}, err
	}
	gjBytes = append(gjBytes, '\n')
	if err := os.WriteFile(geojsonPath, gjBytes, 0o644); err != nil {
		return SurveyExportResult{}, err
	}
	if err := os.WriteFile(dxfPath, dxf.Bytes(), 0o644); err != nil {
		return SurveyExportResult{}, err
	}

	res := SurveyExportResult{
		SceneID:        man.SceneID,
		GeneratedAt:    time.Now().UTC().Format(time.RFC3339),
		Georeferenced:  georef,
		CSV:            "exports/survey/asset_ledger.csv",
		GeoJSON:        "exports/survey/asset_footprints.geojson",
		DXF:            "exports/survey/asset_footprints.dxf",
		InstanceCount:  len(sorted),
		Summary:        summary,
		ElapsedSeconds: roundN(time.Since(t0).Seconds(), 3),
	}

	// Non-destructively attach survey_exports record into semantic_manifest.json
	var fullDoc map[string]any
	if json.Unmarshal(raw, &fullDoc) == nil {
		fullDoc["survey_exports"] = res
		if updated, err := json.MarshalIndent(fullDoc, "", "  "); err == nil {
			updated = append(updated, '\n')
			tmp := manifestPath + ".tmp"
			if os.WriteFile(tmp, updated, 0o644) == nil {
				_ = os.Rename(tmp, manifestPath)
			}
		}
	}

	return res, nil
}
