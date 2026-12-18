package gaussian

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
)

type mvsReference struct{ Transform []float64 }

type mvsPreview struct {
	URI, Mode string
	Inferred  int
}

// A view can change which splats are shown, never the photo measurement space.
func checkMVSSurface(output, name string, geo *mvsReference, count, measurePoints int, preview *mvsPreview) error {
	var tiles struct {
		Asset struct {
			Extras struct {
				MVSSurface   *struct{ Version, Count int }
				VisualLayers *struct {
					Version, Inferred int
					Mode              string
				}
			}
		}
		Root struct {
			Transform []float64
			Content   struct{ URI string }
		}
	}
	data, err := os.ReadFile(filepath.Join(output, name))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, &tiles); err != nil {
		return err
	}
	if preview != nil {
		layers := tiles.Asset.Extras.VisualLayers
		if tiles.Root.Content.URI != preview.URI || (preview.Inferred > 0 && layers == nil) ||
			(layers != nil && (layers.Version != 1 || layers.Inferred != preview.Inferred || layers.Mode != preview.Mode)) {
			return errors.New("预览模型与高斯分层记录不一致")
		}
	}
	surface := tiles.Asset.Extras.MVSSurface
	info, err := os.Stat(filepath.Join(output, "surface.bin"))
	if geo == nil {
		if surface != nil || len(tiles.Root.Transform) > 0 || measurePoints != 0 || !os.IsNotExist(err) {
			return errors.New("无定位模型不能发布米制测量表面")
		}
		return nil
	}
	if len(tiles.Root.Transform) != 16 || !slices.Equal(tiles.Root.Transform, geo.Transform) ||
		surface == nil || surface.Version != 1 || surface.Count != count || measurePoints != count ||
		err != nil || !info.Mode().IsRegular() || info.Size() != 36*int64(count) {
		return errors.New("独立测量表面不完整或与模型坐标不一致")
	}
	return nil
}
