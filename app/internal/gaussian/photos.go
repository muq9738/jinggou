package gaussian

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/photoset"
)

// flightPhotos trims a photo folder to its drone flight. prepare.py aligns the model to GPS only
// when every photo has a position, so one screenshot or phone photo leaves the whole model
// without geographic coordinates, and extra cameras weaken calibration. A folder without a
// positioned drone flight, such as a phone capture for splatting, is reconstructed as it is.
// The links live in work and are removed with it.
func flightPhotos(input, work string, sink jobs.Sink) (string, error) {
	if info, err := os.Stat(input); err != nil || !info.IsDir() {
		return input, nil
	}
	sel, err := photoset.Choose(input)
	if _, rejected := errors.AsType[*photoset.Rejected](err); rejected {
		sink.Log("info", "照片中没有可用的带定位无人机航拍批次，按原目录建模")
		return input, nil
	}
	if err != nil || len(sel.Excluded) == 0 {
		return input, nil // reconstruction reports folders it cannot read
	}
	dir := filepath.Join(work, "flight-photos")
	if err := sel.Link(dir); err != nil {
		return "", err
	}
	sink.Log("warn", fmt.Sprintf("选用 %s 的 %d 张照片，排除 %d 张：%s", sel.Camera, len(sel.Kept), len(sel.Excluded), photoset.Summary(sel.Excluded)))
	return dir, nil
}
