//go:build unix

package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/muq9738/jinggou/app/internal/jobs"
	"github.com/muq9738/jinggou/app/internal/photoset"
	"github.com/muq9738/jinggou/app/internal/photoset/photofixture"
)

// photoParamsNative copies the photos it is given like the native processor and writes its
// reports with the input paths it saw. $SAW records the input folder and its photos.
const photoParamsNative = `if [ "$1" = "--capabilities" ]; then
 echo '{"protocolVersion":1,"jsonEvents":true,"cancelFile":true,"photoParams":true,"defaults":{"geometry":"meshopt","threads":2}}'; exit 0
fi
[ "$1" = "--photo-params" ] || exit 9
in="$2"; stage="$3"; out="$4"
echo "$in" > "$SAW"
rows=""; n=0
for rel in $(cd "$in" && find . -type f -iname '*.jpg' | sed 's|^\./||' | sort); do
 mkdir -p "$stage/photos/$(dirname "$rel")"; cp "$in/$rel" "$stage/photos/$rel"; echo "$rel" >> "$SAW"
 [ -n "$rows" ] && rows="$rows,"
 rows="$rows{\"filePath\":\"$in/$rel\",\"relativePath\":\"$rel\",\"latitude\":23.123456789012345}"; n=$((n+1))
done
echo "CoordinateSystem" > "$stage/POS_residual_of_camera.csv"
echo "{\"inputDir\":\"$in\",\"files\":[$rows]}" > "$stage/uav-report.json"
echo "{\"done\":$n,\"total\":$n}"
echo "{\"inputDir\":\"$in\",\"photos\":\"$out/photos\",\"posCsvPath\":\"$out/POS_residual_of_camera.csv\",\"reportPath\":\"$out/uav-report.json\",\"summary\":{\"total\":$n,\"compensated\":0}}"
`

func TestPhotoParamsPreparesOnlyTheFlight(t *testing.T) {
	source, output := prepareDirs(t)
	files := map[string]photofixture.Shot{"shot.jpg": photofixture.Screenshot, "IMG_1.jpg": photofixture.Phone}
	for i := range 4 {
		files[fmt.Sprintf("flight/DJI_%04d.JPG", i)] = photofixture.Drone
	}
	photofixture.Write(t, source, files)
	saw := filepath.Join(t.TempDir(), "saw")
	t.Setenv("SAW", saw)
	e := &Exec{Binary: writeScript(t, photoParamsNative)}
	rec := &recorder{}
	result, err := e.photoParams(context.Background(), jobs.Spec{Type: jobs.PhotoParams, Input: source, Output: output}, rec)
	if err != nil {
		t.Fatal(err)
	}
	seen, _ := os.ReadFile(saw)
	lines := strings.Fields(string(seen))
	if lines[0] == source || !slices.Equal(lines[1:], []string{"flight/DJI_0000.JPG", "flight/DJI_0001.JPG", "flight/DJI_0002.JPG", "flight/DJI_0003.JPG"}) {
		t.Fatalf("native saw %v", lines)
	}
	if _, err := os.Stat(lines[0]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the folder of links must be removed: %v", err)
	}
	if !slices.ContainsFunc(rec.logs, func(s string) bool { return strings.Contains(s, "选用 DJI FC7703 的 4 张照片，排除 2 张") }) {
		t.Fatalf("logs %v", rec.logs)
	}
	var report struct {
		InputDir  string `json:"inputDir"`
		Photos    string `json:"photos"`
		Selection struct {
			Camera   string              `json:"camera"`
			Photos   int                 `json:"photos"`
			Excluded []photoset.Excluded `json:"excluded"`
		} `json:"selection"`
	}
	if err := json.Unmarshal(result.Report, &report); err != nil {
		t.Fatal(err)
	}
	if report.InputDir != source || report.Photos != filepath.Join(output, "photos") || report.Selection.Camera != "DJI FC7703" ||
		report.Selection.Photos != 4 || len(report.Selection.Excluded) != 2 {
		t.Fatalf("job report %s", result.Report)
	}
	details, err := os.ReadFile(filepath.Join(output, "uav-report.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(details), `"filePath": "`+filepath.Join(source, "flight/DJI_0000.JPG")+`"`) ||
		!strings.Contains(string(details), `"inputDir": "`+source+`"`) || !strings.Contains(string(details), "23.123456789012345") ||
		strings.Contains(string(details), lines[0]) {
		t.Fatalf("uav-report.json %s", details)
	}
	published, _ := filepath.Glob(filepath.Join(output, "photos", "flight", "*.JPG"))
	if len(published) != 4 {
		t.Fatalf("published %v", published)
	}
}

func TestPhotoParamsKeepsACleanFlightInPlace(t *testing.T) {
	source, output := prepareDirs(t)
	photofixture.Write(t, source, map[string]photofixture.Shot{"DJI_1.JPG": photofixture.Drone, "DJI_2.JPG": photofixture.Drone, "DJI_3.JPG": photofixture.Drone})
	saw := filepath.Join(t.TempDir(), "saw")
	t.Setenv("SAW", saw)
	e := &Exec{Binary: writeScript(t, photoParamsNative)}
	if _, err := e.photoParams(context.Background(), jobs.Spec{Type: jobs.PhotoParams, Input: source, Output: output}, &recorder{}); err != nil {
		t.Fatal(err)
	}
	if seen, _ := os.ReadFile(saw); strings.Fields(string(seen))[0] != source {
		t.Fatalf("a folder without other photos is read in place: %s", seen)
	}
}

func TestPhotoParamsRejectsScreenshots(t *testing.T) {
	source, output := prepareDirs(t)
	photofixture.Write(t, source, map[string]photofixture.Shot{"a.jpg": photofixture.Screenshot, "b.jpg": photofixture.Screenshot, "c.jpg": photofixture.Screenshot})
	saw := filepath.Join(t.TempDir(), "saw")
	t.Setenv("SAW", saw)
	e := &Exec{Binary: writeScript(t, photoParamsNative)}
	_, err := e.photoParams(context.Background(), jobs.Spec{Type: jobs.PhotoParams, Input: source, Output: output}, &recorder{})
	if err == nil || !strings.Contains(err.Error(), "目录中没有无人机原图：3 张照片均不可用（3 张没有 EXIF") {
		t.Fatalf("error %v", err)
	}
	if _, err := os.Stat(saw); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("native must not run for a rejected folder")
	}
	if _, err := os.Stat(output); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("nothing is published for a rejected folder")
	}
}
