package web

import (
	"path"
	"regexp"
	"testing"
)

// Unknown static paths normally fall back to the SPA with a successful HTTP
// status. Check the actual embedded files so imports cannot silently serve HTML.
func TestViewerImportsEmbedded(t *testing.T) {
	imports := regexp.MustCompile("from ['\"](\\./[^'\"]+\\.js)['\"]")
	seen := make(map[string]bool)
	var check func(string)
	check = func(name string) {
		if seen[name] {
			return
		}
		seen[name] = true
		data, err := Files.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		for _, match := range imports.FindAllSubmatch(data, -1) {
			check(path.Join(path.Dir(name), string(match[1])))
		}
	}
	check("viewer.js")
	check("app.js")
}
