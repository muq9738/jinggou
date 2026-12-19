package videoframes

import (
	"os"
	"testing"
)

func TestMain(m *testing.M) {
	if _, set := os.LookupEnv("JINGGOU_NO_SYSTEM_TOOLS"); !set {
		_ = os.Setenv("JINGGOU_NO_SYSTEM_TOOLS", "1")
	}
	os.Exit(m.Run())
}
