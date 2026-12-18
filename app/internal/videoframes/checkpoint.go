package videoframes

import (
	"encoding/gob"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

var ErrPaused = errors.New("视频抽帧已暂停")

type Control struct {
	CheckpointDir string
	PauseFile     string
	Resume        bool
}

// Save the tracker and unfinished selection window as well as the winning frames.
// Resuming in the middle of a pan must produce the same selection as a continuous run.
type selectionCheckpoint struct {
	Selector      selector
	NextFrame     int
	Width, Height int
	ScanComplete  bool
	Size          int64
	Modified      time.Time
}

func (c Control) load(path string) (selectionCheckpoint, error) {
	info, err := os.Stat(path)
	if err != nil {
		return selectionCheckpoint{}, err
	}
	state := selectionCheckpoint{Size: info.Size(), Modified: info.ModTime()}
	if !c.Resume {
		return state, nil
	}
	file, err := os.Open(filepath.Join(c.CheckpointDir, "selection.gob"))
	if err != nil {
		return state, err
	}
	defer file.Close()
	if err := gob.NewDecoder(file).Decode(&state); err != nil {
		return state, err
	}
	if state.Size != info.Size() || !state.Modified.Equal(info.ModTime()) {
		return state, fmt.Errorf("原视频在暂停后已更改，请重新提交")
	}
	return state, nil
}

func (c Control) pause(state *selectionCheckpoint) error {
	if c.PauseFile == "" {
		return nil
	}
	if _, err := os.Stat(c.PauseFile); err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if err := os.MkdirAll(c.CheckpointDir, 0700); err != nil {
		return err
	}
	file, err := os.CreateTemp(c.CheckpointDir, "selection-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	err = gob.NewEncoder(file).Encode(state)
	closeErr := file.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if err := os.Rename(file.Name(), filepath.Join(c.CheckpointDir, "selection.gob")); err != nil {
		return err
	}
	return ErrPaused
}
