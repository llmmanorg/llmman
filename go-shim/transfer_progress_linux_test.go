package main

import (
	"os"
	"testing"
)

func TestTransferPlainProgressLeavesTerminalToBars(t *testing.T) {
	pty, err := os.OpenFile("/dev/ptmx", os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer pty.Close()
	old := os.Stderr
	os.Stderr = pty
	defer func() { os.Stderr = old }()
	if p := newTransferProgress("terminal", 100); p != nil {
		t.Fatal("terminal stderr enabled plain progress")
	}
}
