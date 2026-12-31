package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"strings"
	"testing"
	"time"
)

func TestTransferPlainProgressThrottles(t *testing.T) {
	var out bytes.Buffer
	p := &transferProgress{out: &out, label: "blob", total: 100}
	now := time.Now()
	for completed := int64(0); completed <= 100; completed++ {
		p.update(completed, now)
	}
	p.update(100, now)
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 11 || lines[0] != "blob: 0 B of 100 B (0%)" || lines[10] != "blob: 100 B of 100 B (100%)" {
		t.Fatalf("unexpected progress: %q", out.String())
	}
	out.Reset()
	p = &transferProgress{out: &out, label: "slow", total: 100}
	p.update(1, now)
	p.update(2, now.Add(29*time.Second))
	p.update(3, now.Add(30*time.Second))
	if got := out.String(); got != "slow: 1 B of 100 B (1%)\nslow: 3 B of 100 B (3%)\n" {
		t.Fatalf("unexpected interval output: %q", got)
	}
}

func TestTransferPlainProgressLargeTotal(t *testing.T) {
	var out bytes.Buffer
	p := &transferProgress{out: &out, label: "large", total: math.MaxInt64}
	p.update(math.MaxInt64/2, time.Now())
	p.update(math.MaxInt64, time.Now())
	if got := out.String(); !strings.Contains(got, "(49%)\n") || !strings.Contains(got, "(100%)\n") {
		t.Fatalf("overflowed percentage: %q", got)
	}
}

func TestTransferPlainProgressZeroAndUnknownSizes(t *testing.T) {
	for _, size := range []int64{0, -1} {
		p := newTransferProgress("empty", size)
		if p != nil {
			t.Fatalf("size %d has percentage progress", size)
		}
		p.update(0, time.Now()) // nil reporters are safe on the event path.
	}
}

func TestTransferProgressReaderPreservesErrors(t *testing.T) {
	for _, failure := range []error{io.ErrUnexpectedEOF, context.Canceled} {
		t.Run(failure.Error(), func(t *testing.T) {
			var out bytes.Buffer
			p := &transferProgress{out: &out, label: "partial", total: 100}
			source := &transferErrorReader{err: failure}
			r := &transferProgressReader{ReadCloser: source, progress: p}
			n, err := io.Copy(io.Discard, r)
			if n != 5 || !errors.Is(err, failure) {
				t.Fatalf("read = %d, %v", n, err)
			}
			if got := out.String(); got != "partial: 5 B of 100 B (5%)\n" {
				t.Fatalf("unexpected partial progress: %q", got)
			}
			if err := r.Close(); err != nil || !source.closed {
				t.Fatalf("Close = %v, closed = %v", err, source.closed)
			}
		})
	}
}

type transferErrorReader struct {
	err    error
	closed bool
}

func (r *transferErrorReader) Read(b []byte) (int, error) { return copy(b, "hello"), r.err }
func (r *transferErrorReader) Close() error               { r.closed = true; return nil }
