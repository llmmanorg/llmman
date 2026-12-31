package main

import (
	"fmt"
	"io"
	"math/bits"
	"os"
	"time"

	"golang.org/x/term"
)

// One reporter per blob attempt; os.File writes keep concurrent lines together.
// Terminal output remains owned by mpb. Zero/unknown sizes have no percentage.
type transferProgress struct {
	out     io.Writer
	label   string
	total   int64
	lastAt  time.Time
	lastPct uint64
	printed bool
}

func newTransferProgress(label string, total int64) *transferProgress {
	if term.IsTerminal(int(os.Stderr.Fd())) || total <= 0 {
		return nil
	}
	return &transferProgress{out: os.Stderr, label: label, total: total}
}

func (p *transferProgress) update(completed int64, now time.Time) {
	if p == nil {
		return
	}
	completed = min(max(completed, 0), p.total)
	// Multiply at full width so large descriptors cannot overflow.
	hi, lo := bits.Mul64(uint64(completed), 100)
	pct, _ := bits.Div64(hi, lo, uint64(p.total))
	if p.printed && pct/10 == p.lastPct/10 && now.Sub(p.lastAt) < 30*time.Second {
		return
	}
	fmt.Fprintf(p.out, "%s: %s of %s (%d%%)\n", p.label, humanSize(uint64(completed)), humanSize(uint64(p.total)), pct)
	p.lastPct, p.lastAt, p.printed = pct, now, true
}

type transferProgressReader struct {
	io.ReadCloser
	progress  *transferProgress
	completed int64
}

func (r *transferProgressReader) Read(b []byte) (int, error) {
	n, err := r.ReadCloser.Read(b)
	if n > 0 {
		r.completed += int64(n)
		r.progress.update(r.completed, time.Now())
	}
	return n, err
}
