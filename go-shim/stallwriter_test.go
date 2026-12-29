package main

import (
	"context"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/containerd/containerd/v2/core/content"
	digest "github.com/opencontainers/go-digest"
)

// blockingWriter is a content.Writer whose Write never returns on its
// own, simulating exactly the observed real-world failure: a registry
// PUT (an io.Pipe.Write, in the real code) that goes quiet mid-upload
// and never completes or fails by itself.
type blockingWriter struct{ unblock chan struct{} }

func (blockingWriter) Digest() digest.Digest                                              { return "" }
func (blockingWriter) Commit(context.Context, int64, digest.Digest, ...content.Opt) error { return nil }
func (blockingWriter) Status() (content.Status, error)                                    { return content.Status{}, nil }
func (blockingWriter) Truncate(int64) error                                               { return nil }
func (blockingWriter) Close() error                                                       { return nil }
func (w blockingWriter) Write(p []byte) (int, error) {
	<-w.unblock // never sent in the "stall" test — simulates a write that never returns
	return len(p), nil
}

func TestStallWriterCancelsOnBlockedWrite(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	sw := newStallWriter(blockingWriter{unblock: make(chan struct{})}, 100*time.Millisecond, cancel)
	defer sw.stop()

	done := make(chan struct{})
	go func() {
		sw.Write([]byte("hello")) // blocks forever; only returns if the test itself unblocks it
		close(done)
	}()

	select {
	case <-ctx.Done():
		// expected: the stall timer fired and canceled ctx while Write
		// was still blocked.
	case <-done:
		t.Fatal("Write returned before it should have (test double is broken)")
	case <-time.After(2 * time.Second):
		t.Fatal("stall timer never canceled ctx despite Write blocking indefinitely")
	}
}

func TestStallWriterResetsOnProgress(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	unblock := make(chan struct{})
	sw := newStallWriter(blockingWriter{unblock: unblock}, 150*time.Millisecond, cancel)
	defer sw.stop()

	// Let the write succeed well within the stall timeout — ctx must
	// NOT be canceled just because a write happened, only if one never
	// returns.
	go func() {
		time.Sleep(20 * time.Millisecond)
		close(unblock)
	}()

	if _, err := sw.Write([]byte("hello")); err != nil {
		t.Fatalf("Write: %v", err)
	}

	select {
	case <-ctx.Done():
		t.Fatal("ctx was canceled despite Write completing well within the timeout")
	case <-time.After(300 * time.Millisecond):
		// expected: no cancellation.
	}
}

// slowCommit is a content.Writer whose registry takes the given time to answer.
type slowCommit struct {
	blockingWriter
	ctx  context.Context
	took time.Duration
}

func (w slowCommit) Commit(context.Context, int64, digest.Digest, ...content.Opt) error {
	select {
	case <-w.ctx.Done():
		return w.ctx.Err()
	case <-time.After(w.took):
		return nil
	}
}

// Neither stall clock may end an upload the registry is still checking, but
// one that is never answered ends. Runs on synctest's clock.
func TestStallClocksAllowASlowCommit(t *testing.T) {
	const size = 209e9
	if got, want := commitTimeout(size), 35*time.Minute+20*time.Second; got != want {
		t.Errorf("commitTimeout(209 GB) = %s, want %s", got, want)
	}
	if got := commitTimeout(1 << 20); got != 30*time.Second {
		t.Errorf("commitTimeout(1 MiB) = %s, want the default", got)
	}
	for _, tc := range []struct {
		took time.Duration
		ok   bool
	}{{30 * time.Minute, true}, {time.Hour, false}} {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			source := newStallReader(strings.NewReader(""), dlStallTimeout, cancel)
			_, _ = source.Read(make([]byte, 1)) // EOF
			sw := newStallWriter(slowCommit{ctx: ctx, took: tc.took}, dlStallTimeout, cancel)
			defer sw.stop()
			if err := sw.Commit(ctx, size, ""); (err == nil) != tc.ok {
				t.Errorf("a commit of %s = %v, want success %t", tc.took, err, tc.ok)
			}
		})
	}
}
