package main

import (
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestDescribeUnreachableNamesTheHost(t *testing.T) {
	head := func(err error) error {
		return fmt.Errorf("resolve: %w", &url.Error{Op: "Head", URL: "https://registry-1.docker.io/v2/ai/m/manifests/1b", Err: err})
	}
	dns := &net.DNSError{Err: "server misbehaving", Name: "registry-1.docker.io"}
	for name, tc := range map[string]struct {
		err         error
		unreachable bool
	}{
		"lookup":      {head(&net.OpError{Op: "dial", Net: "tcp", Err: dns}), true},
		"dial":        {head(&net.OpError{Op: "dial", Net: "tcp", Err: errors.New("network is unreachable")}), true},
		"no answer":   {head(os.ErrDeadlineExceeded), true},
		"certificate": {head(errors.New("x509: certificate signed by unknown authority")), false},
		"no request":  {errors.New("digest mismatch"), false},
	} {
		want := tc.err.Error()
		if tc.unreachable {
			want = "cannot reach registry-1.docker.io; check the network: " + want
		}
		if got := describeUnreachable(tc.err); got != want {
			t.Errorf("%s: %q, want %q", name, got, want)
		}
	}
}

// blockedReader gives a byte for each value sent.
type blockedReader chan struct{}

func (r blockedReader) Read(p []byte) (int, error) { <-r; p[0] = 0; return 1, nil }
func (blockedReader) Close() error                 { return nil }

// Runs on synctest's clock.
func TestAStalledPullSaysSoOncePerOutage(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const key = "test/stalled:v1"
		progressReset(key, "pulling")
		defer progressDone(key)
		progressAddTotal(key, 100)

		time.Sleep(time.Minute) // no read waits: hashing a .part, say
		if got := progressPoll(key).Notices; len(got) != 0 {
			t.Fatalf("notices without a waiting read: %q", got)
		}

		source := make(blockedReader)
		r := progressTrackingReadCloser{ReadCloser: source, key: key}
		for range 2 {
			go func() { _, _ = r.Read(make([]byte, 1)) }()
			time.Sleep(stallNoticeAfter - time.Second)
			if got := progressPoll(key).Notices; len(got) != 0 {
				t.Errorf("told of a stall too soon: %q", got)
			}
			time.Sleep(time.Second)
			if got := progressPoll(key).Notices; len(got) != 1 || !strings.Contains(got[0], "no data for 10s") {
				t.Errorf("notices = %q, want one about the stall", got)
			}
			progressTrouble(key, "trying again")
			time.Sleep(time.Minute)
			if got := progressPoll(key).Notices; len(got) != 0 {
				t.Errorf("told of the same outage again: %q", got)
			}
			source <- struct{}{}
			synctest.Wait()
		}
	})
}
