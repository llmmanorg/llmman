//go:build !podman

package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	digest "github.com/opencontainers/go-digest"
)

// everyBlobIsLarge makes the large-blob handling apply to test-sized blobs.
func everyBlobIsLarge(t *testing.T) {
	t.Helper()
	saved := commitWait
	t.Cleanup(func() { commitWait = saved })
	commitWait.largeBlob = 1
	commitWait.pollPause = time.Millisecond
}

// commitRegistry is a registry whose closing PUT misbehaves: finish runs once
// the whole blob has arrived. Blobs passed to store are there for later requests.
type commitRegistry struct {
	finish func(w http.ResponseWriter, r *http.Request, store func())
	// look, when set, may answer a HEAD for a blob that was uploaded.
	look func(w http.ResponseWriter, n int64) bool

	puts, looks atomic.Int64
	blobs       sync.Map // digest string -> []byte
	uploaded    sync.Map // digest string -> true
}

func (c *commitRegistry) start(t *testing.T) string {
	t.Helper()
	return startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if dgst := r.URL.Query().Get("digest"); r.Method == http.MethodPut && dgst != "" {
			c.puts.Add(1)
			data, err := io.ReadAll(r.Body)
			if err != nil {
				return true // cut off
			}
			c.uploaded.Store(dgst, true)
			c.finish(w, r, func() { c.blobs.Store(dgst, data) })
			return true
		}
		_, dgst, isBlob := strings.Cut(r.URL.Path, "/blobs/")
		if !isBlob || !strings.HasPrefix(dgst, "sha256:") {
			return false
		}
		if _, ok := c.uploaded.Load(dgst); ok && c.look != nil && c.look(w, c.looks.Add(1)) {
			return true
		}
		data, ok := c.blobs.Load(dgst)
		if !ok {
			return false
		}
		w.Header().Set("Docker-Content-Digest", dgst)
		http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(data.([]byte)))
		return true
	})
}

func dropConnection(http.ResponseWriter, *http.Request, func()) { panic(http.ErrAbortHandler) }

func storeAndDrop(_ http.ResponseWriter, _ *http.Request, store func()) {
	store()
	panic(http.ErrAbortHandler)
}

func neverAnswer(_ http.ResponseWriter, r *http.Request, _ func()) { <-r.Context().Done() }

func pushTestBlob(ctx context.Context, host string) error {
	pusher, err := newResolver(ctx).Pusher(ctx, host+"/org/model:v1")
	if err != nil {
		return err
	}
	data := []byte("the weights")
	_, err = pushBytes(ctx, pusher, blobDescriptor(data), data)
	return err
}

// Only the closing PUT outwaits the transport's header timeout.
func TestLargeUploadOutwaitsTheHeaderTimeout(t *testing.T) {
	everyBlobIsLarge(t)
	arrived, release := make(chan struct{}), make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if r.Method != http.MethodPut {
			<-r.Context().Done()
			return
		}
		close(arrived)
		<-release
		w.WriteHeader(http.StatusCreated)
	}))
	defer srv.Close()
	base := &http.Transport{ResponseHeaderTimeout: 50 * time.Millisecond}
	client := &http.Client{Transport: base}
	if err := waitForCommit(client); err != nil {
		t.Fatal(err)
	}

	put := make(chan error, 1)
	go func() {
		req, _ := http.NewRequest(http.MethodPut, srv.URL+"/upload?digest=sha256:0", strings.NewReader("blob"))
		resp, err := client.Do(req)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode != http.StatusCreated {
				err = errors.New(resp.Status)
			}
		}
		put <- err
	}()
	select {
	case <-arrived:
	case err := <-put:
		t.Fatalf("closing PUT ended before the registry had it: %v", err)
	}

	// A request that starts later runs into the timeout first.
	resp, err := client.Get(srv.URL)
	if err == nil {
		resp.Body.Close()
	}
	var netErr net.Error
	if !errors.As(err, &netErr) || !netErr.Timeout() {
		t.Errorf("GET = %v, want the header timeout to still apply", err)
	}
	close(release)
	if err := <-put; err != nil {
		t.Fatalf("closing PUT: %v", err)
	}
}

func TestUnansweredUploadIsLookedUpNotResent(t *testing.T) {
	unavailable := func(status int) func(http.ResponseWriter, *http.Request, func()) {
		return func(w http.ResponseWriter, _ *http.Request, store func()) {
			store()
			w.WriteHeader(status)
		}
	}
	for name, finish := range map[string]func(http.ResponseWriter, *http.Request, func()){
		"connection dropped": storeAndDrop,
		"bad gateway":        unavailable(http.StatusBadGateway),
		"gateway timeout":    unavailable(http.StatusGatewayTimeout),
	} {
		t.Run(name, func(t *testing.T) {
			everyBlobIsLarge(t)
			// The blob shows up on the third look.
			reg := &commitRegistry{finish: finish, look: func(w http.ResponseWriter, n int64) bool {
				if n < 3 {
					w.WriteHeader(http.StatusNotFound)
				}
				return n < 3
			}}
			if err := pushTestBlob(context.Background(), reg.start(t)); err != nil {
				t.Fatalf("push: %v", err)
			}
			if n := reg.puts.Load(); n != 1 {
				t.Errorf("blob sent %d times, want 1", n)
			}
			if n := reg.looks.Load(); n < 3 {
				t.Errorf("registry asked %d times, want at least 3", n)
			}
		})
	}
}

func TestUnansweredUploadThatWasNotStoredFails(t *testing.T) {
	missing := func(w http.ResponseWriter, _ int64) bool {
		w.WriteHeader(http.StatusNotFound)
		return true
	}
	wrongSize := func(w http.ResponseWriter, _ int64) bool {
		w.Header().Set("Content-Length", strconv.Itoa(3))
		return true
	}
	for name, reg := range map[string]*commitRegistry{
		"never answers":      {finish: neverAnswer, look: missing},
		"connection dropped": {finish: dropConnection, look: missing},
		"wrong size":         {finish: dropConnection, look: wrongSize},
	} {
		t.Run(name, func(t *testing.T) {
			everyBlobIsLarge(t)
			commitWait.headers = 50 * time.Millisecond
			err := pushTestBlob(context.Background(), reg.start(t))
			if !isUnanswered(err) {
				t.Fatalf("push = %v, want an unanswered upload", err)
			}
			if isPermanentRegistryErr(context.Background())(err) {
				t.Errorf("%v must be worth another attempt", err)
			}
			if n := reg.puts.Load(); n > 1 {
				t.Errorf("one attempt sent the blob %d times", n)
			}
		})
	}
}

// Both waits are an hour here, so a push that ignores cancellation hangs.
func TestCancelEndsTheWaitForACommit(t *testing.T) {
	for _, during := range []string{"closing PUT", "lookup"} {
		t.Run(during, func(t *testing.T) {
			everyBlobIsLarge(t)
			commitWait.headers, commitWait.pollFor, commitWait.pollPause = time.Hour, time.Hour, time.Hour
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			reg := &commitRegistry{finish: dropConnection, look: func(w http.ResponseWriter, _ int64) bool {
				w.WriteHeader(http.StatusNotFound)
				cancel()
				return true
			}}
			if during == "closing PUT" {
				reg.finish = func(w http.ResponseWriter, r *http.Request, store func()) {
					cancel()
					neverAnswer(w, r, store)
				}
			}
			if err := pushTestBlob(ctx, reg.start(t)); err == nil {
				t.Fatal("a canceled push succeeded")
			}
			if n := reg.puts.Load(); n > 1 {
				t.Errorf("blob sent %d times", n)
			}
		})
	}
}

// push and transfer both go through the lookup.
func TestPushAndTransferSurviveUnansweredUploads(t *testing.T) {
	for name, move := range map[string]func(t *testing.T, dst string) (digest.Digest, error){
		"push": func(t *testing.T, dst string) (digest.Digest, error) {
			dir, desc := layoutWithLayers(t, dst, "a", "b")
			_, err := pushToRegistry(context.Background(), dir, dst)
			return desc.Digest, err
		},
		"transfer": func(t *testing.T, dst string) (digest.Digest, error) {
			src := startRegistry(t)
			desc, _ := seedImage(t, src, "lib/src", "v1", "{}", "a", "b")
			_, _, err := transferBackend(context.Background(), src+"/lib/src:v1", dst)
			return desc.Digest, err
		},
	} {
		t.Run(name, func(t *testing.T) {
			isolateCredentials(t)
			everyBlobIsLarge(t)
			reg := &commitRegistry{finish: storeAndDrop}
			host := reg.start(t)
			want, err := move(t, host+"/org/model:v1")
			if err != nil {
				t.Fatal(err)
			}
			if n := reg.puts.Load(); n != 3 {
				t.Errorf("%d uploads for 3 blobs", n)
			}
			if got := destManifestDigest(t, host, "org/model", "v1"); got != want {
				t.Errorf("destination manifest = %s, want %s", got, want)
			}
		})
	}
}
