//go:build !podman

// Tests for a pull whose network stalls or breaks.
package main

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

// quickRetries makes retries and stall detection take milliseconds.
func quickRetries(t *testing.T) {
	t.Helper()
	base, stall := dlRetryBase, dlStallTimeout
	dlRetryBase, dlStallTimeout = time.Millisecond, 200*time.Millisecond
	t.Cleanup(func() { dlRetryBase, dlStallTimeout = base, stall })
}

func partSize(layoutDir string, d digest.Digest) int64 {
	fi, err := os.Stat(blobPath(layoutDir, d) + ".part")
	if err != nil {
		return -1
	}
	return fi.Size()
}

// flakyRegistry serves layer itself: fault, given the number of the request
// from 1, may break it; otherwise it is answered with range support.
type flakyRegistry struct {
	host  string
	dir   string // the layout pulled into
	layer []byte
	mu    sync.Mutex
	asked []string // the Range header of each request
}

// ranges is what the layer was asked for since the last call.
func (f *flakyRegistry) ranges() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	asked := f.asked
	f.asked = nil
	return asked
}

func startFlakyRegistry(t *testing.T, fault func(f *flakyRegistry, n int, w http.ResponseWriter, r *http.Request) bool) *flakyRegistry {
	t.Helper()
	isolateCredentials(t)
	quickRetries(t)
	f := &flakyRegistry{dir: t.TempDir(), layer: []byte(strings.Repeat("new", 4096))}
	path := "/blobs/" + digest.FromBytes(f.layer).String()
	f.host = startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if r.Method != http.MethodGet || !strings.HasSuffix(r.URL.Path, path) {
			return false
		}
		f.mu.Lock()
		f.asked = append(f.asked, r.Header.Get("Range"))
		n := len(f.asked)
		f.mu.Unlock()
		if !fault(f, n, w, r) {
			http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(f.layer))
		}
		return true
	})
	return f
}

// sendHalf sends half the layer and returns once the pull has stored some.
func (f *flakyRegistry) sendHalf(w http.ResponseWriter) {
	w.Header().Set("Content-Length", "12288")
	_, _ = w.Write(f.layer[:len(f.layer)/2])
	w.(http.Flusher).Flush()
	for end := time.Now().Add(10 * time.Second); time.Now().Before(end); time.Sleep(time.Millisecond) {
		if partSize(f.dir, digest.FromBytes(f.layer)) > 0 {
			return
		}
	}
}

// reset breaks the connection as a lost network does: a read error, not an EOF.
func reset(w http.ResponseWriter) {
	conn, _, err := w.(http.Hijacker).Hijack()
	if err == nil {
		_ = conn.(*net.TCPConn).SetLinger(0)
		conn.Close()
	}
}

func (f *flakyRegistry) checkLayer(t *testing.T, layer ocispec.Descriptor) {
	t.Helper()
	got, err := readBlob(f.dir, layer.Digest)
	if err != nil || !bytes.Equal(got, f.layer) {
		t.Errorf("the stored layer is wrong (%d bytes, %v)", len(got), err)
	}
	if n := partSize(f.dir, layer.Digest); n >= 0 {
		t.Errorf("a .part of %d bytes is left", n)
	}
}

func isResume(rng string) bool { return rng != "" && rng != "bytes=0-" }

func TestPullResumesALayerAfterTheConnectionBreaksOrStalls(t *testing.T) {
	for name, breakOff := range map[string]func(http.ResponseWriter, *http.Request){
		"reset": func(w http.ResponseWriter, _ *http.Request) { reset(w) },
		"stall": func(_ http.ResponseWriter, r *http.Request) { <-r.Context().Done() },
	} {
		t.Run(name, func(t *testing.T) {
			f := startFlakyRegistry(t, func(f *flakyRegistry, n int, w http.ResponseWriter, r *http.Request) bool {
				if n > 1 {
					return false
				}
				f.sendHalf(w)
				breakOff(w, r)
				return true
			})
			_, layers := seedImage(t, f.host, "org/m", "v1", `{}`, "new")
			ref := f.host + "/org/m:v1"
			progressReset(ref, "pulling manifest")
			defer progressDone(ref)
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			if err := pullToLayout(ctx, ref, f.dir); err != nil {
				t.Fatal(err)
			}
			f.checkLayer(t, layers[0])
			if got := f.ranges(); len(got) != 2 || !isResume(got[1]) {
				t.Errorf("layer requests had ranges %q, want the second to resume", got)
			}
			snap := progressPoll(ref)
			if snap.Completed != layers[0].Size || snap.Total != layers[0].Size {
				t.Errorf("progress = %d of %d, want %d once", snap.Completed, snap.Total, layers[0].Size)
			}
			if len(snap.Notices) != 1 || !strings.Contains(snap.Notices[0], "trying again in 1s (attempt 2 of 8)") {
				t.Errorf("notices = %q, want one about the retry", snap.Notices)
			}
		})
	}
}

func TestAFailedPullKeepsThePartialLayerAndTheStoredTag(t *testing.T) {
	var down atomic.Bool
	down.Store(true)
	f := startFlakyRegistry(t, func(f *flakyRegistry, n int, w http.ResponseWriter, _ *http.Request) bool {
		if !down.Load() {
			return false
		}
		if n == 1 {
			f.sendHalf(w)
		}
		reset(w)
		return true
	})
	ref := f.host + "/org/m:v1"
	old, oldLayers := seedImage(t, f.host, "org/m", "v1", `{}`, "old")
	if err := pullToLayout(context.Background(), ref, f.dir); err != nil {
		t.Fatal(err)
	}
	_, layers := seedImage(t, f.host, "org/m", "v1", `{}`, "new")
	progressReset(ref, "pulling manifest")
	defer progressDone(ref)

	if err := pullToLayout(context.Background(), ref, f.dir); err == nil {
		t.Fatal("the pull succeeded without a network")
	}
	// net/http may repeat a request on a connection it had kept open.
	if got := len(f.ranges()); got < dlMaxAttempts {
		t.Errorf("%d tries, want %d", got, dlMaxAttempts)
	}
	if got := progressPoll(ref).Notices; len(got) != 1 {
		t.Errorf("notices = %q, want one for the whole outage", got)
	}
	if n := partSize(f.dir, layers[0].Digest); n <= 0 {
		t.Fatalf(".part size = %d, want what was downloaded", n)
	}
	if desc, err := readManifestRef(f.dir, ref); err != nil || desc.Digest != old.Digest {
		t.Errorf("the tag is at %v (%v), want the old version", desc.Digest, err)
	}
	if !blobExists(f.dir, oldLayers[0]) {
		t.Error("the old version lost its layer")
	}

	down.Store(false)
	if err := pullToLayout(context.Background(), ref, f.dir); err != nil {
		t.Fatal(err)
	}
	f.checkLayer(t, layers[0])
	if got := f.ranges(); len(got) != 1 || !isResume(got[0]) {
		t.Errorf("the next pull asked for ranges %q, want it to resume", got)
	}
}

func TestPullRestartsALayerTheRegistryCannotResume(t *testing.T) {
	for name, tc := range map[string]struct {
		answer   func(f *flakyRegistry, w http.ResponseWriter)
		requests int
	}{
		"range refused": {func(_ *flakyRegistry, w http.ResponseWriter) {
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
		}, 2},
		// containerd discards what is stored, which may outlast the stall clock.
		"range ignored, slowly": {func(f *flakyRegistry, w http.ResponseWriter) {
			for i := range 8 {
				_, _ = w.Write(f.layer[i*10 : (i+1)*10])
				w.(http.Flusher).Flush()
				time.Sleep(dlStallTimeout / 4)
			}
			_, _ = w.Write(f.layer[80:])
		}, 1},
	} {
		t.Run(name, func(t *testing.T) {
			f := startFlakyRegistry(t, func(f *flakyRegistry, _ int, w http.ResponseWriter, r *http.Request) bool {
				if r.Header.Get("Range") == "" {
					return false
				}
				tc.answer(f, w)
				return true
			})
			_, layers := seedImage(t, f.host, "org/m", "v1", `{}`, "new")
			part := blobPath(f.dir, layers[0].Digest) + ".part"
			if err := os.MkdirAll(filepath.Dir(part), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(part, f.layer[:100], 0o644); err != nil {
				t.Fatal(err)
			}
			if err := pullToLayout(context.Background(), f.host+"/org/m:v1", f.dir); err != nil {
				t.Fatal(err)
			}
			f.checkLayer(t, layers[0])
			if got := len(f.ranges()); got != tc.requests {
				t.Errorf("%d layer requests, want %d", got, tc.requests)
			}
		})
	}
}

func TestAResumedLayerThatSendsNothingIsTriedAgain(t *testing.T) {
	f := startFlakyRegistry(t, func(f *flakyRegistry, n int, w http.ResponseWriter, r *http.Request) bool {
		if n > 1 {
			return false
		}
		w.Header().Set("Content-Range", "bytes 100-12287/12288")
		w.WriteHeader(http.StatusPartialContent)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		return true
	})
	_, layers := seedImage(t, f.host, "org/m", "v1", `{}`, "new")
	part := blobPath(f.dir, layers[0].Digest) + ".part"
	if err := os.MkdirAll(filepath.Dir(part), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(part, f.layer[:100], 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if err := pullToLayout(ctx, f.host+"/org/m:v1", f.dir); err != nil {
		t.Fatal(err)
	}
	f.checkLayer(t, layers[0])
	if got := f.ranges(); len(got) != 2 || !isResume(got[1]) {
		t.Errorf("layer requests had ranges %q, want the second to resume", got)
	}
}

func TestPullDoesNotRetryAMissingLayer(t *testing.T) {
	f := startFlakyRegistry(t, func(_ *flakyRegistry, _ int, w http.ResponseWriter, _ *http.Request) bool {
		w.WriteHeader(http.StatusNotFound)
		return true
	})
	seedImage(t, f.host, "org/m", "v1", `{}`, "new")
	if err := pullToLayout(context.Background(), f.host+"/org/m:v1", f.dir); err == nil {
		t.Fatal("a pull without its layer succeeded")
	}
	if got := len(f.ranges()); got != 1 {
		t.Errorf("a missing layer was asked for %d times", got)
	}
}

func TestPullRetriesTheConfig(t *testing.T) {
	isolateCredentials(t)
	quickRetries(t)
	config := digest.FromString(`{"a":1}`)
	var gets atomic.Int32
	host := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if !isBlobGet(r) || isLayerGet(r, config) || gets.Add(1) > 4 {
			return false
		}
		// Cut before the first byte, which containerd itself tries again three times.
		w.Header().Set("Content-Length", "7")
		w.WriteHeader(http.StatusOK)
		return true
	})
	seedImage(t, host, "org/m", "v1", `{"a":1}`, "layer")
	dir := t.TempDir()
	if err := pullToLayout(context.Background(), host+"/org/m:v1", dir); err != nil {
		t.Fatal(err)
	}
	if _, err := readBlob(dir, config); err != nil {
		t.Error(err)
	}
}

func TestWriteBlobStreamKeepsThePartOnlyOnAReadError(t *testing.T) {
	dir := t.TempDir()
	if err := ensureLayout(dir); err != nil {
		t.Fatal(err)
	}
	dgst := digest.FromString("abcdef")
	write := func(r io.Reader, offset int64) error {
		_, err := writeBlobStream(dir, "application/octet-stream", r, 6, dgst, offset)
		return err
	}
	broken := io.MultiReader(strings.NewReader("abX"), &failingReader{})
	if err := write(broken, 0); err == nil || partSize(dir, dgst) != 3 {
		t.Fatalf("after a read error (%v) the .part has %d bytes, want 3", err, partSize(dir, dgst))
	}
	// Resumed, its stored bytes are hashed too, and they are wrong.
	err := write(strings.NewReader("def"), 3)
	if err == nil || !strings.Contains(err.Error(), "digest mismatch") {
		t.Fatalf("a corrupt .part gave %v", err)
	}
	if n := partSize(dir, dgst); n >= 0 {
		t.Errorf("a .part with a wrong digest was kept (%d bytes)", n)
	}
}

type failingReader struct{}

func (*failingReader) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }

func TestPullNamesTheHostItCannotReach(t *testing.T) {
	isolateCredentials(t)
	srv := httptest.NewServer(nil)
	host := srv.Listener.Addr().String()
	srv.Close()
	err := pullToLayout(context.Background(), host+"/org/m:v1", t.TempDir())
	if err == nil {
		t.Fatal("a pull from a closed port succeeded")
	}
	want := "cannot reach " + host + "; check the network: " + err.Error()
	if got := failure(err).Error; got != want || !strings.Contains(got, ": resolve: failed to do request: Head ") {
		t.Errorf("failure = %q, want %q", got, want)
	}
}
