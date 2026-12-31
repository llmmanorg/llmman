// Tests for how a push or transfer moves image blobs (skip, bound, mount, retry), on both
// backends, against in-memory registries that count requests.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

func TestTransferProgressWithRedirectedStderr(t *testing.T) {
	isolateCredentials(t)
	src := startRegistry(t)
	destinations := []string{startRegistry(t), startRegistry(t)}
	_, layers := seedImage(t, src, "org/progress", "v1", `{}`, "first layer", "second layer", "")
	f, err := os.CreateTemp(t.TempDir(), "stderr")
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stderr
	os.Stderr = f
	t.Cleanup(func() { os.Stderr = old; f.Close() })
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if err := forEachBounded(ctx, 2, destinations, func(ctx context.Context, dst string) error {
		_, _, err := transferBackend(ctx, src+"/org/progress:v1", dst+"/me/progress:v1")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	out, err := os.ReadFile(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	for _, layer := range layers {
		if layer.Size == 0 {
			continue
		}
		want := shortDigest(layer.Digest) + ": " + humanSize(uint64(layer.Size)) + " of " + humanSize(uint64(layer.Size)) + " (100%)"
		if got := strings.Count(string(out), want); got != 2 {
			t.Errorf("got %d occurrences of %q, want 2 in redirected stderr: %q", got, want, out)
		}
	}
	if bytes.ContainsAny(out, "\x1b\r") {
		t.Errorf("terminal control characters in redirected stderr: %q", out)
	}
}

func TestTransferStreamsFrom(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want int
	}{
		{"", defaultTransferStreams},
		{"  ", defaultTransferStreams},
		{"many", defaultTransferStreams},
		{"-3", defaultTransferStreams},
		{"0", 1},
		{"1", 1},
		{" 7 ", 7},
	} {
		if got := transferStreamsFrom(tc.in); got != tc.want {
			t.Errorf("transferStreamsFrom(%q) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestForEachBoundedNeverExceedsTheLimitAndStopsOnError(t *testing.T) {
	var inFlight gauge
	together := newGate(3)
	items := make([]int, 20)
	err := forEachBounded(context.Background(), 3, items, func(context.Context, int) error {
		inFlight.enter()
		together.hold(t)
		inFlight.leave()
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := inFlight.peak.Load(); got != 3 {
		t.Fatalf("peak concurrency = %d, want exactly the limit of 3", got)
	}

	var started atomic.Int64
	boom := fmt.Errorf("boom")
	err = forEachBounded(context.Background(), 1, items, func(context.Context, int) error {
		started.Add(1)
		return boom
	})
	if err != boom || started.Load() != 1 {
		t.Fatalf("got %v after %d calls, want boom after 1", err, started.Load())
	}
}

func TestForEachBoundedReportsACancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := forEachBounded(ctx, 2, []int{1, 2, 3}, func(context.Context, int) error { return nil })
	if err != context.Canceled {
		t.Fatalf("got %v, want context.Canceled", err)
	}
}

func TestDistinctBlobsKeepsFirstOccurrenceOrder(t *testing.T) {
	a, b := blobDescriptor([]byte("a")), blobDescriptor([]byte("b"))
	got := distinctBlobs(a, b, a, b, a)
	if len(got) != 2 || got[0].Digest != a.Digest || got[1].Digest != b.Digest {
		t.Fatalf("distinctBlobs = %v", got)
	}
}

func TestTransferMovesAnImageAndSkipsWhatTheDestinationHas(t *testing.T) {
	srcLog, dstLog := &requestLog{}, &requestLog{}
	src := startLoggedRegistry(t, srcLog, nil)
	dst := startLoggedRegistry(t, dstLog, nil)
	manifest, layers := seedImage(t, src, "org/model", "v1", `{"c":1}`, "a", "b", "c")

	changed, pushed, err := transferBackend(context.Background(), src+"/org/model:v1", dst+"/me/model:v1")
	if err != nil || !changed || pushed != manifest.Digest {
		t.Fatalf("transfer = %t, %s, %v; want changed with %s", changed, pushed, err, manifest.Digest)
	}
	if got := destManifestDigest(t, dst, "me/model", "v1"); got != manifest.Digest {
		t.Fatalf("destination tag = %s, want %s", got, manifest.Digest)
	}
	for _, l := range layers {
		if blobStatus(t, dst, "me/model", l.Digest) != http.StatusOK {
			t.Fatalf("layer %s missing at the destination", l.Digest)
		}
	}
	if n := srcLog.count(http.MethodGet, "/v2/org/model/blobs/sha256:"); n != 4 {
		t.Fatalf("source served %d blobs, want 3 layers and a config", n)
	}

	srcLog.mu.Lock()
	srcLog.reqs = nil
	srcLog.mu.Unlock()
	changed, pushed, err = transferBackend(context.Background(), src+"/org/model:v1", dst+"/me/model:v1")
	if err != nil || changed || pushed != manifest.Digest {
		t.Fatalf("rerun = %t, %s, %v; want unchanged", changed, pushed, err)
	}
	if n := srcLog.count(http.MethodGet, "/v2/org/model/blobs/sha256:"); n > unchangedRerunBlobReads {
		t.Fatalf("the rerun read %d blobs from the source, want at most %d", n, unchangedRerunBlobReads)
	}
}

// A destination already holding the tag is recognized by its manifest alone: no blob requests.
func TestRerunOfAnImageTheDestinationHoldsChecksNoBlob(t *testing.T) {
	t.Run("transfer", func(t *testing.T) {
		srcLog, dstLog := &requestLog{}, &requestLog{}
		src := startLoggedRegistry(t, srcLog, nil)
		dst := startLoggedRegistry(t, dstLog, nil)
		manifest, _ := seedImage(t, src, "org/model", "v1", `{"c":1}`, "a", "b", "c")
		if _, _, err := transferBackend(context.Background(), src+"/org/model:v1", dst+"/me/model:v1"); err != nil {
			t.Fatal(err)
		}
		dstLog.mu.Lock()
		dstLog.reqs = nil
		dstLog.mu.Unlock()
		changed, pushed, err := transferBackend(context.Background(), src+"/org/model:v1", dst+"/me/model:v1")
		if err != nil || changed || pushed != manifest.Digest {
			t.Fatalf("rerun = %t, %s, %v; want unchanged", changed, pushed, err)
		}
		if n := dstLog.count("", "/v2/me/model/blobs/"); n != 0 {
			t.Fatalf("the rerun asked the destination about %d blobs, want none", n)
		}
	})
	t.Run("push", func(t *testing.T) {
		log := &requestLog{}
		host := startLoggedRegistry(t, log, nil)
		ref := host + "/org/pushed:v1"
		dir, _ := layoutWithLayers(t, ref, "a", "b")
		if changed, err := pushToRegistry(context.Background(), dir, ref); err != nil || !changed {
			t.Fatalf("first push = %t, %v", changed, err)
		}
		log.mu.Lock()
		log.reqs = nil
		log.mu.Unlock()
		changed, err := pushToRegistry(context.Background(), dir, ref)
		if err != nil || changed {
			t.Fatalf("repush = %t, %v; want unchanged", changed, err)
		}
		if n := log.count("", "/v2/org/pushed/blobs/"); n != 0 {
			t.Fatalf("the repush asked the registry about %d blobs, want none", n)
		}
	})
}

// The manifest shortcut applies only to the identical manifest; another image under the tag is overwritten.
func TestRerunAfterTheSourceChangedMovesTheNewImage(t *testing.T) {
	src := startRegistry(t)
	dst := startRegistry(t)
	seedImage(t, src, "org/model", "v1", `{"c":1}`, "a", "b")
	if _, _, err := transferBackend(context.Background(), src+"/org/model:v1", dst+"/me/model:v1"); err != nil {
		t.Fatal(err)
	}
	newer, layers := seedImage(t, src, "org/model", "v1", `{"c":2}`, "a", "z")
	changed, pushed, err := transferBackend(context.Background(), src+"/org/model:v1", dst+"/me/model:v1")
	if err != nil || !changed || pushed != newer.Digest {
		t.Fatalf("transfer after a change = %t, %s, %v; want changed with %s", changed, pushed, err, newer.Digest)
	}
	if got := destManifestDigest(t, dst, "me/model", "v1"); got != newer.Digest {
		t.Fatalf("destination tag = %s, want %s", got, newer.Digest)
	}
	if blobStatus(t, dst, "me/model", layers[1].Digest) != http.StatusOK {
		t.Fatal("the new layer did not arrive")
	}
}

func TestTransferMovesEveryPlatformOfAnIndexAndSharedBlobsOnce(t *testing.T) {
	srcLog, dstLog := &requestLog{}, &requestLog{}
	src := startLoggedRegistry(t, srcLog, nil)
	dst := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if !isCutOffManifestPut(r) {
			dstLog.record(r)
		}
		return false
	})

	amd, amdLayers := seedImage(t, src, "org/multi", "amd", `{"arch":"amd64"}`, "shared", "amd-only")
	arm, armLayers := seedImage(t, src, "org/multi", "arm", `{"arch":"arm64"}`, "shared", "arm-only")
	if amdLayers[0].Digest != armLayers[0].Digest {
		t.Fatal("test setup: the platforms should share a layer")
	}
	amd.Platform = &ocispec.Platform{OS: "linux", Architecture: "amd64"}
	arm.Platform = &ocispec.Platform{OS: "linux", Architecture: "arm64"}
	index := ocispec.Index{MediaType: ocispec.MediaTypeImageIndex, Manifests: []ocispec.Descriptor{amd, arm}}
	index.SchemaVersion = 2
	root := seedManifest(t, src, "org/multi", "v1", index, ocispec.MediaTypeImageIndex)

	changed, pushed, err := transferBackend(context.Background(), src+"/org/multi:v1", dst+"/me/multi:v1")
	if err != nil || !changed || pushed != root.Digest {
		t.Fatalf("transfer = %t, %s, %v; want changed with %s", changed, pushed, err, root.Digest)
	}
	if got := destManifestDigest(t, dst, "me/multi", "v1"); got != root.Digest {
		t.Fatalf("destination tag = %s, want the index %s", got, root.Digest)
	}
	for _, child := range []ocispec.Descriptor{amd, arm} {
		if got := destManifestDigest(t, dst, "me/multi", child.Digest.String()); got != child.Digest {
			t.Fatalf("platform manifest %s missing at the destination", child.Digest)
		}
	}
	for _, l := range append(amdLayers, armLayers...) {
		if blobStatus(t, dst, "me/multi", l.Digest) != http.StatusOK {
			t.Fatalf("layer %s missing at the destination", l.Digest)
		}
	}
	// 3 distinct layers and 2 configs, the shared layer read once.
	if n := srcLog.count(http.MethodGet, "/v2/org/multi/blobs/sha256:"); n != 5 {
		t.Fatalf("source served %d blobs, want 5", n)
	}
	// The tag is put once, for the index; platform manifests go by digest.
	if n := dstLog.count(http.MethodPut, "/v2/me/multi/manifests/v1"); n != 1 {
		t.Fatalf("tag put %d times, want 1", n)
	}
}

func TestTransferBoundsHowManyBlobsAreInFlight(t *testing.T) {
	t.Setenv("LLMMAN_MAX_TRANSFER_STREAMS", "2")
	var inFlight gauge
	var srcHost string
	srcLog := &requestLog{}
	both := newGate(2)
	config := digest.FromBytes([]byte(`{}`))
	srcHost = startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		srcLog.record(r)
		if isLayerGet(r, config) {
			inFlight.enter()
			defer inFlight.leave()
			both.hold(t)
		}
		return false
	})
	dst := startUnserializedRegistry(t)
	seedImage(t, srcHost, "org/wide", "v1", `{}`, "1", "2", "3", "4", "5", "6")

	if _, _, err := transferBackend(context.Background(), srcHost+"/org/wide:v1", dst+"/me/wide:v1"); err != nil {
		t.Fatal(err)
	}
	if got := inFlight.peak.Load(); got != 2 {
		t.Fatalf("peak layers in flight = %d, want exactly the configured 2", got)
	}
}

func TestTransferDefaultRunsSeveralBlobsAtOnce(t *testing.T) {
	var inFlight gauge
	// Hold every layer until the default number are in flight, so the peak is reached deterministically.
	all := newGate(defaultTransferStreams)
	config := digest.FromBytes([]byte(`{}`))
	src := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if isLayerGet(r, config) {
			inFlight.enter()
			defer inFlight.leave()
			all.hold(t)
		}
		return false
	})
	dst := startUnserializedRegistry(t)
	seedImage(t, src, "org/wide", "v1", `{}`, "1", "2", "3", "4", "5", "6", "7", "8", "9", "a")
	if _, _, err := transferBackend(context.Background(), src+"/org/wide:v1", dst+"/me/wide:v1"); err != nil {
		t.Fatal(err)
	}
	if got := inFlight.peak.Load(); got != defaultTransferStreams {
		t.Fatalf("peak layers in flight = %d, want the default of %d", got, defaultTransferStreams)
	}
}

// A body that breaks off halfway is retried with a new source request and a new upload session.
func TestTransferRestartsABlobWhoseBodyBreaksOff(t *testing.T) {
	var broke atomic.Bool
	srcLog, dstLog := &requestLog{}, &requestLog{}
	var layer digest.Digest
	src := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		srcLog.record(r)
		if isBlobGet(r) && strings.HasSuffix(r.URL.Path, layer.String()) && broke.CompareAndSwap(false, true) {
			w.Header().Set("Content-Length", "20000")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(bytes.Repeat([]byte("x"), 5000))
			w.(http.Flusher).Flush()
			panic(http.ErrAbortHandler)
		}
		return false
	})
	dst := startLoggedRegistry(t, dstLog, nil)
	_, layers := seedImage(t, src, "org/flaky", "v1", `{}`, "only")
	layer = layers[0].Digest

	if _, _, err := transferBackend(context.Background(), src+"/org/flaky:v1", dst+"/me/flaky:v1"); err != nil {
		t.Fatal(err)
	}
	if got, status := fetchBlob(t, dst, "me/flaky", layer); status != http.StatusOK || len(got) != int(layers[0].Size) {
		t.Fatalf("destination blob = %d, %d bytes; want the whole %d", status, len(got), layers[0].Size)
	}
	if n := srcLog.count(http.MethodGet, "/v2/org/flaky/blobs/"+layer.String()); n < 2 {
		t.Fatalf("source asked for the layer %d times, want a second request after the break", n)
	}
	// The layer went up twice, each in its own session; the config once.
	if n := dstLog.count(http.MethodPost, "/v2/me/flaky/blobs/uploads/"); n != 3 {
		t.Fatalf("%d upload sessions at the destination, want 3", n)
	}
}

// transfer within one registry: cross-repository mount

func TestTransferMountsBlobsWithinOneRegistryInsteadOfCopyingThem(t *testing.T) {
	if !backendMounts {
		t.Skip("this backend does not ask for a mount")
	}
	log := &requestLog{}
	host := mountingRegistry(t, "mount", log)
	manifest, _ := seedImage(t, host, "lib/src", "v1", `{"m":1}`, "a", "b")

	changed, pushed, err := transferBackend(context.Background(), host+"/lib/src:v1", host+"/me/dst:v1")
	if err != nil || !changed || pushed != manifest.Digest {
		t.Fatalf("transfer = %t, %s, %v", changed, pushed, err)
	}
	if got := destManifestDigest(t, host, "me/dst", "v1"); got != manifest.Digest {
		t.Fatalf("destination tag = %s, want %s", got, manifest.Digest)
	}
	if n := log.count(http.MethodGet, "/v2/lib/src/blobs/sha256:"); n != mountedTransferBlobReads {
		t.Fatalf("%d blobs were read from the source, want %d; mounted blobs must not be", n, mountedTransferBlobReads)
	}
	if n := log.count(http.MethodPut, "/v2/me/dst/blobs/uploads/") + log.count(http.MethodPatch, "/v2/me/dst/blobs/uploads/"); n > 2*mountedTransferBlobReads {
		t.Fatalf("%d upload writes, want at most %d for mounted blobs", n, 2*mountedTransferBlobReads)
	}
	if n := log.count(http.MethodPost, "/v2/me/dst/blobs/uploads/"); n < 2 {
		t.Fatalf("%d upload requests, want a mount request for each layer", n)
	}
}

func TestTransferOfAnIndexMountsTheLayersOfEveryPlatform(t *testing.T) {
	if !backendMounts {
		t.Skip("this backend does not ask for a mount")
	}
	log := &requestLog{}
	host := mountingRegistry(t, "mount", log)
	amd, amdLayers := seedImage(t, host, "lib/src", "amd", `{"arch":"amd64"}`, "shared", "amd-only")
	arm, armLayers := seedImage(t, host, "lib/src", "arm", `{"arch":"arm64"}`, "shared", "arm-only")
	amd.Platform = &ocispec.Platform{OS: "linux", Architecture: "amd64"}
	arm.Platform = &ocispec.Platform{OS: "linux", Architecture: "arm64"}
	index := ocispec.Index{MediaType: ocispec.MediaTypeImageIndex, Manifests: []ocispec.Descriptor{amd, arm}}
	index.SchemaVersion = 2
	root := seedManifest(t, host, "lib/src", "v1", index, ocispec.MediaTypeImageIndex)

	_, pushed, err := transferBackend(context.Background(), host+"/lib/src:v1", host+"/me/dst:v1")
	if err != nil || pushed != root.Digest {
		t.Fatalf("transfer = %s, %v; want %s", pushed, err, root.Digest)
	}
	for _, l := range append(amdLayers, armLayers...) {
		if blobStatus(t, host, "me/dst", l.Digest) != http.StatusOK {
			t.Fatalf("layer %s missing at the destination", l.Digest)
		}
		if n := log.count(http.MethodGet, "/v2/lib/src/blobs/"+l.Digest.String()); n != 0 {
			t.Fatalf("layer %s was read from the source %d times; a mounted layer is not", l.Digest, n)
		}
	}
	if n := log.count(http.MethodPost, "/v2/me/dst/blobs/uploads/"); n < 3 {
		t.Fatalf("%d upload requests, want a mount request for each distinct layer", n)
	}
}

// Raw-file model layers of an unknown media type mount too, and the manifest arrives unchanged.
func TestTransferMountsRawModelLayers(t *testing.T) {
	if !backendMounts {
		t.Skip("this backend does not ask for a mount")
	}
	log := &requestLog{}
	host := mountingRegistry(t, "mount", log)
	cfg := seedBlob(t, host, "lib/src", []byte(`{"config":"model"}`))
	cfg.MediaType = "application/vnd.cncf.model.config.v1+json"
	weights := seedBlob(t, host, "lib/src", []byte(strings.Repeat("GGUF-weights-", 5000)))
	weights.MediaType = "application/vnd.cncf.model.weight.v1.raw"
	m := ocispec.Manifest{MediaType: ocispec.MediaTypeImageManifest, Config: cfg, Layers: []ocispec.Descriptor{weights}}
	m.SchemaVersion = 2
	manifest := seedManifest(t, host, "lib/src", "v1", m, ocispec.MediaTypeImageManifest)

	_, pushed, err := transferBackend(context.Background(), host+"/lib/src:v1", host+"/me/dst:v1")
	if err != nil || pushed != manifest.Digest {
		t.Fatalf("transfer = %s, %v; want %s", pushed, err, manifest.Digest)
	}
	if got := destManifestDigest(t, host, "me/dst", "v1"); got != manifest.Digest {
		t.Fatalf("destination tag = %s, want %s", got, manifest.Digest)
	}
	if n := log.count(http.MethodGet, "/v2/lib/src/blobs/"+weights.Digest.String()); n != 0 {
		t.Fatalf("the weights were read from the source %d times, want a mount", n)
	}
}

func TestTransferFallsBackToACopyWhenTheRegistryWillNotMount(t *testing.T) {
	for _, mode := range []string{"ignore", "refuse"} {
		t.Run(mode, func(t *testing.T) {
			log := &requestLog{}
			host := mountingRegistry(t, mode, log)
			manifest, layers := seedImage(t, host, "lib/src", "v1", `{"m":2}`, "a", "b")

			_, pushed, err := transferBackend(context.Background(), host+"/lib/src:v1", host+"/me/dst:v1")
			if err != nil || pushed != manifest.Digest {
				t.Fatalf("transfer = %s, %v", pushed, err)
			}
			if n := log.count(http.MethodGet, "/v2/lib/src/blobs/sha256:"); n != 3 {
				t.Fatalf("%d blobs read from the source, want all 3 copied", n)
			}
			for _, l := range layers {
				if blobStatus(t, host, "me/dst", l.Digest) != http.StatusOK {
					t.Fatalf("layer %s did not reach the destination", l.Digest)
				}
			}
		})
	}
}

func TestTransferBetweenRegistriesNeverAsksForAMount(t *testing.T) {
	srcLog, dstLog := &requestLog{}, &requestLog{}
	src := startLoggedRegistry(t, srcLog, nil)
	dst := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		dstLog.record(r)
		if r.URL.Query().Get("mount") != "" {
			t.Errorf("mount requested across registries: %s", r.URL)
		}
		return false
	})
	seedImage(t, src, "lib/src", "v1", `{}`, "a")
	if _, _, err := transferBackend(context.Background(), src+"/lib/src:v1", dst+"/me/dst:v1"); err != nil {
		t.Fatal(err)
	}
}

// credentials and redirects

// A registry refusing the credentials on either side fails fast with its own message, no retry storm or hang.
func TestTransferWithRefusedCredentialsFailsFastWithTheRegistrysWords(t *testing.T) {
	for _, side := range []string{"source", "destination"} {
		t.Run(side, func(t *testing.T) {
			isolateCredentials(t)
			refusing := &requestLog{}
			refuse := func(w http.ResponseWriter, r *http.Request) bool {
				refusing.record(r)
				if u, p, ok := r.BasicAuth(); ok && u == "me" && p == "right" {
					return false
				}
				w.Header().Set("WWW-Authenticate", `Basic realm="registry"`)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"errors":[{"code":"UNAUTHORIZED","message":"authentication required"}]}`))
				return true
			}
			open := startRegistry(t)
			locked := startRegistryWithFault(t, refuse)
			if err := storeCredentials(locked, "me", "wrong"); err != nil {
				t.Fatal(err)
			}
			// Seed through the credentials that are right, then store the wrong ones.
			right := http.Header{"Authorization": {"Basic bWU6cmlnaHQ="}}
			seed := func(host string, h http.Header) ocispec.Descriptor {
				layer := blobDescriptor([]byte("layer-" + side))
				layer.MediaType = ocispec.MediaTypeImageLayer
				cfg := blobDescriptor([]byte(`{}`))
				cfg.MediaType = ocispec.MediaTypeImageConfig
				for _, b := range []struct {
					d    ocispec.Descriptor
					data []byte
				}{{layer, []byte("layer-" + side)}, {cfg, []byte(`{}`)}} {
					start := registryDo(t, http.MethodPost, "http://"+host+"/v2/org/img/blobs/uploads/", nil, h)
					base, _ := url.Parse("http://" + host)
					loc, _ := base.Parse(start.Header.Get("Location"))
					q := loc.Query()
					q.Set("digest", b.d.Digest.String())
					loc.RawQuery = q.Encode()
					registryDo(t, http.MethodPut, loc.String(), b.data, h)
				}
				m := ocispec.Manifest{MediaType: ocispec.MediaTypeImageManifest, Config: cfg, Layers: []ocispec.Descriptor{layer}}
				m.SchemaVersion = 2
				raw, _ := json.Marshal(m)
				hh := h.Clone()
				hh.Set("Content-Type", ocispec.MediaTypeImageManifest)
				registryDo(t, http.MethodPut, "http://"+host+"/v2/org/img/manifests/v1", raw, hh)
				return layer
			}
			var src, dst string
			if side == "source" {
				seed(locked, right)
				src, dst = locked, open
			} else {
				seed(open, http.Header{})
				src, dst = open, locked
			}
			refusing.mu.Lock()
			refusing.reqs = nil
			refusing.mu.Unlock()

			start := time.Now()
			_, _, err := transferBackend(context.Background(), src+"/org/img:v1", dst+"/me/img:v1")
			if err == nil {
				t.Fatal("transfer succeeded with refused credentials")
			}
			if msg := strings.ToLower(err.Error()); !strings.Contains(msg, "unauthorized") && !strings.Contains(msg, "authentication required") {
				t.Fatalf("error does not carry the registry's refusal: %v", err)
			}
			if d := time.Since(start); d > 20*time.Second {
				t.Fatalf("took %s to give up", d)
			}
			if n := refusing.count("", "/"); n > 60 {
				t.Fatalf("%d requests to the refusing registry: a retry storm", n)
			}
		})
	}
}

// A blob redirect to another host must not receive the registry's credentials.
func TestTransferDoesNotSendCredentialsToARedirectTarget(t *testing.T) {
	redirectedCredentialsStayHome(t, "localhost")
}

// net/http forwards credentials across ports of one host, so backends pin them to the registry's host:port where they can.
func TestTransferDoesNotSendCredentialsToAnotherPortOfTheSameHost(t *testing.T) {
	if !backendKeepsCredentialsToOnePort {
		t.Skip("this backend's HTTP client is the library's own and follows net/http's rule")
	}
	redirectedCredentialsStayHome(t, "127.0.0.1")
}

func redirectedCredentialsStayHome(t *testing.T, cdnName string) {
	t.Helper()
	isolateCredentials(t)
	var cdnAuth atomic.Value
	blobs := sync.Map{}
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if a := r.Header.Get("Authorization"); a != "" {
			cdnAuth.Store(a)
		}
		data, ok := blobs.Load(strings.TrimPrefix(r.URL.Path, "/"))
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(data.([]byte))
	}))
	t.Cleanup(cdn.Close)
	cdnURL := strings.Replace(cdn.URL, "127.0.0.1", cdnName, 1)

	var served atomic.Int64
	src := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if r.Header.Get("Authorization") == "" {
			w.Header().Set("WWW-Authenticate", `Basic realm="registry"`)
			w.WriteHeader(http.StatusUnauthorized)
			return true
		}
		if isBlobGet(r) {
			served.Add(1)
			http.Redirect(w, r, cdnURL+"/"+r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:], http.StatusTemporaryRedirect)
			return true
		}
		return false
	})
	if err := storeCredentials(src, "puller", "s3cret"); err != nil {
		t.Fatal(err)
	}
	dst := startRegistry(t)

	// Seeding sends no credential, so write into the CDN's table once the registry has the content.
	bearer := http.Header{"Authorization": {"Basic cHVsbGVyOnMzY3JldA=="}}
	seedBlobAuthed := func(data []byte) ocispec.Descriptor {
		desc := blobDescriptor(data)
		start := registryDo(t, http.MethodPost, "http://"+src+"/v2/org/cdn/blobs/uploads/", nil, bearer)
		base, _ := url.Parse("http://" + src)
		loc, _ := base.Parse(start.Header.Get("Location"))
		q := loc.Query()
		q.Set("digest", desc.Digest.String())
		loc.RawQuery = q.Encode()
		registryDo(t, http.MethodPut, loc.String(), data, bearer)
		blobs.Store(desc.Digest.String(), data)
		return desc
	}
	layer := seedBlobAuthed([]byte(strings.Repeat("l", 3000)))
	layer.MediaType = ocispec.MediaTypeImageLayer
	cfg := seedBlobAuthed([]byte(`{}`))
	cfg.MediaType = ocispec.MediaTypeImageConfig
	m := ocispec.Manifest{MediaType: ocispec.MediaTypeImageManifest, Config: cfg, Layers: []ocispec.Descriptor{layer}}
	m.SchemaVersion = 2
	raw, _ := json.Marshal(m)
	registryDo(t, http.MethodPut, "http://"+src+"/v2/org/cdn/manifests/v1", raw,
		http.Header{"Authorization": bearer["Authorization"], "Content-Type": {ocispec.MediaTypeImageManifest}})

	if _, _, err := transferBackend(context.Background(), src+"/org/cdn:v1", dst+"/me/cdn:v1"); err != nil {
		t.Fatal(err)
	}
	if served.Load() == 0 {
		t.Fatal("test setup: the registry never redirected a blob")
	}
	if a := cdnAuth.Load(); a != nil {
		t.Fatalf("the redirect target received Authorization %v", a)
	}
	if blobStatus(t, dst, "me/cdn", layer.Digest) != http.StatusOK {
		t.Fatal("the blob did not arrive through the redirect")
	}
}

// push from a layout

func TestPushUploadsBlobsConcurrentlyWithinTheBoundAndOnlyOnceEach(t *testing.T) {
	t.Setenv("LLMMAN_MAX_TRANSFER_STREAMS", "3")
	var inFlight gauge
	log := &requestLog{}
	all := newGate(3)
	host := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		log.record(r)
		if r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/blobs/uploads/") {
			inFlight.enter()
			defer inFlight.leave()
			all.hold(t)
		}
		return false
	})
	ref := host + "/org/many:v1"
	// Seven layers, "a" listed twice: six distinct, plus the config.
	dir, manifest := layoutWithLayers(t, ref, "a", "b", "c", "d", "e", "f", "a")

	changed, err := pushToRegistry(context.Background(), dir, ref)
	if err != nil || !changed {
		t.Fatalf("push = %t, %v", changed, err)
	}
	if got := inFlight.peak.Load(); got != 3 {
		t.Fatalf("peak uploads in flight = %d, want exactly the configured 3", got)
	}
	if n := log.count(http.MethodPost, "/v2/org/many/blobs/uploads/"); n != 7 {
		t.Fatalf("%d upload sessions, want 7: six distinct layers and the config", n)
	}
	if got := destManifestDigest(t, host, "org/many", "v1"); got != manifest.Digest {
		t.Fatalf("tag = %s, want %s", got, manifest.Digest)
	}

	log.mu.Lock()
	log.reqs = nil
	log.mu.Unlock()
	changed, err = pushToRegistry(context.Background(), dir, ref)
	if err != nil || changed {
		t.Fatalf("second push = %t, %v; want unchanged", changed, err)
	}
	if n := log.count(http.MethodPost, "/v2/org/many/blobs/uploads/"); n != 0 {
		t.Fatalf("%d upload sessions on the second push, want none", n)
	}
}

// The manifest is put last, so no manifest exists before all its blobs.
func TestPushPutsTheManifestAfterEveryBlob(t *testing.T) {
	var mu sync.Mutex
	var order []string
	host := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		if r.Method == http.MethodPut && !isCutOffManifestPut(r) {
			mu.Lock()
			order = append(order, r.URL.Path)
			mu.Unlock()
		}
		return false
	})
	ref := host + "/org/order:v1"
	dir, _ := layoutWithLayers(t, ref, "a", "b", "c")
	if _, err := pushToRegistry(context.Background(), dir, ref); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(order) != 5 || !strings.Contains(order[len(order)-1], "/manifests/") {
		t.Fatalf("PUT order = %v, want 4 blobs then the manifest", order)
	}
}

// A failed upload is retried from a fresh session, never the half-consumed one.
func TestPushRetriesAnUploadThatFailsOnce(t *testing.T) {
	var failed atomic.Bool
	log := &requestLog{}
	host := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		log.record(r)
		if r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/blobs/uploads/") && failed.CompareAndSwap(false, true) {
			http.Error(w, "storage hiccup", http.StatusBadGateway)
			return true
		}
		return false
	})
	ref := host + "/org/retry:v1"
	dir, manifest := layoutWithLayers(t, ref, "a")

	if _, err := pushToRegistry(context.Background(), dir, ref); err != nil {
		t.Fatal(err)
	}
	if got := destManifestDigest(t, host, "org/retry", "v1"); got != manifest.Digest {
		t.Fatalf("tag = %s, want %s", got, manifest.Digest)
	}
	if n := log.count(http.MethodPost, "/v2/org/retry/blobs/uploads/"); n != 3 {
		t.Fatalf("%d upload sessions, want 3: two blobs and one fresh restart", n)
	}
	// A failed attempt's progress is taken back: each byte counts once however many tries.
	progressState.mu.Lock()
	entry := *progressState.entries[ref]
	progressState.mu.Unlock()
	t.Cleanup(func() { progressDone(ref) })
	var want int64
	for _, l := range []string{strings.Repeat("a", 4096), `{}`} {
		want += int64(len(l))
	}
	if entry.total != want || entry.completed != want {
		t.Fatalf("progress = %d of %d bytes, want %d of %d", entry.completed, entry.total, want, want)
	}
}

func TestPushDoesNotRetryARefusal(t *testing.T) {
	log := &requestLog{}
	host := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		log.record(r)
		if r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/blobs/uploads/") {
			http.Error(w, "denied", http.StatusForbidden)
			return true
		}
		return false
	})
	ref := host + "/org/denied:v1"
	dir, _ := layoutWithLayers(t, ref, "a")
	if _, err := pushToRegistry(context.Background(), dir, ref); err == nil {
		t.Fatal("push to a registry that refuses uploads succeeded")
	}
	if n := log.count(http.MethodPut, "/v2/org/denied/blobs/uploads/"); n > 2 {
		t.Fatalf("%d upload attempts after a 403; a refusal is not retried", n)
	}
}

// An uncompressed layer goes up as is: gzipping would change its digest and the manifest's.
func TestPushKeepsAnUncompressedLayerByteForByte(t *testing.T) {
	host := startRegistry(t)
	ref := host + "/org/plain:v1"
	dir, manifest := layoutWithLayerType(t, ref, ocispec.MediaTypeImageLayer, "a", "b")

	if _, err := pushToRegistry(context.Background(), dir, ref); err != nil {
		t.Fatal(err)
	}
	if got := destManifestDigest(t, host, "org/plain", "v1"); got != manifest.Digest {
		t.Fatalf("tag = %s, want the layout's %s", got, manifest.Digest)
	}
	var m ocispec.Manifest
	raw, err := readBlob(dir, manifest.Digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	for _, l := range m.Layers {
		if blobStatus(t, host, "org/plain", l.Digest) != http.StatusOK {
			t.Fatalf("layer %s is not at the destination under its own digest", l.Digest)
		}
	}
}
