// Helpers for tests that run against an in-memory registry on either backend.
package main

import (
	"archive/tar"
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-containerregistry/pkg/registry"
	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

// startRegistry brings up an in-memory OCI registry and returns its host:port.
func startRegistry(t *testing.T) string {
	t.Helper()
	return startRegistryWithFault(t, nil)
}

// startRegistryWithFault is startRegistry with an optional interceptor; fault
// returning true means it wrote the response and the registry must not see the request.
func startRegistryWithFault(t *testing.T, fault func(http.ResponseWriter, *http.Request) bool) string {
	t.Helper()
	return startRegistryWithOptions(t, fault)
}

func startRegistryWithOptions(t *testing.T, fault func(http.ResponseWriter, *http.Request) bool, opts ...registry.Option) string {
	t.Helper()
	opts = append(opts, registry.Logger(nopLogger(t)))
	reg := registry.New(opts...)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if fault != nil && fault(w, r) {
			return
		}
		reg.ServeHTTP(w, r)
	}))
	t.Cleanup(srv.Close)
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatalf("parse registry URL: %v", err)
	}
	trustRegistry(t, u.Host)
	return u.Host
}

// nopLogger silences the registry's per-request logging.
func nopLogger(t *testing.T) *log.Logger {
	t.Helper()
	return log.New(io.Discard, "", 0)
}

// requestLog records the requests a registry received.
type requestLog struct {
	mu   sync.Mutex
	reqs []string // "METHOD /path"
}

func (l *requestLog) record(r *http.Request) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.reqs = append(l.reqs, r.Method+" "+r.URL.Path)
}

func (l *requestLog) count(method, pathPrefix string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, req := range l.reqs {
		m, p, _ := strings.Cut(req, " ")
		if (method == "" || m == method) && strings.HasPrefix(p, pathPrefix) {
			n++
		}
	}
	return n
}

// startLoggedRegistry is startRegistryWithFault that also records every
// request; fail, when set and true, makes it answer 503 to everything.
func startLoggedRegistry(t *testing.T, log *requestLog, fail func() bool) string {
	t.Helper()
	return startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		log.record(r)
		if fail != nil && fail() {
			http.Error(w, "mirror is down", http.StatusServiceUnavailable)
			return true
		}
		return false
	})
}

func blobDescriptor(data []byte) ocispec.Descriptor {
	return ocispec.Descriptor{
		MediaType: "application/vnd.cncf.model.weight.v1.raw",
		Digest:    digest.FromBytes(data),
		Size:      int64(len(data)),
	}
}

func fetchBlob(t *testing.T, host, repo string, dgst digest.Digest) (string, int) {
	t.Helper()
	resp, err := http.Get("http://" + host + "/v2/" + repo + "/blobs/" + dgst.String())
	if err != nil {
		t.Fatalf("GET blob: %v", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read blob: %v", err)
	}
	return string(body), resp.StatusCode
}

func registryDo(t *testing.T, method, target string, body []byte, header http.Header) *http.Response {
	t.Helper()
	req, err := http.NewRequest(method, target, bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	for k, v := range header {
		req.Header[k] = v
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, target, err)
	}
	resp.Body.Close()
	return resp
}

func seedBlob(t *testing.T, host, repo string, data []byte) ocispec.Descriptor {
	t.Helper()
	desc := blobDescriptor(data)
	start := registryDo(t, http.MethodPost, "http://"+host+"/v2/"+repo+"/blobs/uploads/", nil, nil)
	if start.StatusCode != http.StatusAccepted {
		t.Fatalf("start upload: %s", start.Status)
	}
	base, _ := url.Parse("http://" + host)
	loc, err := base.Parse(start.Header.Get("Location"))
	if err != nil {
		t.Fatal(err)
	}
	q := loc.Query()
	q.Set("digest", desc.Digest.String())
	loc.RawQuery = q.Encode()
	if put := registryDo(t, http.MethodPut, loc.String(), data, nil); put.StatusCode != http.StatusCreated {
		t.Fatalf("finish upload: %s", put.Status)
	}
	return desc
}

func seedManifest(t *testing.T, host, repo, ref string, m any, mediaType string) ocispec.Descriptor {
	t.Helper()
	raw, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	put := registryDo(t, http.MethodPut, "http://"+host+"/v2/"+repo+"/manifests/"+ref, raw,
		http.Header{"Content-Type": {mediaType}})
	if put.StatusCode != http.StatusCreated {
		t.Fatalf("put manifest: %s", put.Status)
	}
	return ocispec.Descriptor{MediaType: mediaType, Digest: digest.FromBytes(raw), Size: int64(len(raw))}
}

// seedImage puts an image with one layer per entry into repo:tag and returns its descriptors.
func seedImage(t *testing.T, host, repo, tag, config string, layers ...string) (ocispec.Descriptor, []ocispec.Descriptor) {
	t.Helper()
	cfg := seedBlob(t, host, repo, []byte(config))
	cfg.MediaType = ocispec.MediaTypeImageConfig
	var descs []ocispec.Descriptor
	for _, l := range layers {
		d := seedBlob(t, host, repo, []byte(strings.Repeat(l, 4096)))
		d.MediaType = ocispec.MediaTypeImageLayer
		descs = append(descs, d)
	}
	m := ocispec.Manifest{MediaType: ocispec.MediaTypeImageManifest, Config: cfg, Layers: descs}
	m.SchemaVersion = 2
	return seedManifest(t, host, repo, tag, m, ocispec.MediaTypeImageManifest), descs
}

func destManifestDigest(t *testing.T, host, repo, ref string) digest.Digest {
	t.Helper()
	resp := registryDo(t, http.MethodHead, "http://"+host+"/v2/"+repo+"/manifests/"+ref, nil,
		http.Header{"Accept": {ocispec.MediaTypeImageManifest + ", " + ocispec.MediaTypeImageIndex}})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("manifest %s in %s: %s", ref, repo, resp.Status)
	}
	return digest.Digest(resp.Header.Get("Docker-Content-Digest"))
}

func blobStatus(t *testing.T, host, repo string, d digest.Digest) int {
	t.Helper()
	return registryDo(t, http.MethodHead, "http://"+host+"/v2/"+repo+"/blobs/"+d.String(), nil, nil).StatusCode
}

// gauge records the peak number of concurrent calls.
type gauge struct{ now, peak atomic.Int64 }

func (g *gauge) enter() {
	n := g.now.Add(1)
	for {
		p := g.peak.Load()
		if n <= p || g.peak.CompareAndSwap(p, n) {
			return
		}
	}
}

func (g *gauge) leave() { g.now.Add(-1) }

// isCutOffManifestPut reports whether r is a manifest PUT with no body. The
// existence check abandons such a PUT, and whether it reaches the registry is
// a race, so tests must not count it. The body is restored for the registry.
func isCutOffManifestPut(r *http.Request) bool {
	if r.Method != http.MethodPut || !strings.Contains(r.URL.Path, "/manifests/") {
		return false
	}
	data, err := io.ReadAll(r.Body)
	r.Body.Close()
	r.Body = io.NopCloser(bytes.NewReader(data))
	return err != nil || len(data) == 0
}

// startUnserializedRegistry is startRegistry for concurrent uploads. The
// in-memory registry holds a lock while reading an upload body, so each body
// is read in full before the registry sees the request.
func startUnserializedRegistry(t *testing.T) string {
	t.Helper()
	return startRegistryWithFault(t, func(_ http.ResponseWriter, r *http.Request) bool {
		if (r.Method == http.MethodPut || r.Method == http.MethodPatch) && strings.Contains(r.URL.Path, "/blobs/uploads/") {
			data, err := io.ReadAll(r.Body)
			r.Body.Close()
			if err != nil {
				return false
			}
			r.Body = io.NopCloser(bytes.NewReader(data))
			r.ContentLength = int64(len(data))
		}
		return false
	})
}

// gate holds callers of hold until want are held at once, then releases all.
// If want never arrive it opens after gateTimeout and the test fails with the count seen.
type gate struct {
	want int
	mu   sync.Mutex
	held int
	open chan struct{}
}

const gateTimeout = 30 * time.Second

func newGate(want int) *gate { return &gate{want: want, open: make(chan struct{})} }

func (g *gate) hold(t *testing.T) {
	g.mu.Lock()
	select {
	case <-g.open:
		g.mu.Unlock()
		return
	default:
	}
	g.held++
	if g.held == g.want {
		close(g.open)
		g.mu.Unlock()
		return
	}
	g.mu.Unlock()
	select {
	case <-g.open:
	case <-time.After(gateTimeout):
		g.mu.Lock()
		defer g.mu.Unlock()
		select {
		case <-g.open:
		default:
			t.Errorf("only %d calls were in flight together after %s, want %d", g.held, gateTimeout, g.want)
			close(g.open)
		}
	}
}

func isBlobGet(r *http.Request) bool {
	return r.Method == http.MethodGet && strings.Contains(r.URL.Path, "/blobs/sha256:")
}

// isLayerGet is isBlobGet excluding the config, which a backend may read before any layer.
func isLayerGet(r *http.Request, config digest.Digest) bool {
	return isBlobGet(r) && !strings.HasSuffix(r.URL.Path, config.String())
}

// mountingRegistry serves source "lib/src" and destination "me/dst" as two
// in-memory registries behind one listener. mode is how the destination
// answers a mount request: "mount" (201), "ignore" (202) or "refuse" (403).
func mountingRegistry(t *testing.T, mode string, log *requestLog) string {
	t.Helper()
	srcReg := registry.New(registry.Logger(nopLogger(t)))
	dstReg := registry.New(registry.Logger(nopLogger(t)))
	var mounted sync.Map
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		log.record(r)
		const dst = "/v2/me/dst/"
		if !strings.HasPrefix(r.URL.Path, dst) {
			srcReg.ServeHTTP(w, r)
			return
		}
		if r.Method == http.MethodHead && strings.Contains(r.URL.Path, "/blobs/sha256:") {
			if _, ok := mounted.Load(r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]); ok {
				// A mounted blob is the source's: answer as the source does.
				head := r.Clone(r.Context())
				head.URL.Path = "/v2/lib/src/" + strings.TrimPrefix(r.URL.Path, dst)
				srcReg.ServeHTTP(w, head)
				return
			}
		}
		if mount := r.URL.Query().Get("mount"); r.Method == http.MethodPost && mount != "" {
			if from := r.URL.Query().Get("from"); from != "lib/src" {
				t.Errorf("mount from %q, want the source repository", from)
			}
			switch mode {
			case "mount":
				mounted.Store(mount, true)
				w.Header().Set("Docker-Content-Digest", mount)
				w.Header().Set("Location", dst+"blobs/"+mount)
				w.WriteHeader(http.StatusCreated)
				return
			case "refuse":
				w.WriteHeader(http.StatusForbidden)
				return
			}
		}
		dstReg.ServeHTTP(w, r)
	}))
	t.Cleanup(srv.Close)
	u, _ := url.Parse(srv.URL)
	trustRegistry(t, u.Host)
	return u.Host
}

// layoutWithLayers stages an image of the given layers in a fresh layout under ref.
func layoutWithLayers(t *testing.T, ref string, layers ...string) (string, ocispec.Descriptor) {
	t.Helper()
	return layoutWithLayerType(t, ref, "application/vnd.cncf.model.weight.v1.raw", layers...)
}

// layoutWithLayerType is layoutWithLayers with the given layer media type.
func layoutWithLayerType(t *testing.T, ref, mt string, layers ...string) (string, ocispec.Descriptor) {
	t.Helper()
	dir := t.TempDir()
	if err := ensureLayout(dir); err != nil {
		t.Fatal(err)
	}
	var descs []ocispec.Descriptor
	for _, l := range layers {
		d, err := writeBlob(dir, mt, layerBytes(mt, l))
		if err != nil {
			t.Fatal(err)
		}
		descs = append(descs, d)
	}
	config, err := writeBlob(dir, "application/vnd.cncf.model.config.v1+json", []byte(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	m := ocispec.Manifest{MediaType: ocispec.MediaTypeImageManifest, Config: config, Layers: descs}
	m.SchemaVersion = 2
	raw, _ := json.Marshal(m)
	desc, err := writeBlob(dir, ocispec.MediaTypeImageManifest, raw)
	if err != nil {
		t.Fatal(err)
	}
	if err := writeManifestRef(dir, ref, desc); err != nil {
		t.Fatal(err)
	}
	return dir, desc
}

// layerBytes returns a test layer: repeated content, or a tar of it for the image layer type.
func layerBytes(mediaType, content string) []byte {
	data := []byte(strings.Repeat(content, 4096))
	if mediaType != ocispec.MediaTypeImageLayer {
		return data
	}
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	_ = tw.WriteHeader(&tar.Header{Name: "file-" + content, Mode: 0o644, Size: int64(len(data))})
	_, _ = tw.Write(data)
	_ = tw.Close()
	return buf.Bytes()
}
