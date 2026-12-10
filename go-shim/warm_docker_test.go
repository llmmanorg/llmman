//go:build !podman

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/containerd/containerd/v2/core/remotes/docker"
	digest "github.com/opencontainers/go-digest"
)

// useChallengeCache points the process-wide challenge cache at a test-owned file.
func useChallengeCache(t *testing.T) *challengeCache {
	t.Helper()
	old := challenges
	challenges = &challengeCache{path: filepath.Join(t.TempDir(), "challenges.json")}
	t.Cleanup(func() { challenges = old })
	return challenges
}

func TestChallengeCacheKeepsOnlyUsableBearerChallenges(t *testing.T) {
	c := useChallengeCache(t)
	bearer := `Bearer realm="https://auth.example/token",service="registry.example"`
	h := http.Header{}
	h.Set("Www-Authenticate", bearer)
	c.remember("registry.example", h)

	if got := c.get("registry.example"); got != bearer {
		t.Fatalf("get = %q, want the remembered challenge", got)
	}
	if got := c.get("other.example"); got != "" {
		t.Errorf("get for an unknown host = %q", got)
	}

	again := &challengeCache{path: c.path}
	if got := again.get("registry.example"); got != bearer {
		t.Errorf("reloaded get = %q", got)
	}
	if info, err := os.Stat(c.path); err != nil || info.Mode().Perm()&0o077 != 0 {
		t.Errorf("cache file mode = %v, %v; want private", info.Mode(), err)
	}

	for name, header := range map[string][]string{
		"basic":    {`Basic realm="registry"`},
		"two":      {bearer, `Basic realm="registry"`},
		"no realm": {`Bearer service="registry.example"`},
	} {
		h := http.Header{"Www-Authenticate": header}
		other := &challengeCache{path: filepath.Join(t.TempDir(), "c.json")}
		other.remember("r.example", h)
		if got := other.get("r.example"); got != "" {
			t.Errorf("%s challenge was used: %q", name, got)
		}
	}

	insecure := &challengeCache{path: filepath.Join(t.TempDir(), "c.json")}
	insecure.remember("r.example", http.Header{"Www-Authenticate": {`Bearer realm="http://auth.example/token",service="s"`}})
	if got := insecure.get("r.example"); got != "" {
		t.Errorf("a plain-HTTP realm was used: %q", got)
	}

	c.forget("registry.example")
	if got := c.get("registry.example"); got != "" {
		t.Errorf("forgotten challenge still returned: %q", got)
	}
	if got := (&challengeCache{path: c.path}).get("registry.example"); got != "" {
		t.Errorf("forgotten challenge is still on disk: %q", got)
	}
}

func TestChallengeCacheKeepsNoRepositoryScope(t *testing.T) {
	c := useChallengeCache(t)
	refused := `Bearer realm="https://auth.example/token",service="registry.example",scope="repository:org/private:pull",error="insufficient_scope"`
	c.remember("registry.example", http.Header{"Www-Authenticate": {refused}})
	want := `Bearer realm="https://auth.example/token",service="registry.example"`
	if got := c.get("registry.example"); got != want {
		t.Errorf("remembered = %q, want %q", got, want)
	}
	// A file with a bare-string challenge and no age is untrusted: ignored, then replaced.
	old := &challengeCache{path: filepath.Join(t.TempDir(), "c.json")}
	if err := os.WriteFile(old.path, []byte(`{"registry.example":`+strconv.Quote(refused)+`}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := old.get("registry.example"); got != "" {
		t.Errorf("read back %q from an entry without an age", got)
	}
	old.remember("registry.example", http.Header{"Www-Authenticate": {refused}})
	if got := old.get("registry.example"); got != want {
		t.Errorf("after remembering again = %q, want %q", got, want)
	}
}

func TestChallengeCacheDoesNotTrustAnEntryForLongerThanADay(t *testing.T) {
	now := time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC)
	c := &challengeCache{path: filepath.Join(t.TempDir(), "c.json"), now: func() time.Time { return now }}
	h := http.Header{"Www-Authenticate": {`Bearer realm="https://auth.example/token",service="registry.example"`}}
	c.remember("registry.example", h)
	for _, tc := range []struct {
		after time.Duration
		trust bool
	}{{time.Hour, true}, {23 * time.Hour, true}, {25 * time.Hour, false}, {-2 * time.Hour, false}} {
		now = time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC).Add(tc.after)
		fresh := &challengeCache{path: c.path, now: c.now} // as the next process reads it
		if got := fresh.get("registry.example"); (got != "") != tc.trust {
			t.Errorf("after %s: get = %q, trusted should be %t", tc.after, got, tc.trust)
		}
	}
	// Seeing the same challenge again later in the entry's life renews it.
	now = time.Date(2026, 12, 9, 12, 0, 0, 0, time.UTC).Add(20 * time.Hour)
	c = &challengeCache{path: c.path, now: c.now}
	c.remember("registry.example", h)
	now = now.Add(20 * time.Hour)
	if got := (&challengeCache{path: c.path, now: c.now}).get("registry.example"); got == "" {
		t.Error("an entry seen again 20 hours in was not renewed")
	}
}

func TestChallengeCacheSurvivesAnUnreadableFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "challenges.json")
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	c := &challengeCache{path: path}
	if got := c.get("r.example"); got != "" {
		t.Fatalf("get = %q from garbage", got)
	}
	c.remember("r.example", http.Header{"Www-Authenticate": {`Bearer realm="https://a.example/t",service="s"`}})
	var onDisk map[string]cachedChallenge
	data, err := os.ReadFile(path)
	if err != nil || json.Unmarshal(data, &onDisk) != nil || len(onDisk) != 1 {
		t.Errorf("file after remember = %q (%v)", data, err)
	}
}

func TestBearerParamReadsQuotedParametersWithCommas(t *testing.T) {
	h := `Bearer realm="https://auth.example/token?a=1,2",service="reg, istry",scope="repository:x:pull"`
	for name, want := range map[string]string{
		"realm":   "https://auth.example/token?a=1,2",
		"service": "reg, istry",
		"scope":   "repository:x:pull",
		"missing": "",
	} {
		if got := bearerParam(h, name); got != want {
			t.Errorf("bearerParam(%q) = %q, want %q", name, got, want)
		}
	}
}

// pipeDialer hands out in-memory connections and counts them.
func pipeDialer(n *atomic.Int32, delay time.Duration) func(context.Context) (net.Conn, error) {
	return func(ctx context.Context) (net.Conn, error) {
		time.Sleep(delay)
		n.Add(1)
		a, b := net.Pipe()
		go func() { <-ctx.Done(); b.Close() }()
		return a, nil
	}
}

func TestWarmPoolHandsEachSpareOutOnce(t *testing.T) {
	var dialed atomic.Int32
	p := &warmPool{dial: pipeDialer(&dialed, 20*time.Millisecond), max: time.Minute, changed: make(chan struct{})}
	p.start(context.Background(), 2)

	// Both takers arrive while dials are in flight and wait for them instead of dialing again.
	var got atomic.Int32
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if p.take(context.Background()) != nil {
				got.Add(1)
			}
		}()
	}
	wg.Wait()
	if got.Load() != 2 || dialed.Load() != 2 {
		t.Fatalf("took %d spares of %d dialed, want 2 of 2", got.Load(), dialed.Load())
	}
	if c := p.take(context.Background()); c != nil {
		t.Error("a third take found a spare in an empty pool")
	}
}

// waitFor polls cond until it holds, failing the test after a deadline.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(time.Millisecond)
	}
}

func (p *warmPool) counts() (idle, pending int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.idle), p.pending
}

func TestWarmPoolDropsSparesThatGrewStale(t *testing.T) {
	p := &warmPool{max: time.Minute, changed: make(chan struct{})}
	a, _ := net.Pipe()
	p.idle = []warmConn{{conn: a, at: time.Now().Add(-time.Hour)}}
	if c := p.take(context.Background()); c != nil {
		t.Error("a spare older than its maximum age was handed out")
	}
}

func TestWarmPoolHandsNothingOutAfterClose(t *testing.T) {
	var dialed atomic.Int32
	p := &warmPool{dial: pipeDialer(&dialed, 0), max: time.Minute, changed: make(chan struct{})}
	p.start(context.Background(), 1)
	waitFor(t, "the spare", func() bool { idle, _ := p.counts(); return idle == 1 })
	p.close()
	if c := p.take(context.Background()); c != nil {
		t.Error("a spare was handed out after close")
	}
}

func TestWarmPoolClosesADialThatFinishesAfterClose(t *testing.T) {
	release := make(chan struct{})
	var closed atomic.Bool
	p := &warmPool{max: time.Minute, changed: make(chan struct{})}
	p.dial = func(context.Context) (net.Conn, error) {
		<-release
		a, b := net.Pipe()
		go func() { _, _ = b.Read(make([]byte, 1)); closed.Store(true) }()
		return a, nil
	}
	p.start(context.Background(), 1)
	p.close()
	close(release)
	waitFor(t, "the dial to finish", func() bool { _, pending := p.counts(); return pending == 0 })
	if idle, _ := p.counts(); idle != 0 {
		t.Errorf("%d spares kept after close", idle)
	}
	waitFor(t, "the late connection to be closed", closed.Load)
}

func TestWarmPoolTakeGivesUpWhenItsContextEnds(t *testing.T) {
	var dialed atomic.Int32
	p := &warmPool{dial: pipeDialer(&dialed, time.Second), max: time.Minute, changed: make(chan struct{})}
	ctx, cancel := context.WithCancel(context.Background())
	p.start(ctx, 1)
	go func() { time.Sleep(20 * time.Millisecond); cancel() }()
	start := time.Now()
	if c := p.take(ctx); c != nil {
		t.Error("take returned a connection that was never dialed")
	}
	if time.Since(start) > 500*time.Millisecond {
		t.Errorf("take waited %v after its context ended", time.Since(start))
	}
}

// tlsRegistryHost is a RegistryHost for a TLS test server whose transport counts dials.
func tlsRegistryHost(t *testing.T, srv *httptest.Server, dials *atomic.Int32) docker.RegistryHost {
	t.Helper()
	tr := srv.Client().Transport.(*http.Transport).Clone()
	inner := tr.DialContext
	if inner == nil {
		inner = (&net.Dialer{}).DialContext
	}
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		dials.Add(1)
		return inner(ctx, network, addr)
	}
	tr.Proxy = nil
	return docker.RegistryHost{
		Client:       &http.Client{Transport: tr},
		Host:         srv.Listener.Addr().String(),
		Scheme:       "https",
		Path:         "/v2",
		Capabilities: docker.HostCapabilityPull | docker.HostCapabilityResolve,
	}
}

func hostsOf(h docker.RegistryHost) docker.RegistryHosts {
	return func(string) ([]docker.RegistryHost, error) { return []docker.RegistryHost{h}, nil }
}

func TestWarmRegistrySetsConnectionsUpBeforeRequestsAskForThem(t *testing.T) {
	var held sync.WaitGroup
	release := make(chan struct{})
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-release // every request is in flight at once, so each needs its own connection
		w.Write([]byte("ok"))
		held.Done()
	}))
	defer srv.Close()
	var dials atomic.Int32
	h := tlsRegistryHost(t, srv, &dials)
	ref := h.Host + "/ns/repo:tag"

	stop := warmRegistry(context.Background(), hostsOf(h), ref, 3)
	defer stop()
	waitFor(t, "three connections", func() bool { return dials.Load() >= 3 })
	if dials.Load() != 3 {
		t.Fatalf("%d connections dialed ahead of any request, want 3", dials.Load())
	}

	// Four concurrent requests: three take a spare, the fourth dials its own.
	var wg sync.WaitGroup
	errs := make(chan error, 4)
	for i := 0; i < 4; i++ {
		held.Add(1)
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := h.Client.Get(srv.URL + "/v2/")
			if err == nil {
				resp.Body.Close()
			}
			errs <- err
		}()
	}
	waitFor(t, "four connections", func() bool { return dials.Load() >= 4 })
	if got := dials.Load(); got != 4 {
		t.Errorf("%d connections dialed with 4 requests in flight, want 3 spares + 1 more", got)
	}
	close(release)
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Errorf("request over a warmed connection failed: %v", err)
		}
	}
}

func TestWarmRegistryLeavesPlainHTTPAndProxiedHostsAlone(t *testing.T) {
	var dials atomic.Int32
	plain := httptest.NewTLSServer(http.NotFoundHandler())
	defer plain.Close()
	h := tlsRegistryHost(t, plain, &dials)
	h.Scheme = "http"
	stop := warmRegistry(context.Background(), hostsOf(h), h.Host+"/ns/repo:tag", 3)
	stop()
	if tr := h.Client.Transport.(*http.Transport); tr.DialTLSContext != nil || dials.Load() != 0 {
		t.Error("a plain-HTTP host was warmed")
	}

	tlsSrv := httptest.NewTLSServer(http.NotFoundHandler())
	defer tlsSrv.Close()
	h = tlsRegistryHost(t, tlsSrv, &dials)
	tr := h.Client.Transport.(*http.Transport)
	tr.Proxy = func(*http.Request) (*url.URL, error) {
		return &url.URL{Scheme: "http", Host: "proxy.example:3128"}, nil
	}
	stop = warmRegistry(context.Background(), hostsOf(h), h.Host+"/ns/repo:tag", 3)
	stop()
	if tr.DialTLSContext != nil || dials.Load() != 0 {
		t.Error("a proxied host was warmed")
	}

	stop = warmRegistry(context.Background(), hostsOf(docker.RegistryHost{Scheme: "https", Host: "x.example", Client: &http.Client{Transport: roundTripFunc(nil)}, Capabilities: docker.HostCapabilityResolve}), "x.example/a/b:c", 3)
	stop()
	stop = warmRegistry(context.Background(), hostsOf(h), "not a reference", 3)
	stop()
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// tokenRegistry is a TLS registry that demands a token, serves /token, and counts requests.
type tokenRegistry struct {
	srv       *httptest.Server
	tokens    atomic.Int32
	manifests atomic.Int32 // manifest requests of any kind
	refused   atomic.Int32 // those answered 401
	body      []byte
}

func newTokenRegistry(t *testing.T) *tokenRegistry {
	t.Helper()
	r := &tokenRegistry{body: []byte(`{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json","config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":"` + digest.FromString("{}").String() + `","size":2},"layers":[]}`)}
	mux := http.NewServeMux()
	mux.HandleFunc("/token", func(w http.ResponseWriter, req *http.Request) {
		r.tokens.Add(1)
		if req.URL.Query().Get("scope") != "repository:ns/repo:pull" || req.URL.Query().Get("service") != "reg" {
			http.Error(w, "bad scope", http.StatusBadRequest)
			return
		}
		w.Write([]byte(`{"token":"t0k3n","expires_in":300}`))
	})
	mux.HandleFunc("/v2/", func(w http.ResponseWriter, req *http.Request) {
		r.manifests.Add(1)
		if req.Header.Get("Authorization") != "Bearer t0k3n" {
			r.refused.Add(1)
			w.Header().Set("Www-Authenticate", r.challenge())
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/vnd.oci.image.manifest.v1+json")
		w.Write(r.body)
	})
	r.srv = httptest.NewTLSServer(mux)
	t.Cleanup(r.srv.Close)
	return r
}

func (r *tokenRegistry) challenge() string {
	return `Bearer realm="` + r.srv.URL + `/token",service="reg"`
}

func (r *tokenRegistry) host(t *testing.T) docker.RegistryHost {
	t.Helper()
	var dials atomic.Int32
	h := tlsRegistryHost(t, r.srv, &dials)
	client := h.Client
	h.Authorizer = docker.NewDockerAuthorizer(docker.WithAuthClient(client))
	return h
}

func TestACachedChallengeSavesTheRefusedRequest(t *testing.T) {
	reg := newTokenRegistry(t)
	cache := useChallengeCache(t)

	// Cold: the registry refuses, names its realm, and the pull remembers it.
	h := reg.host(t)
	ref := h.Host + "/ns/repo:tag"
	if _, _, err := fetchManifestDirect(context.Background(), hostsOf(h), ref); err != nil {
		t.Fatalf("cold fetch: %v", err)
	}
	if reg.refused.Load() != 1 || reg.manifests.Load() != 2 || reg.tokens.Load() != 1 {
		t.Fatalf("cold: %d manifest requests (%d refused), %d token requests; want 2 (1), 1",
			reg.manifests.Load(), reg.refused.Load(), reg.tokens.Load())
	}
	if got := cache.get(h.Host); got != reg.challenge() {
		t.Fatalf("remembered challenge = %q, want %q", got, reg.challenge())
	}

	// Next process: the cached challenge fetches the token up front, so the first manifest request succeeds.
	reg.manifests.Store(0)
	reg.refused.Store(0)
	reg.tokens.Store(0)
	h = reg.host(t)
	desc, data, err := fetchManifestDirect(context.Background(), hostsOf(h), ref)
	if err != nil {
		t.Fatalf("warm fetch: %v", err)
	}
	if reg.refused.Load() != 0 || reg.manifests.Load() != 1 || reg.tokens.Load() != 1 {
		t.Errorf("warm: %d manifest requests (%d refused), %d token requests; want 1 (0), 1",
			reg.manifests.Load(), reg.refused.Load(), reg.tokens.Load())
	}
	if string(data) != string(reg.body) || desc.Digest != digest.FromBytes(reg.body) {
		t.Errorf("manifest read through a cached challenge differs: %s", desc.Digest)
	}
}

func TestAStaleCachedChallengeFailsTheFetchAndIsForgotten(t *testing.T) {
	reg := newTokenRegistry(t)
	cache := useChallengeCache(t)
	dead := httptest.NewTLSServer(http.NotFoundHandler())
	deadURL := dead.URL
	dead.Close()
	stale := http.Header{"Www-Authenticate": {`Bearer realm="` + deadURL + `/token",service="reg"`}}
	h := reg.host(t)
	cache.remember(h.Host, stale)

	ref := h.Host + "/ns/repo:tag"
	if _, _, err := fetchManifestDirect(context.Background(), hostsOf(h), ref); err == nil {
		t.Fatal("a fetch with a token that could not be had succeeded")
	}
	if got := cache.get(h.Host); got != "" {
		t.Errorf("the failed challenge is still cached: %q", got)
	}

	h = reg.host(t)
	if _, _, err := fetchManifestDirect(context.Background(), hostsOf(h), ref); err != nil {
		t.Fatalf("fetch after the cache was dropped: %v", err)
	}
	if got := cache.get(h.Host); got != reg.challenge() {
		t.Errorf("challenge after recovering = %q", got)
	}
}

func TestPrimeAuthNeedsACachedChallengeAndAnAuthorizer(t *testing.T) {
	cache := useChallengeCache(t)
	host := docker.RegistryHost{Scheme: "https", Host: "r.example", Authorizer: docker.NewDockerAuthorizer()}
	if primeAuth(context.Background(), host) {
		t.Error("primed with nothing cached")
	}
	cache.remember("r.example", http.Header{"Www-Authenticate": {`Bearer realm="https://127.0.0.1:1/token",service="reg"`}})
	host.Authorizer = nil
	if primeAuth(context.Background(), host) {
		t.Error("primed a host without an authorizer")
	}
}

func TestChallengeCacheOfJSONNullIsUsable(t *testing.T) {
	path := filepath.Join(t.TempDir(), "c.json")
	if err := os.WriteFile(path, []byte("null"), 0o600); err != nil {
		t.Fatal(err)
	}
	c := &challengeCache{path: path}
	h := http.Header{}
	h.Set("Www-Authenticate", `Bearer realm="https://auth.example/token"`)
	c.remember("registry.example", h)
	if c.get("registry.example") == "" {
		t.Fatal("a challenge remembered after a null cache is lost")
	}
}

func TestAMissingLocalFileIsNotRetried(t *testing.T) {
	err := fmt.Errorf("open blob: %w", fs.ErrNotExist)
	if !isPermanentRegistryErr(context.Background())(err) {
		t.Fatal("a missing local file was retried")
	}
}
