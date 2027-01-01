//go:build !podman

package main

/*
#include <stdlib.h>
*/
import "C"

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/containerd/containerd/v2/core/content"
	"github.com/containerd/containerd/v2/core/remotes"
	"github.com/containerd/containerd/v2/core/remotes/docker"
	dockerconfig "github.com/containerd/containerd/v2/core/remotes/docker/config"
	remoteerrors "github.com/containerd/containerd/v2/core/remotes/errors"
	"github.com/containerd/containerd/v2/pkg/reference"
	"github.com/containerd/errdefs"
	dockercliconfig "github.com/docker/cli/cli/config"
	"github.com/docker/cli/cli/config/credentials"
	clitypes "github.com/docker/cli/cli/config/types"
	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"github.com/vbauerster/mpb/v8"
	"golang.org/x/sync/errgroup"
)

// ---------------------------------------------------------------------------
// Credential helpers
// ---------------------------------------------------------------------------

// dockerCredentials looks up stored credentials for host. containerd's
// dockerAuthorizer calls this with the *actual connection host* it's
// talking to (see AddResponses in containerd/v2/core/remotes/docker/
// authorizer.go: `host := last.Request.URL.Host`) — which for Docker Hub
// is "registry-1.docker.io" (containerd/dockerconfig.ConfigureHosts
// rewrites "docker.io" to that for the connection itself, but the
// Credentials callback still sees the post-rewrite host). `llmman login`/
// `docker login` store credentials under "docker.io" (or the legacy
// "index.docker.io"/"https://index.docker.io/v1/" keys real `docker
// login` also writes), never under "registry-1.docker.io" — so without
// this normalization, every push/pull that reaches an authenticated Hub
// endpoint (bearer or basic) silently runs anonymously instead (a
// credential-store miss isn't an error here, by design, so nothing ever
// surfaced this beyond a confusing downstream "insufficient_scope" or
// 401 on push).
func dockerCredentials(host string) (string, string, error) {
	cfg := dockercliconfig.LoadDefaultConfigFile(io.Discard)
	lookups := dockerHubCredentialKeys(host)
	hub := len(lookups) > 1 // only Hub lookups can resolve to an OAuth entry
	for _, lookup := range lookups {
		store := cfg.GetCredentialsStore(lookup)
		creds, err := getCredentialsWithTimeout(store, lookup)
		if err != nil {
			continue // not found under this key — try the next one
		}
		user, secret := credentialPair(creds)
		if user == "" && secret == "" {
			continue
		}
		if hub && isDockerOAuthSecret(store, secret) {
			continue
		}
		return user, secret, nil
	}
	return "", "", nil // not an error — just not found under any key
}

// nativeReferrersTransport hands the referrers GET the same transport and
// authorizer containerd already uses for pulls and pushes, so TLS, proxies,
// credential helpers and registry hosts cannot diverge from the backend.
// Mirrors are skipped: a mirror is not authoritative for referrers.
func nativeReferrersTransport(ctx context.Context, ref string) (http.RoundTripper, *url.URL, bool, error) {
	registry, repository, err := splitRepository(ref)
	if err != nil {
		return nil, nil, false, err
	}
	hosts, err := dockerconfig.ConfigureHosts(withoutMirrors(ctx), dockerconfig.HostOptions{
		Credentials: dockerCredentials,
	})(registry)
	if err != nil {
		return nil, nil, false, fmt.Errorf("load registry host configuration: %w", err)
	}
	for _, host := range hosts {
		if host.Capabilities&docker.HostCapabilityResolve == 0 {
			continue
		}
		base := http.DefaultTransport
		if host.Client != nil && host.Client.Transport != nil {
			base = host.Client.Transport
		}
		path := host.Path
		path = strings.TrimSuffix(path, "/")
		if path == "" {
			path = "/v2"
		}
		root := &url.URL{Scheme: host.Scheme, Host: host.Host, Path: path}
		return &authorizedTransport{base: base, auth: host.Authorizer, header: host.Header, repository: repository}, root, true, nil
	}
	return nil, nil, false, fmt.Errorf("no registry host configured for %s", registry)
}

// authorizedTransport runs containerd's Authorizer over each request: sign,
// send, and on a 401 feed the challenge back and retry once. That is the same
// exchange remotes/docker performs for a pull.
type authorizedTransport struct {
	base       http.RoundTripper
	auth       docker.Authorizer
	header     http.Header
	repository string
}

func (t *authorizedTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(docker.ContextWithAppendPullRepositoryScope(req.Context(), t.repository))
	for key, values := range t.header {
		if req.Header.Get(key) == "" {
			for _, value := range values {
				req.Header.Add(key, value)
			}
		}
	}
	if t.auth == nil {
		return t.base.RoundTrip(req)
	}
	first, err := t.roundTripOnce(req)
	if err != nil || first.StatusCode != http.StatusUnauthorized {
		return first, err
	}
	if err := t.auth.AddResponses(req.Context(), []*http.Response{first}); err != nil {
		return first, nil // not a challenge this authorizer understands
	}
	challenges.remember(req.URL.Host, first.Header)
	first.Body.Close()
	return t.roundTripOnce(req)
}

func (t *authorizedTransport) roundTripOnce(req *http.Request) (*http.Response, error) {
	signed := req.Clone(req.Context())
	if err := t.auth.Authorize(signed.Context(), signed); err != nil {
		return nil, err
	}
	return t.base.RoundTrip(signed)
}

// getCredentialsWithTimeout runs store.Get(lookup) with a hard deadline,
// timing out (rather than hanging this call — and so the pull/push it's
// blocking — forever) if it doesn't return in time.
//
// credentials.Store's own interface (see its doc comment) has no
// context/deadline parameter at all: when configFile.CredentialsStore
// (Docker's own config.json "credsStore" field) names a native OS
// credential helper, this call execs an external "docker-credential-
// <name>" *subprocess* (see docker-cli's NewNativeStore/
// client.NewShellProgramFunc), piping the lookup over stdin/stdout —
// with no timeout of its own either. If such a helper is configured but
// can't actually complete (e.g. a GUI-backed one — Docker Desktop's own
// credsStore, say — invoked on a headless machine with no session for it
// to reach), that subprocess call blocks forever, and so — since this is
// on containerd's own credential-lookup path, called synchronously
// before the actual registry request it's authenticating even goes out —
// does every pull/push through it, with nothing above this in the call
// stack able to time it out on its own. This was investigated as a
// candidate for an elusive Windows-only pull hang (see this repo's own
// git history) but ultimately ruled out — trace logging showed that hang
// occurring before this function, or even llmman_pull itself, ever ran.
// (That hang's actual cause turned out to be one layer further down
// than any Go code: see ffi.rs's ensure_runtime_init on the Rust side —
// Go's own c-archive auto-init constructor for Windows never runs under
// an MSVC-ABI target at all.) This timeout remains here purely as a
// real, independent hardening fix against a genuinely hanging
// credential helper on any platform, not a fix for that specific issue.
func getCredentialsWithTimeout(store credentials.Store, lookup string) (clitypes.AuthConfig, error) {
	type result struct {
		creds clitypes.AuthConfig
		err   error
	}
	ch := make(chan result, 1)
	go func() {
		creds, err := store.Get(lookup)
		ch <- result{creds, err}
	}()
	select {
	case r := <-ch:
		return r.creds, r.err
	case <-time.After(5 * time.Second):
		fmt.Fprintf(os.Stderr, "[llmman] credential store lookup for %q timed out after 5s — a native credential helper may be hung; continuing without stored credentials\n", lookup)
		return clitypes.AuthConfig{}, fmt.Errorf("credential store lookup for %q timed out", lookup)
	}
}

// dockerHubCredentialKeys returns every credential-store key that could
// plausibly hold Docker Hub credentials for a given connection host,
// broadest/most-canonical first. For any non-Hub host this is just the
// host itself, unchanged.
func dockerHubCredentialKeys(host string) []string {
	switch host {
	case "registry-1.docker.io", "index.docker.io", "docker.io", dockerIndexServer:
		return []string{"docker.io", dockerIndexServer, "index.docker.io", "registry-1.docker.io"}
	default:
		return []string{host}
	}
}

// dockerIndexServer is the key `docker login` stores Docker Hub
// credentials under.
const dockerIndexServer = "https://index.docker.io/v1/"

// credentialPair returns the username and secret to authenticate with: an
// identity token takes the place of the password.
func credentialPair(creds clitypes.AuthConfig) (user, secret string) {
	if creds.IdentityToken != "" {
		return "", creds.IdentityToken
	}
	return creds.Username, creds.Password
}

// isDockerOAuthSecret reports whether secret is the OAuth access or refresh
// token Docker Desktop's sign-in stores beside the Hub PAT. Hub rejects both
// as registry credentials, yet the fuzzy "index.docker.io" lookup can resolve
// to either. Native helpers echo the lookup name as ServerAddress rather than
// the matched entry's key, so the entry is only recognisable by its secret.
// store must be the one that returned the candidate.
func isDockerOAuthSecret(store credentials.Store, secret string) bool {
	if secret == "" {
		return false
	}
	for _, key := range []string{dockerIndexServer + "access-token", dockerIndexServer + "refresh-token"} {
		creds, err := getCredentialsWithTimeout(store, key)
		if _, s := credentialPair(creds); err == nil && s == secret {
			return true
		}
	}
	return false
}

func newResolver(ctx context.Context) remotes.Resolver {
	return commitResolver{resolverOver(registryHostsWith(ctx, waitForCommit))}
}

// registryHosts is the host configuration one operation uses, mirrors included.
// Lookups are memoized so the operation shares one connection pool and token.
func registryHosts(ctx context.Context) docker.RegistryHosts {
	return registryHostsWith(ctx, nil)
}

func registryHostsWith(ctx context.Context, update dockerconfig.UpdateClientFunc) docker.RegistryHosts {
	hosts := withRedirectPolicy(dockerconfig.ConfigureHosts(ctx, dockerconfig.HostOptions{
		Credentials:  dockerCredentials,
		UpdateClient: update,
	}))
	if !mirrorsDisabled(ctx) {
		hosts = mirroredHosts(hosts)
	}
	return sharedHosts(hosts)
}

// withRedirectPolicy keeps a request's credentials on the host:port they were
// made for: net/http compares host names only, and presigned storage URLs
// reject a request carrying a second kind of credentials.
func withRedirectPolicy(hosts docker.RegistryHosts) docker.RegistryHosts {
	return func(host string) ([]docker.RegistryHost, error) {
		list, err := hosts(host)
		for i := range list {
			if c := list[i].Client; c != nil && c.CheckRedirect == nil {
				c.CheckRedirect = keepCredentialsToTheirHost(list[i].Authorizer)
				if list[i].Authorizer != nil {
					list[i].Authorizer = tokenFetchMarker{list[i].Authorizer}
				}
			}
		}
		return list, err
	}
}

type tokenFetchKey struct{}

// tokenFetchMarker tags the context of the authorizer's token requests. A
// redirected token request must not be reauthorized: Authorize would wait on
// the very fetch that is waiting on the redirect.
type tokenFetchMarker struct{ docker.Authorizer }

func (m tokenFetchMarker) Authorize(ctx context.Context, req *http.Request) error {
	return m.Authorizer.Authorize(context.WithValue(ctx, tokenFetchKey{}, true), req)
}

func keepCredentialsToTheirHost(auth docker.Authorizer) func(*http.Request, []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		if req.URL.Host != via[0].URL.Host {
			req.Header.Del("Authorization")
		}
		if inTokenFetch, _ := req.Context().Value(tokenFetchKey{}).(bool); auth != nil && !inTokenFetch {
			if err := auth.Authorize(req.Context(), req); err != nil {
				return fmt.Errorf("failed to authorize redirect: %w", err)
			}
		}
		return nil
	}
}

func sharedHosts(hosts docker.RegistryHosts) docker.RegistryHosts {
	var mu sync.Mutex
	known := map[string][]docker.RegistryHost{}
	return func(host string) ([]docker.RegistryHost, error) {
		mu.Lock()
		defer mu.Unlock()
		if h, ok := known[host]; ok {
			return h, nil
		}
		h, err := hosts(host)
		if err == nil {
			known[host] = h
		}
		return h, err
	}
}

func resolverOver(hosts docker.RegistryHosts) remotes.Resolver {
	return docker.NewResolver(docker.ResolverOptions{
		Hosts:  hosts,
		Client: &http.Client{Timeout: 120 * time.Second},
	})
}

type bodyReadsKey struct{}

// withBodyReads has onRead called whenever bytes of a response to a request
// under the returned context arrive, also those containerd discards because
// the registry ignored a Range. It needs hosts from reportBodyReads.
func withBodyReads(ctx context.Context, onRead func()) context.Context {
	return context.WithValue(ctx, bodyReadsKey{}, onRead)
}

// reportBodyReads works on copies: warmRegistry needs the transport itself.
func reportBodyReads(hosts docker.RegistryHosts) docker.RegistryHosts {
	return func(host string) ([]docker.RegistryHost, error) {
		list, err := hosts(host)
		list = slices.Clone(list)
		for i := range list {
			if c := list[i].Client; c != nil && c.Transport != nil {
				client := *c
				client.Transport = bodyReadsTransport{c.Transport}
				list[i].Client = &client
			}
		}
		return list, err
	}
}

type bodyReadsTransport struct{ http.RoundTripper }

func (t bodyReadsTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.RoundTripper.RoundTrip(req)
	if onRead, ok := req.Context().Value(bodyReadsKey{}).(func()); ok && err == nil {
		resp.Body = reportedBody{resp.Body, onRead}
	}
	return resp, err
}

type reportedBody struct {
	io.ReadCloser
	onRead func()
}

func (b reportedBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if n > 0 {
		b.onRead()
	}
	return n, err
}

// mirroredHosts puts a registry's configured mirrors ahead of containerd's
// default host list. containerd's resolver and fetcher already walk that
// list in order, moving on when a host answers 404 or is unreachable, so
// the fallback to the registry is its own — the same mechanism as its
// hosts.toml mirrors, built in memory. Mirrors get Pull|Resolve only
// (pushes stay with the registry) and borrow the registry's client and
// authorizer, which asks dockerCredentials for the *mirror's* host: a
// mirror's login is `llmman login <mirror>`, and the registry's
// credentials never reach it. containerd adds `?ns=<registry>` to
// requests it sends to a host other than the reference's.
func mirroredHosts(defaults docker.RegistryHosts) docker.RegistryHosts {
	return func(host string) ([]docker.RegistryHost, error) {
		hosts, err := defaults(host)
		mirrors := mirrorsFor(host)
		if err != nil || len(hosts) == 0 || len(mirrors) == 0 {
			return hosts, err
		}
		registry := hosts[0]
		out := make([]docker.RegistryHost, 0, len(mirrors)+len(hosts))
		for _, m := range mirrors {
			out = append(out, docker.RegistryHost{
				Client:       registry.Client,
				Authorizer:   registry.Authorizer,
				Host:         m.host,
				Scheme:       m.scheme,
				Path:         m.path + "/v2",
				Capabilities: docker.HostCapabilityPull | docker.HostCapabilityResolve,
				Header:       registry.Header,
			})
		}
		return append(out, hosts...), nil
	}
}

// applyRegistryMirrors has nothing to do here: newResolver reads the
// configuration afresh for every operation.
func applyRegistryMirrors(mirrorSet) error { return nil }

// describeErr enriches a containerd registry error with the response body,
// when there is one — containerd's own ErrUnexpectedStatus.Error() deliberately
// omits it (only logged at debug level), which is exactly the detail needed to
// tell "repository doesn't exist", "insufficient scope", and similar registry-
// side rejections apart from each other instead of a bare, unexplained status
// code.
func describeErr(err error) error {
	var ue remoteerrors.ErrUnexpectedStatus
	if errors.As(err, &ue) && len(ue.Body) > 0 {
		return fmt.Errorf("%w: %s", err, strings.TrimSpace(string(ue.Body)))
	}
	return err
}

// ---------------------------------------------------------------------------
// ociProvider implements content.Provider backed by an OCI layout directory.
// ---------------------------------------------------------------------------

type ociProvider struct{ dir string }

func (p *ociProvider) ReaderAt(ctx context.Context, desc ocispec.Descriptor) (content.ReaderAt, error) {
	path := blobPath(p.dir, desc.Digest)
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("blob %s: %w", desc.Digest, err)
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	return &fileReaderAt{f: f, size: fi.Size()}, nil
}

type fileReaderAt struct {
	f    *os.File
	size int64
}

func (r *fileReaderAt) ReadAt(p []byte, off int64) (int, error) { return r.f.ReadAt(p, off) }
func (r *fileReaderAt) Close() error                            { return r.f.Close() }
func (r *fileReaderAt) Size() int64                             { return r.size }

// pushAttempt is an upload beginPush found necessary: the writer plus the
// cancelable context it is bound to, so a stalled write can abort just
// this attempt. Call close exactly once.
type pushAttempt struct {
	cancel context.CancelFunc
	ctx    context.Context
	cw     content.Writer
	pusher remotes.Pusher
}

// close releases the writer, then the context, so an in-flight Commit
// doesn't race its own cancellation.
func (a *pushAttempt) close() {
	_ = a.cw.Close()
	a.cancel()
}

// beginPush is the existence check, the one place that calls
// pusher.Push. It returns (nil, true, nil) if the destination already has
// desc, else an attempt the caller must close. Nothing source-side is
// opened yet, so callers fetch content only after seeing the answer.
//
// The attempt gets its own cancelable ctx (see stallWriter), so canceling
// it affects only this push and never the caller's ctx.
func beginPush(ctx context.Context, pusher remotes.Pusher, desc ocispec.Descriptor) (a *pushAttempt, alreadyExists bool, err error) {
	attemptCtx, cancel := context.WithCancel(ctx)
	cw, err := pusher.Push(attemptCtx, desc)
	if err != nil {
		cancel()
		if errdefs.IsAlreadyExists(err) {
			return nil, true, nil
		}
		// A registry may refuse a mount hint with an error rather than 202.
		if hasMountHint(desc) && ctx.Err() == nil {
			return beginPush(ctx, pusher, withoutMountHint(desc))
		}
		return nil, false, describeErr(err)
	}
	return &pushAttempt{cancel: cancel, ctx: attemptCtx, cw: cw, pusher: pusher}, false, nil
}

// copy uploads desc's content from the reader open returns, plus a
// cleanup func (may be nil; run even on error). The bar, if any, is
// aborted on a failed copy; see pushLazy for why.
func (a *pushAttempt) copy(
	desc ocispec.Descriptor,
	open func() (r io.Reader, bar *mpb.Bar, cleanup func(), err error),
) error {
	r, bar, cleanup, err := open()
	if cleanup != nil {
		defer cleanup()
	}
	if err != nil {
		return err
	}

	// See stallWriter's own comment (shared_oci.go) for why this exists:
	// content.Copy below has no way on its own to notice or escape a
	// destination write that's stopped making progress — observed in
	// practice as a registry PUT that goes quiet mid-upload and simply
	// never completes or fails, hanging the whole transfer (and, per
	// transfer.yml's job timeout, the whole CI job) for hours rather
	// than the few seconds it'd otherwise take retryStream to notice and
	// retry this file from scratch.
	sw := newStallWriter(a.cw, dlStallTimeout, a.cancel)
	defer sw.stop()

	// containerd's pushWriter (core/remotes/docker/pusher.go) only ever
	// initializes its underlying pipe inside its own Write method, the
	// first time that's called with actual data — but content.Copy below
	// never calls Write at all for a zero-byte blob (its io.ReadAtLeast
	// loop immediately gets 0, io.EOF, so the "if nr > 0" guard around
	// the Write call is never entered), leaving that pipe nil. Commit
	// then unconditionally does pw.pipe.Write(...) to check for a prior
	// read error, which panics on that nil pipe rather than returning
	// one — see docker/llmman-publisher's nemotron-3-nano:4b-safetensors
	// transfer, which crashed exactly this way pushing a real, ordinary
	// zero-byte file from that HuggingFace repository. A zero-length
	// write of our own first is a genuine no-op otherwise, and is enough
	// to make Write actually run once, initializing that pipe before
	// Commit ever gets to it.
	if desc.Size == 0 {
		if _, err := sw.Write(nil); err != nil {
			return describeErr(err)
		}
	}

	copyErr := describeErr(content.Copy(a.ctx, sw, r, desc.Size, desc.Digest))
	sw.stop()
	if isUnanswered(copyErr) && a.storedAnyway(desc) {
		copyErr = nil
	}
	if copyErr != nil {
		// A real failure partway through: the bar (if any) was already
		// incremented some amount short of its total, and never will be
		// any further — abort it explicitly so it doesn't likewise leave
		// pool.Wait() hanging on a bar that's now never going anywhere.
		// Dropped: the retry draws its own bar.
		if bar != nil {
			bar.Abort(true)
		}
		return copyErr
	}
	return nil
}

// pushLazy is beginPush followed by copy: open is only invoked once the
// destination is known to lack desc. Returns whether the blob already
// existed, so callers can print their own "already present" line.
//
// Checking existence first, unconditionally, matters for two different
// reasons depending on the caller:
//   - It avoids ever opening a (potentially multi-gigabyte) source reader
//     for content that's just going to be thrown away unread — mattering
//     beyond bandwidth, since leaving a large HTTP response body unread
//     and then closing it can itself take as long as reading it would
//     have (the transport may drain it to keep the connection reusable),
//     which otherwise looks exactly like an unexplained hang.
//   - It means a progress bar is only ever created for a blob that's
//     actually going to be incremented. mpb's (*Bar).SetTotal is
//     documented as a no-op for any bar constructed with a definite
//     (>0) total — which every bar here is, since every desc.Size is
//     already known up front — so there is no supported way to
//     retroactively mark such a bar "already done" after creating it.
//     Doing so anyway (an earlier version of this code did) silently
//     leaves that bar incomplete forever, and mpb's pool.Wait() blocks
//     forever waiting for every bar it knows about to finish — hanging
//     the whole transfer with no error and no output to explain why.
func pushLazy(
	ctx context.Context,
	pusher remotes.Pusher,
	desc ocispec.Descriptor,
	open func() (r io.Reader, bar *mpb.Bar, cleanup func(), err error),
) (alreadyExists bool, err error) {
	a, exists, err := beginPush(ctx, pusher, desc)
	if exists || err != nil {
		return exists, err
	}
	defer a.close()
	return false, a.copy(desc, open)
}

// withBar wraps r in newBar's progress bar (if newBar is non-nil, via the
// same proxyOrNop every other progress-reporting download/upload path in
// this package uses — see shared_oci.go), and returns that bar (so
// pushLazy can abort it on a copy failure) plus a cleanup func that closes
// both the proxy reader and r itself (if r is an io.Closer) — for use as
// pushLazy's open callback.
func withBar(r io.Reader, newBar func() *mpb.Bar, progressKey string) (io.Reader, *mpb.Bar, func()) {
	var bar *mpb.Bar
	closers := []io.Closer{}
	if rc, ok := r.(io.Closer); ok {
		closers = append(closers, rc)
	}
	if newBar != nil {
		bar = newBar()
		proxyRC := proxyOrNop(bar, r, progressKey)
		r = proxyRC
		closers = append(closers, proxyRC)
	}
	return r, bar, func() {
		for _, c := range closers {
			c.Close()
		}
	}
}

// pushBlob pushes a single blob from the OCI layout to the registry
// pusher, reporting progress via newBar — called, and its resulting bar
// wrapped around the read, only if the blob isn't already at the
// destination (see pushLazy). Pass nil for no progress reporting.
func pushBlob(ctx context.Context, pusher remotes.Pusher, provider *ociProvider, desc ocispec.Descriptor, newBar func() *mpb.Bar, progressKey string) (alreadyExists bool, err error) {
	return pushLazy(ctx, pusher, desc, func() (io.Reader, *mpb.Bar, func(), error) {
		ra, err := provider.ReaderAt(ctx, desc)
		if err != nil {
			return nil, nil, nil, err
		}
		r, bar, cleanup := withBar(io.NewSectionReader(ra, 0, ra.Size()), newBar, progressKey)
		return r, bar, func() { cleanup(); ra.Close() }, nil
	})
}

// pushBytes pushes an in-memory blob (a manifest or a small config/metadata
// file) directly to the registry pusher — no local file involved. Returns
// whether the destination already had this exact blob (by digest), so
// callers can tell whether anything actually changed.
func pushBytes(ctx context.Context, pusher remotes.Pusher, desc ocispec.Descriptor, data []byte) (alreadyExists bool, err error) {
	return pushLazy(ctx, pusher, desc, func() (io.Reader, *mpb.Bar, func(), error) {
		return bytes.NewReader(data), nil, nil, nil
	})
}

// pushStreamLazy pushes a blob whose digest and size are already known
// from a source opened lazily by openSource — called, and its resulting
// reader wrapped in a progress bar via newBar, only if the blob isn't
// already at the destination (see pushLazy). This is what lets `llmman
// transfer` stream a large blob straight through: bytes flow source →
// destination without ever landing on disk (or getting downloaded at all,
// if the destination turns out to already have them) in between. Pass a
// nil newBar for no progress reporting.
func pushStreamLazy(ctx context.Context, pusher remotes.Pusher, desc ocispec.Descriptor, newBar func() *mpb.Bar, openSource func() (io.ReadCloser, error)) (alreadyExists bool, err error) {
	return pushLazy(ctx, pusher, desc, func() (io.Reader, *mpb.Bar, func(), error) {
		rc, err := openSource()
		if err != nil {
			return nil, nil, nil, err
		}
		// pushStreamLazy is only used by llmman transfer (streamed
		// HuggingFace/OCI to a registry, never through the daemon's
		// per-model-keyed progress poll — see progress_state.go), so
		// there's no meaningful key to credit these bytes to.
		r, bar, cleanup := withBar(rc, newBar, "")
		return r, bar, cleanup, nil
	})
}

// ---------------------------------------------------------------------------
// Exported CGO functions
// ---------------------------------------------------------------------------

// llmman_login stores credentials for a registry in the Docker credential store.
//
//export llmman_login
func llmman_login(cServer, cUsername, cPassword *C.char) *C.char {
	if err := dockerLogin(C.GoString(cServer), C.GoString(cUsername), C.GoString(cPassword)); err != nil {
		return errResp(err)
	}
	return okResp("")
}

// dockerLogin is llmman_login's implementation, factored out so a test
// can reach it — Go forbids cgo in _test.go files. Mirrors podmanLogin
// in backend_podman.go.
//
// Unlike podman's commonauth.Login this never contacts the registry: it
// only writes to the credential store, which is what makes its success
// path testable offline (see backend_docker_auth_test.go).
func dockerLogin(server, username, password string) error {
	cfg := dockercliconfig.LoadDefaultConfigFile(io.Discard)
	store := cfg.GetCredentialsStore(server)

	if err := store.Store(clitypes.AuthConfig{
		ServerAddress: server,
		Username:      username,
		Password:      password,
	}); err != nil {
		return fmt.Errorf("store credentials: %w", err)
	}
	if err := cfg.Save(); err != nil {
		return fmt.Errorf("save config: %w", err)
	}
	return nil
}

// llmman_logout removes credentials for a registry from the Docker credential store.
//
//export llmman_logout
func llmman_logout(cServer *C.char) *C.char {
	if err := dockerLogout(C.GoString(cServer)); err != nil {
		return errResp(err)
	}
	return okResp("")
}

// dockerLogout is llmman_logout's implementation. Factored out for the
// same reason as dockerLogin above; mirrors podmanLogout.
func dockerLogout(server string) error {
	cfg := dockercliconfig.LoadDefaultConfigFile(io.Discard)
	store := cfg.GetCredentialsStore(server)
	if err := store.Erase(server); err != nil {
		return fmt.Errorf("erase credentials: %w", err)
	}
	if err := cfg.Save(); err != nil {
		return fmt.Errorf("save config: %w", err)
	}
	return nil
}

// llmman_push pushes an image from a local OCI layout directory to a registry.
// layoutDir is the path to the OCI layout root; ref is the full registry reference.
//
//export llmman_push
func llmman_push(cLayoutDir, cRef *C.char) *C.char {
	ref := C.GoString(cRef)
	progressReset(ref, "retrieving manifest")
	defer progressDone(ref)
	if _, err := pushToRegistry(context.Background(), C.GoString(cLayoutDir), ref); err != nil {
		return errResp(err)
	}
	return okResp("")
}

// pushToRegistry is llmman_push's implementation, factored out from the
// CGO entry point above so it can take and return ordinary Go types.
// Returns whether anything was actually pushed — false if every layer,
// the config, and the manifest were all already present at the
// destination by digest.
func pushToRegistry(ctx context.Context, layoutDir, ref string) (changed bool, err error) {
	manifestDesc, err := findManifestForPush(layoutDir, ref)
	if err != nil {
		return false, err
	}
	return pushDescriptorToRegistry(ctx, layoutDir, ref, manifestDesc)
}

func pushDescriptorToRegistry(ctx context.Context, layoutDir, ref string, manifestDesc ocispec.Descriptor) (changed bool, err error) {
	if manifestDesc.MediaType == ocispec.MediaTypeImageIndex {
		resolver := newResolver(ctx)
		pusher, err := resolver.Pusher(ctx, normalizeTag(ref))
		if err != nil {
			return false, fmt.Errorf("create pusher: %w", err)
		}
		present, err := pushBlob(ctx, pusher, &ociProvider{dir: layoutDir}, manifestDesc, nil, "")
		return !present, err
	}
	// Read manifest
	manifestData, err := readBlob(layoutDir, manifestDesc.Digest)
	if err != nil {
		return false, fmt.Errorf("read manifest blob: %w", err)
	}
	var manifest ocispec.Manifest
	if err := json.Unmarshal(manifestData, &manifest); err != nil {
		return false, fmt.Errorf("parse manifest: %w", err)
	}

	resolver := newResolver(ctx)
	// normalizeTag: a tagless ref pushes the manifest addressable only by
	// digest, with no tag ever created — silently, since containerd has
	// no opinion on what a missing tag should default to. See
	// transfer_docker.go's dockerTransfer for the same fix applied there.
	pusher, err := resolver.Pusher(ctx, normalizeTag(ref))
	if err != nil {
		return false, fmt.Errorf("create pusher: %w", err)
	}
	if manifestAlreadyThere(ctx, pusher, manifestDesc) {
		return false, nil
	}
	provider := &ociProvider{dir: layoutDir}

	// "Copying blob/config <digest>" progress bars, matching the familiar
	// registry-copy progress-bar wording (see copy/progress_bars.go
	// upstream).
	//
	// Blobs move concurrently (up to LLMMAN_MAX_TRANSFER_STREAMS); the
	// manifest goes last so the registry never holds one with missing blobs.
	prog := newProgressPool(40)
	var (
		anyChanged atomic.Bool
		tally      blobTally
	)
	progressSetStatus(ref, "pushing")
	blobs := imageBlobs(manifestShape{Config: manifest.Config, Layers: manifest.Layers})
	err = forEachBounded(ctx, maxTransferStreams(), blobs, func(ctx context.Context, job planBlob) error {
		short := shortDigest(job.desc.Digest)
		alreadyExists, err := moveBlobWithRetry(ctx, job.kind+" "+short, ref, job.desc.Size,
			func() *mpb.Bar {
				return addLayerBar(prog, "Copying "+job.kind+" "+short, "Copied  "+job.kind+" "+short, job.desc.Size, ref)
			},
			func(newBar func() *mpb.Bar) (bool, error) {
				return pushBlob(ctx, pusher, provider, job.desc, newBar, ref)
			})
		if err != nil {
			if job.kind == "config" {
				return fmt.Errorf("push config: %w", err)
			}
			return fmt.Errorf("push layer %s: %w", job.desc.Digest, err)
		}
		tally.add(job.desc.Size, alreadyExists)
		if alreadyExists {
			fmt.Fprintf(os.Stderr, "Copied  %s %s (already present)\n", job.kind, short)
		} else {
			anyChanged.Store(true)
		}
		return nil
	})
	prog.Wait()
	if err != nil {
		return false, err
	}
	changed = anyChanged.Load()
	if s := tally.summary("Copied"); s != "" {
		fmt.Fprintln(os.Stderr, s)
	}

	// Push manifest — no progress bar (a few hundred bytes of JSON) —
	// just a plain "Writing manifest to image destination" message
	// instead of a bar for this step.
	manifestAlreadyExists, err := pushBlob(ctx, pusher, provider, manifestDesc, nil, "")
	if err != nil {
		return false, fmt.Errorf("push manifest: %w", err)
	}
	if !manifestAlreadyExists {
		changed = true
	}
	if changed {
		fmt.Fprintln(os.Stderr, "Writing manifest to image destination")
	}
	return changed, nil
}

func pushIndexToRegistry(ctx context.Context, layoutDir, ref string, desc ocispec.Descriptor) error {
	_, err := pushDescriptorToRegistry(ctx, layoutDir, ref, desc)
	return err
}

// llmman_pull pulls an image from a registry into a local OCI layout directory.
//
//export llmman_pull
func llmman_pull(cRef, cLayoutDir *C.char) *C.char {
	ref := C.GoString(cRef)
	progressReset(ref, "pulling manifest")
	defer progressDone(ref)
	if err := pullToLayout(context.Background(), ref, C.GoString(cLayoutDir)); err != nil {
		return errResp(err)
	}
	return okResp("")
}

// fetchToLayout stores the manifest of ref and every blob it names in layoutDir,
// then hands the normalized ref and its descriptor to done. No ref is written.
func fetchToLayout(ctx context.Context, ref, layoutDir string, done func(string, ocispec.Descriptor) error) error {
	// progressKey is the exact ref llmman_pull was originally called with
	// (and the exact string the Rust daemon polls llmman_progress with —
	// see progress_state.go) — captured before classifyPullRef below
	// normalizes ref itself (e.g. defaulting in ":latest"), so progress
	// tracking always uses the same key regardless of that normalization.
	progressKey := ref
	ref, err := classifyPullRef(ref)
	if err != nil {
		return err
	}

	if err := ensureLayout(layoutDir); err != nil {
		return fmt.Errorf("init OCI layout: %w", err)
	}

	hosts := registryHosts(ctx)
	// Warm the connections the blobs will use while the manifest is fetched.
	stopWarm := warmRegistry(ctx, hosts, ref, 3)
	defer func() { stopWarm() }()
	manifestDesc, manifestData, directErr := fetchManifestDirect(ctx, hosts, ref)
	if directErr != nil {
		// Discard authorizer state (cached challenges) learned by the failed attempt.
		stopWarm()
		hosts = registryHosts(ctx)
		// No ref in the message: containerd's errors and callers already include it.
		_, desc, err := resolverOver(hosts).Resolve(ctx, ref)
		if err != nil {
			return markIfMissing(fmt.Errorf("resolve: %w", err), ref)
		}
		manifestDesc = desc
	}
	resolver := resolverOver(reportBodyReads(hosts))
	fetcher, err := resolver.Fetcher(ctx, ref)
	if err != nil {
		return fmt.Errorf("create fetcher: %w", err)
	}

	if directErr != nil {
		rc, err := fetcher.Fetch(ctx, manifestDesc)
		if err != nil {
			return fmt.Errorf("fetch manifest: %w", err)
		}
		manifestData, err = io.ReadAll(rc)
		rc.Close()
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
	}
	if _, err := writeBlob(layoutDir, manifestDesc.MediaType, manifestData); err != nil {
		return fmt.Errorf("write manifest blob: %w", err)
	}

	// Decode manifest to learn about layers and config.
	var manifest ocispec.Manifest
	if err := json.Unmarshal(manifestData, &manifest); err != nil {
		return fmt.Errorf("parse manifest: %w", err)
	}
	if manifest.Config.Digest == "" {
		// A valid image index unmarshals above without error (unknown
		// fields are ignored), just with a zero-value Config — store the
		// descriptor as-is rather than fetching a zero-digest "config".
		return done(ref, manifestDesc)
	}

	// Config is fetched alongside the layers; a failure elsewhere cancels it
	// so a stalled body cannot hold the return.
	configCtx, cancelConfig := context.WithCancel(ctx)
	defer cancelConfig()
	configDone := make(chan error, 1)
	go func() {
		configDone <- fetchWithRetry(configCtx, fetcher, manifest.Config, "config", progressKey, func(r *stallReadCloser) error {
			configData, err := io.ReadAll(r)
			if err != nil {
				return fmt.Errorf("read config: %w", blobReadError{err})
			}
			if _, err := writeBlob(layoutDir, manifest.Config.MediaType, configData); err != nil {
				return fmt.Errorf("write config blob: %w", err)
			}
			return nil
		})
	}()
	if err := ensureRoom(progressKey, layoutDir, layersMissing(layoutDir, manifest.Layers)); err != nil {
		cancelConfig()
		<-configDone
		return err
	}

	// Fetch layers in parallel — up to 6 concurrent downloads, matching podman's
	// default maxParallelDownloads.  All bars share one mpb.Progress; OnComplete
	// decorators flip each bar to "Pulled   <digest>" when done so the final static
	// line is always correct regardless of render-tick timing.
	const maxParallel = 6
	progressSetStatus(progressKey, "pulling")
	prog := mpb.New(
		mpb.WithWidth(80),
		mpb.WithOutput(os.Stderr),
		mpb.WithRefreshRate(180*time.Millisecond),
	)
	sem := make(chan struct{}, maxParallel)
	g, gctx := errgroup.WithContext(ctx)
	var barMu sync.Mutex // serialise bar creation so order matches layer order
	// One fetch per distinct blob, not per layer entry. A manifest may
	// legally list the same digest more than once — a cosign signature
	// artifact signed by two keys is exactly that, since the signature
	// itself lives in each layer's annotations while the payload blob
	// they describe is identical (see sigstore.go). Without this, two
	// entries each get their own progress bar but share one
	// singleflight'd fetch (dedupBlobFetch), and whichever bar's
	// goroutine loses the race can be left never marked complete — so
	// prog.Wait() below blocks forever. The blob is content-addressed,
	// so fetching it once satisfies every entry naming it.
	fetched := make(map[digest.Digest]bool, len(manifest.Layers))
	for _, layer := range manifest.Layers {
		layer := layer // capture
		if fetched[layer.Digest] {
			continue
		}
		fetched[layer.Digest] = true
		short := shortDigest(layer.Digest)
		if blobExists(layoutDir, layer) {
			touchBlob(blobPath(layoutDir, layer.Digest))
			fmt.Fprintf(prog, "Cached   %s\n", short)
			continue
		}
		// Create the bar before launching the goroutine so bars appear in
		// manifest order even when downloads finish out of order.
		barMu.Lock()
		bar := addLayerBar(prog, "Pulling  "+short, "Pulled   "+short, layer.Size, progressKey)
		barMu.Unlock()
		sem <- struct{}{}
		g.Go(func() error {
			defer func() { <-sem }()
			// Deduplicate against any other pull in this process (a
			// different model, running concurrently — see
			// blobFetchGroup's own doc comment) that's fetching this
			// exact same blob digest right now, rather than racing it
			// to append to the same deterministic .part file.
			//
			// Keyed by layout *and* digest, not digest alone: the
			// winner writes into its own layoutDir and every loser is
			// told the blob is on disk. That holds only while both are
			// pulling into the same directory. Signature verification
			// pulls into a fresh temp layout per call (sigstore.go), so
			// two concurrent verifications of one digest would otherwise
			// leave one of them believing it had a blob it never
			// received — and reporting a correctly signed model as
			// unverified.
			_, err := dedupBlobFetch(layoutDir+"\x00"+layer.Digest.String(), progressKey, layer.Size, func() (ocispec.Descriptor, error) {
				return fetchLayer(gctx, fetcher, layoutDir, layer, bar, progressKey)
			})
			if err != nil {
				bar.Abort(false)
				return err
			}
			// Whether this goroutine did the actual fetch or a concurrent
			// pull of a different model got there first (see
			// dedupBlobFetch), the blob is now on disk — force this bar
			// to 100% so mpb's pool.Wait() below doesn't hang waiting on
			// a bar this goroutine never itself incremented.
			bar.SetTotal(layer.Size, true)
			return nil
		})
	}
	if err := g.Wait(); err != nil {
		prog.Wait()
		cancelConfig()
		<-configDone
		return err
	}
	prog.Wait()
	if err := <-configDone; err != nil {
		return err
	}

	return done(ref, manifestDesc)
}

// fetchWithRetry runs store on the content of desc until it succeeds, retrying
// a blobReadError and giving up on a read that stalls.
func fetchWithRetry(ctx context.Context, fetcher remotes.Fetcher, desc ocispec.Descriptor, kind, progressKey string, store func(*stallReadCloser) error) error {
	isPermanent := func(err error) bool {
		var readErr blobReadError
		return !errors.As(err, &readErr) || isPermanentRegistryErr(ctx)(err) ||
			isBackendNotFound(err) || errdefs.IsFailedPrecondition(err) // more bytes than declared
	}
	return retryStream(ctx, kind+" "+shortDigest(desc.Digest), progressKey, isPermanent, func() error {
		attemptCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		var r *stallReadCloser
		rc, err := fetcher.Fetch(withBodyReads(attemptCtx, func() {
			if r != nil {
				r.heard()
			}
		}), desc)
		if err != nil {
			return fmt.Errorf("fetch %s %s: %w", kind, desc.Digest, err)
		}
		r = newStallReadCloser(rc, dlStallTimeout, cancel)
		defer r.Close()
		err = store(r)
		if err != nil && attemptCtx.Err() != nil && ctx.Err() == nil {
			return fmt.Errorf("stalled: no data for %v: %w", dlStallTimeout, err)
		}
		return err
	})
}

// fetchLayer downloads layer into layoutDir, each attempt going on from the
// .part file the one before, or an earlier pull, left.
func fetchLayer(ctx context.Context, fetcher remotes.Fetcher, layoutDir string, layer ocispec.Descriptor, bar *mpb.Bar, progressKey string) (desc ocispec.Descriptor, err error) {
	partPath := blobPath(layoutDir, layer.Digest) + ".part"
	err = fetchWithRetry(ctx, fetcher, layer, "layer", progressKey, func(r *stallReadCloser) error {
		// containerd's httpReadSeeker issues a Range: bytes=N- request, or
		// discards N bytes if the server doesn't support range requests.
		partOffset := int64(0)
		if fi, statErr := os.Stat(partPath); statErr == nil && fi.Size() > 0 {
			if seeker, ok := r.body.(io.Seeker); ok {
				if _, seekErr := seeker.Seek(fi.Size(), io.SeekStart); seekErr == nil {
					partOffset = fi.Size()
					r.pause() // hashing the .part may take longer than the clock allows
				}
			}
		}
		// The bar already counts what an earlier attempt of this pull read.
		counted := bar.Current()
		bar.SetCurrent(partOffset)
		progressAddCompleted(progressKey, partOffset-counted)
		progressRollback(progressKey, max(counted-partOffset, 0), 0)

		proxyRC := proxyOrNop(bar, r, progressKey)
		var writeErr error
		desc, writeErr = writeBlobStream(layoutDir, layer.MediaType, proxyRC, layer.Size, layer.Digest, partOffset)
		if writeErr != nil {
			var status remoteerrors.ErrUnexpectedStatus
			if errors.As(writeErr, &status) && status.StatusCode == http.StatusRequestedRangeNotSatisfiable {
				os.Remove(partPath) // the registry will not resume it
			}
			return fmt.Errorf("write layer %s: %w", layer.Digest, writeErr)
		}
		return nil
	})
	return desc, err
}

// resolveManifestDigest returns the manifest digest the registry
// currently serves for ref, without fetching the manifest body or any
// layer. containerd's resolver learns the digest from the registry's
// Docker-Content-Digest response header on a HEAD, so this is one cheap
// round trip.
//
// The only piece of signature handling that can't be backend-agnostic:
// signing and verifying are otherwise expressed entirely in terms of
// pullToLayout/pushToRegistry, which both backends already implement
// identically, but neither offers a layout-shaped way to ask "what does
// this tag point at right now" without downloading it. See sigstore.go.
func resolveManifestDigest(ctx context.Context, ref string) (digest.Digest, error) {
	_, desc, err := newResolver(ctx).Resolve(ctx, ref)
	if err != nil {
		return "", fmt.Errorf("resolve %s: %w", ref, err)
	}
	return desc.Digest, nil
}

// fetchManifestRaw returns ref's manifest bytes, without fetching any
// layer. Signature handling uses it to inspect an artifact's shape
// before deciding whether to download it — see sigstore.go.
func fetchManifestRaw(ctx context.Context, ref string) ([]byte, error) {
	resolver := newResolver(ctx)
	name, desc, err := resolver.Resolve(ctx, ref)
	if err != nil {
		return nil, fmt.Errorf("resolve: %w", err)
	}
	fetcher, err := resolver.Fetcher(ctx, name)
	if err != nil {
		return nil, fmt.Errorf("create fetcher: %w", err)
	}
	rc, err := fetcher.Fetch(ctx, desc)
	if err != nil {
		return nil, fmt.Errorf("fetch manifest: %w", err)
	}
	defer rc.Close()
	// Bounded: a manifest is JSON, and an unbounded ReadAll here would
	// let a hostile registry stream indefinitely. One byte over the
	// limit is reported as such rather than truncated, which would
	// surface as a confusing "unexpected end of JSON input".
	data, err := io.ReadAll(io.LimitReader(rc, maxManifestBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read manifest: %w", err)
	}
	if int64(len(data)) > maxManifestBytes {
		return nil, fmt.Errorf("manifest is over the %d-byte limit", maxManifestBytes)
	}
	return data, nil
}

// llmman_inspect fetches and returns the raw manifest JSON for a remote reference.
//
//export llmman_inspect
func llmman_inspect(cRef *C.char) *C.char {
	ref := C.GoString(cRef)

	data, err := fetchManifestRaw(context.Background(), ref)
	if err != nil {
		return errResp(err)
	}

	// Pretty-print
	var buf bytes.Buffer
	if err := json.Indent(&buf, data, "", "  "); err != nil {
		return okResp(string(data))
	}
	return okResp(buf.String())
}

// llmman_transfer transfers an image directly from source to destination,
// without ever writing it to the persistent local store. See
// transfer_docker.go for the three strategies this picks between
// (streamed OCI→OCI, streamed HuggingFace→OCI, and a staging-directory
// fallback for everything else) and why each exists.
//
//export llmman_transfer
func llmman_transfer(cSource, cDestination *C.char) *C.char {
	changed, pushed, err := dockerTransfer(context.Background(), C.GoString(cSource), C.GoString(cDestination))
	if err != nil {
		return errResp(err)
	}
	return okResp(transferResultJSON(changed, pushed))
}

// isBackendNotFound reports containerd's own typed "not found", which is
// more reliable than any message match. See sigstore.go's isNotFoundError.
func isBackendNotFound(err error) bool {
	return errdefs.IsNotFound(err)
}

// isImageNotFound reports whether err, from resolving ref, is the registry
// saying the image does not exist: containerd's typed not-found, or the 401
// Docker Hub gives an anonymous caller for a missing repository. With a
// login stored the 401 is the login being refused, so it does not count.
func isImageNotFound(err error, ref string) bool {
	if isBackendNotFound(err) {
		return true
	}
	return errors.Is(err, docker.ErrInvalidAuthorization) && isDockerHubRef(ref) && !hasCredentials(ref)
}

// hasCredentials reports whether a login is stored for ref's registry,
// which is the host containerd's resolver takes from ref.
func hasCredentials(ref string) bool {
	spec, err := reference.Parse(ref)
	if err != nil {
		return false
	}
	user, secret, _ := dockerCredentials(spec.Hostname())
	return user != "" || secret != ""
}
