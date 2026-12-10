//go:build !podman

package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/containerd/containerd/v2/core/remotes/docker"
)

// Pull latency is mostly round trips. Two are avoidable: connections are
// dialed while the token is fetched (warmPool), and the token is requested
// from the previously seen challenge (challengeCache, primeAuth). A wrong
// guess costs one wasted connection or token request; tokens are still only
// requested at a realm the registry itself named.

// warmPool holds connections dialed ahead of the requests that will take them.
// It is installed as a transport's DialTLSContext.
type warmPool struct {
	dial func(ctx context.Context) (net.Conn, error)
	max  time.Duration

	mu      sync.Mutex
	idle    []warmConn
	pending int
	changed chan struct{}
	closed  bool
}

type warmConn struct {
	conn net.Conn
	at   time.Time
}

// warmConnMaxAge bounds spare age: a server may drop an idle connection.
const warmConnMaxAge = 5 * time.Second

func (p *warmPool) start(ctx context.Context, n int) {
	p.mu.Lock()
	p.pending += n
	p.mu.Unlock()
	for i := 0; i < n; i++ {
		go func() {
			c, err := p.dial(ctx)
			p.mu.Lock()
			defer p.mu.Unlock()
			p.pending--
			if err == nil {
				if p.closed {
					c.Close()
				} else {
					p.idle = append(p.idle, warmConn{c, time.Now()})
				}
			}
			close(p.changed)
			p.changed = make(chan struct{})
		}()
	}
}

// take returns a spare connection, waiting for one still being dialed, or nil.
func (p *warmPool) take(ctx context.Context) net.Conn {
	for {
		p.mu.Lock()
		for len(p.idle) > 0 {
			c := p.idle[len(p.idle)-1]
			p.idle = p.idle[:len(p.idle)-1]
			if time.Since(c.at) <= p.max {
				p.mu.Unlock()
				return c.conn
			}
			c.conn.Close()
		}
		if p.pending == 0 {
			p.mu.Unlock()
			return nil
		}
		changed := p.changed
		p.mu.Unlock()
		select {
		case <-changed:
		case <-ctx.Done():
			return nil
		}
	}
}

// close drops the spares nobody took, and any still being dialed on arrival.
func (p *warmPool) close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
	for _, c := range p.idle {
		c.conn.Close()
	}
	p.idle = nil
}

// warmRegistry dials n connections to ref's registry and returns a func that
// releases the unused ones. It is a no-op for plain HTTP, proxies, or
// transports it cannot dial for.
func warmRegistry(ctx context.Context, hosts docker.RegistryHosts, ref string, n int) func() {
	registry, _, err := splitRepository(ref)
	if err != nil {
		return func() {}
	}
	list, err := hosts(registry)
	if err != nil {
		return func() {}
	}
	for _, h := range list {
		if h.Capabilities&docker.HostCapabilityResolve == 0 {
			continue
		}
		if pool := installWarmPool(h); pool != nil {
			pool.start(ctx, n)
			return pool.close
		}
		break
	}
	return func() {}
}

func installWarmPool(h docker.RegistryHost) *warmPool {
	if h.Scheme != "https" || h.Client == nil {
		return nil
	}
	tr, ok := h.Client.Transport.(*http.Transport)
	if !ok || tr.DialContext == nil || tr.DialTLSContext != nil {
		return nil
	}
	if tr.Proxy != nil {
		probe := &http.Request{URL: &url.URL{Scheme: "https", Host: h.Host}}
		if proxy, err := tr.Proxy(probe); err != nil || proxy != nil {
			return nil
		}
	}
	addr := h.Host
	if _, _, err := net.SplitHostPort(addr); err != nil {
		addr = net.JoinHostPort(addr, "443")
	}
	// Replicates the transport's own dial plus TLS handshake.
	dialTLS := func(ctx context.Context, addr string) (net.Conn, error) {
		raw, err := tr.DialContext(ctx, "tcp", addr)
		if err != nil {
			return nil, err
		}
		cfg := &tls.Config{}
		if tr.TLSClientConfig != nil {
			cfg = tr.TLSClientConfig.Clone()
		}
		if cfg.ServerName == "" {
			cfg.ServerName, _, _ = net.SplitHostPort(addr)
		}
		if tr.TLSHandshakeTimeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, tr.TLSHandshakeTimeout)
			defer cancel()
		}
		conn := tls.Client(raw, cfg)
		if err := conn.HandshakeContext(ctx); err != nil {
			raw.Close()
			return nil, err
		}
		return conn, nil
	}
	pool := &warmPool{max: warmConnMaxAge, changed: make(chan struct{})}
	pool.dial = func(ctx context.Context) (net.Conn, error) { return dialTLS(ctx, addr) }
	// Set before the operation's first request, on a transport made for it.
	tr.DialTLSContext = func(ctx context.Context, network, a string) (net.Conn, error) {
		if a == addr {
			if c := pool.take(ctx); c != nil {
				return c, nil
			}
		}
		return dialTLS(ctx, a)
	}
	return pool
}

// challengeCache persists, per registry host, the last Bearer challenge
// (realm and service) in the user cache dir. A stale entry only costs a round
// trip. Credentials go to the remembered realm, so entries expire after
// challengeMaxAge.
type challengeCache struct {
	mu   sync.Mutex
	path string
	seen map[string]cachedChallenge
	read bool
	now  func() time.Time
}

type cachedChallenge struct {
	Header string `json:"challenge"`
	At     int64  `json:"at"` // unix seconds
}

const challengeMaxAge = 24 * time.Hour

func (c *challengeCache) clock() time.Time {
	if c.now != nil {
		return c.now()
	}
	return time.Now()
}

var challenges = &challengeCache{}

func (c *challengeCache) file() string {
	if c.path != "" {
		return c.path
	}
	dir, err := os.UserCacheDir()
	if err != nil {
		return ""
	}
	return filepath.Join(dir, "llmman", "registry-challenges.json")
}

func (c *challengeCache) load() {
	if c.read {
		return
	}
	c.read = true
	c.seen = map[string]cachedChallenge{}
	if path := c.file(); path != "" {
		if data, err := os.ReadFile(path); err == nil {
			if json.Unmarshal(data, &c.seen) != nil || c.seen == nil {
				c.seen = map[string]cachedChallenge{}
			}
		}
	}
}

// bearerChallenge keeps only the registry-wide realm and service of a Bearer
// challenge; scope and error parameters are repository-specific and dropped.
// It returns "" unless header is a Bearer challenge with an HTTPS realm.
func bearerChallenge(header string) string {
	if !strings.HasPrefix(header, "Bearer ") {
		return ""
	}
	realm := bearerParam(header, "realm")
	if u, err := url.Parse(realm); err != nil || u.Scheme != "https" || u.Host == "" {
		return ""
	}
	out := `Bearer realm="` + realm + `"`
	if service := bearerParam(header, "service"); service != "" {
		out += `,service="` + service + `"`
	}
	return out
}

// get returns the cached, unexpired challenge header for host, or "".
func (c *challengeCache) get(host string) string {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.load()
	e, ok := c.seen[host]
	if !ok || c.clock().Sub(time.Unix(e.At, 0)) > challengeMaxAge || e.At > c.clock().Unix()+60 {
		return ""
	}
	return bearerChallenge(e.Header)
}

// forget drops host's challenge after it led to a refused token.
func (c *challengeCache) forget(host string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.load()
	if _, ok := c.seen[host]; !ok {
		return
	}
	delete(c.seen, host)
	c.save()
}

// remember stores the challenge of a 401 from host if it changed.
func (c *challengeCache) remember(host string, header http.Header) {
	h := bearerChallenge(header.Get("Www-Authenticate"))
	if h == "" || len(header.Values("Www-Authenticate")) != 1 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.load()
	// Also refreshed past half its age, so daily use keeps the entry without a write per pull.
	if e, ok := c.seen[host]; ok && e.Header == h && c.clock().Sub(time.Unix(e.At, 0)) < challengeMaxAge/2 {
		return
	}
	c.seen[host] = cachedChallenge{Header: h, At: c.clock().Unix()}
	c.save()
}

// save writes the cache atomically; failure is ignored.
func (c *challengeCache) save() {
	path := c.file()
	if path == "" {
		return
	}
	data, err := json.Marshal(c.seen)
	if err != nil || os.MkdirAll(filepath.Dir(path), 0o700) != nil {
		return
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".challenges-*")
	if err != nil {
		return
	}
	_, werr := tmp.Write(data)
	if cerr := tmp.Close(); werr != nil || cerr != nil || os.Rename(tmp.Name(), path) != nil {
		os.Remove(tmp.Name())
	}
}

// bearerParam reads one quoted parameter of a Bearer challenge header.
func bearerParam(header, name string) string {
	rest := strings.TrimPrefix(header, "Bearer ")
	for _, part := range splitChallenge(rest) {
		k, v, ok := strings.Cut(part, "=")
		if ok && strings.EqualFold(strings.TrimSpace(k), name) {
			return strings.Trim(strings.TrimSpace(v), `"`)
		}
	}
	return ""
}

// splitChallenge splits on commas outside quotes.
func splitChallenge(s string) []string {
	var parts []string
	start, quoted := 0, false
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '"':
			quoted = !quoted
		case ',':
			if !quoted {
				parts = append(parts, s[start:i])
				start = i + 1
			}
		}
	}
	return append(parts, s[start:])
}

// primeAuth feeds host's authorizer the cached challenge so the next request
// fetches its token without a 401 first. It reports whether it did, and sends
// nothing itself.
func primeAuth(ctx context.Context, host docker.RegistryHost) bool {
	if host.Authorizer == nil {
		return false
	}
	header := challenges.get(host.Host)
	if header == "" {
		return false
	}
	fake := &http.Response{
		StatusCode: http.StatusUnauthorized,
		Header:     http.Header{"Www-Authenticate": []string{header}},
		Request:    &http.Request{URL: &url.URL{Scheme: host.Scheme, Host: host.Host, Path: "/v2/"}, Header: http.Header{}},
	}
	return host.Authorizer.AddResponses(ctx, []*http.Response{fake}) == nil
}
