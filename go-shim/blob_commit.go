//go:build !podman

// blob_commit.go: finishing the upload of a large blob. containerd gives every
// request 30 seconds to be answered and sends the blob again when an upload is
// not, but a registry may need many minutes to store one.
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"sync/atomic"
	"time"

	"github.com/containerd/containerd/v2/core/remotes"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

// unansweredError is a fully sent upload that got no answer, so the registry
// may have the blob. It has no Unwrap: containerd would see a timeout or EOF
// and send the blob again.
type unansweredError struct{ cause error }

func (e *unansweredError) Error() string {
	return fmt.Sprintf("the registry did not confirm the finished upload: %v", e.cause)
}

func isUnanswered(err error) bool {
	var e *unansweredError
	return errors.As(err, &e)
}

// commitTransport waits commitTimeout for the answer to a large blob upload
// and leaves every other request to base.
type commitTransport struct{ base *http.Transport }

// waitForCommit installs commitTransport (a dockerconfig.UpdateClientFunc).
func waitForCommit(c *http.Client) error {
	if tr, ok := c.Transport.(*http.Transport); ok {
		c.Transport = &commitTransport{base: tr}
	}
	return nil
}

func (t *commitTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Method != http.MethodPut || req.Body == nil ||
		req.ContentLength < commitWait.largeBlob || !req.URL.Query().Has("digest") {
		return t.base.RoundTrip(req)
	}
	// The timeout is per transport, so this request gets its own.
	tr := t.base.Clone()
	tr.ResponseHeaderTimeout = commitTimeout(req.ContentLength)
	tr.DisableKeepAlives = true

	body := &countedBody{ReadCloser: req.Body}
	req = req.WithContext(req.Context()) // a RoundTripper must not change its request
	req.Body = body
	resp, err := tr.RoundTrip(req)
	if body.read.Load() < req.ContentLength || req.Context().Err() != nil {
		return resp, err
	}
	if err != nil {
		return nil, &unansweredError{err}
	}
	// A gateway's answer when the registry behind it gave none.
	if resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusGatewayTimeout {
		resp.Body.Close()
		return nil, &unansweredError{errors.New(resp.Status)}
	}
	return resp, nil
}

type countedBody struct {
	io.ReadCloser
	read atomic.Int64
}

func (b *countedBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.read.Add(int64(n))
	return n, err
}

// commitResolver's pushers remember their ref, so that an unanswered upload
// can be looked up.
type commitResolver struct{ remotes.Resolver }

type commitPusher struct {
	remotes.Pusher
	ref string
}

func (r commitResolver) Pusher(ctx context.Context, ref string) (remotes.Pusher, error) {
	p, err := r.Resolver.Pusher(ctx, ref)
	if err != nil {
		return nil, err
	}
	return commitPusher{p, ref}, nil
}

// storedAnyway asks the registry for desc until it has it or the time is up.
func (a *pushAttempt) storedAnyway(desc ocispec.Descriptor) bool {
	p, ok := a.pusher.(commitPusher)
	if !ok {
		return false
	}
	ctx, cancel := context.WithTimeout(a.ctx, min(commitTimeout(desc.Size), commitWait.pollFor))
	defer cancel()
	// A mirror's answer says nothing about the registry pushed to.
	fetcher, err := newResolver(withoutMirrors(ctx)).Fetcher(ctx, p.ref)
	if err != nil {
		return false
	}
	byDigest, ok := fetcher.(remotes.FetcherByDigest)
	if !ok {
		return false
	}
	fmt.Fprintf(os.Stderr, "\n[llmman] no answer to the finished upload of %s; checking whether the registry has it\n", shortDigest(desc.Digest))
	for pause := commitWait.pollPause; ; pause = min(2*pause, commitWait.pollMax) {
		// Only a HEAD: the content is requested on the first Read.
		if rc, got, err := byDigest.FetchByDigest(ctx, desc.Digest); err == nil {
			rc.Close()
			return got.Size == desc.Size
		}
		select {
		case <-ctx.Done():
			return false
		case <-time.After(pause):
		}
	}
}
