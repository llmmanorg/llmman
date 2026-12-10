//go:build !podman

// Docker backend hooks for transfer_test.go and registry_testutil_test.go.
package main

import (
	"context"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	digest "github.com/opencontainers/go-digest"
)

// backendMounts is whether a same-registry transfer mounts blobs.
const backendMounts = true

// unchangedRerunBlobReads is the source blob reads for an already-present image.
const unchangedRerunBlobReads = 0

// mountedTransferBlobReads is the source blob reads when every layer mounts.
const mountedTransferBlobReads = 0

// backendKeepsCredentialsToOnePort is whether a redirect to another port of
// the same host is sent no credentials.
const backendKeepsCredentialsToOnePort = true

func transferBackend(ctx context.Context, source, destination string) (bool, digest.Digest, error) {
	return dockerTransfer(ctx, source, destination)
}

// trustRegistry is called for every registry a test starts.
func trustRegistry(*testing.T, string) {}

// isolateCredentials points credential lookup at an empty per-test store.
func isolateCredentials(t *testing.T) { isolatedDockerConfigDir(t) }

// storeCredentials logs in to the isolated store.
func storeCredentials(host, user, password string) error { return dockerLogin(host, user, password) }

// A token endpoint redirecting within the registry host must not hang the transfer.
func TestTokenRedirectWithinTheRegistryHostDoesNotHang(t *testing.T) {
	isolateCredentials(t)
	var enforce atomic.Bool
	var host string
	src := startRegistryWithFault(t, func(w http.ResponseWriter, r *http.Request) bool {
		switch r.URL.Path {
		case "/token":
			http.Redirect(w, r, "/token2", http.StatusTemporaryRedirect)
			return true
		case "/token2":
			_, _ = w.Write([]byte(`{"token":"t"}`))
			return true
		}
		if !enforce.Load() || r.Header.Get("Authorization") == "Bearer t" {
			return false
		}
		w.Header().Set("WWW-Authenticate", `Bearer realm="http://`+host+`/token",service="test"`)
		w.WriteHeader(http.StatusUnauthorized)
		return true
	})
	host = src
	dst := startRegistry(t)
	seedImage(t, src, "org/tok", "v1", "{}", "a")
	enforce.Store(true)

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if _, _, err := transferBackend(ctx, src+"/org/tok:v1", dst+"/me/tok:v1"); err != nil {
		t.Fatal(err)
	}
}
