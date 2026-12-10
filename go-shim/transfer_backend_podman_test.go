//go:build podman

// Podman backend hooks for transfer_test.go and registry_testutil_test.go.
package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	digest "github.com/opencontainers/go-digest"
	"go.podman.io/image/v5/pkg/sysregistriesv2"
)

// backendMounts is whether a same-registry transfer mounts blobs (see mountSeedFor).
const backendMounts = true

// unchangedRerunBlobReads is the source blob reads for an already-present image (the config).
const unchangedRerunBlobReads = 1

// mountedTransferBlobReads is the source blob reads when every layer mounts (the config).
const mountedTransferBlobReads = 1

// backendKeepsCredentialsToOnePort is whether a redirect to another port of
// the same host is sent no credentials.
const backendKeepsCredentialsToOnePort = false

func transferBackend(ctx context.Context, source, destination string) (bool, digest.Digest, error) {
	return podmanTransfer(ctx, source, destination)
}

var trusted struct {
	mu    sync.Mutex
	hosts map[*testing.T][]string
}

// trustRegistry allows plain HTTP to host via a per-test registries.conf.
func trustRegistry(t *testing.T, host string) {
	t.Helper()
	trusted.mu.Lock()
	defer trusted.mu.Unlock()
	if trusted.hosts == nil {
		trusted.hosts = map[*testing.T][]string{}
	}
	if _, ok := trusted.hosts[t]; !ok {
		t.Cleanup(func() {
			trusted.mu.Lock()
			delete(trusted.hosts, t)
			trusted.mu.Unlock()
			sysregistriesv2.InvalidateCache()
		})
	}
	trusted.hosts[t] = append(trusted.hosts[t], host)
	// Per-test blob info cache so earlier runs cannot decide whether a blob mounts.
	t.Setenv("XDG_DATA_HOME", t.TempDir())

	var conf strings.Builder
	conf.WriteString("unqualified-search-registries = []\n")
	for _, h := range trusted.hosts[t] {
		fmt.Fprintf(&conf, "\n[[registry]]\nlocation = %q\ninsecure = true\n", h)
	}
	path := filepath.Join(t.TempDir(), fmt.Sprintf("registries-%d.conf", len(trusted.hosts[t])))
	if err := os.WriteFile(path, []byte(conf.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CONTAINERS_REGISTRIES_CONF", path)
	sysregistriesv2.InvalidateCache()
}

// isolateCredentials points credential lookup at an empty per-test auth file.
func isolateCredentials(t *testing.T) {
	t.Helper()
	t.Setenv("REGISTRY_AUTH_FILE", filepath.Join(t.TempDir(), "auth.json"))
}

// storeCredentials writes a login to the auth file isolateCredentials chose.
func storeCredentials(host, user, password string) error {
	body, err := json.Marshal(map[string]any{"auths": map[string]any{
		host: map[string]string{"auth": base64.StdEncoding.EncodeToString([]byte(user + ":" + password))},
	}})
	if err != nil {
		return err
	}
	return os.WriteFile(os.Getenv("REGISTRY_AUTH_FILE"), body, 0o600)
}
