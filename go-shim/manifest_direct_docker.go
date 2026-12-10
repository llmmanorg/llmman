//go:build !podman

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path"
	"strings"
	"time"

	"github.com/containerd/containerd/v2/core/remotes/docker"
	"github.com/containerd/containerd/v2/pkg/reference"
	"github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

// manifestAccept lists every manifest type a pull understands.
const manifestAccept = "application/vnd.docker.distribution.manifest.v2+json, " +
	"application/vnd.docker.distribution.manifest.list.v2+json, " +
	ocispec.MediaTypeImageManifest + ", " + ocispec.MediaTypeImageIndex + ", */*"

// fetchManifestDirect reads ref's manifest with a single GET, skipping the
// resolver's HEAD. Any uncertain answer (mirrors, redirect, error status,
// digest mismatch) is an error and the caller falls back to the resolver.
func fetchManifestDirect(ctx context.Context, hosts docker.RegistryHosts, ref string) (ocispec.Descriptor, []byte, error) {
	spec, err := reference.Parse(ref)
	if err != nil {
		return ocispec.Descriptor{}, nil, err
	}
	registry := spec.Hostname()
	repository := strings.TrimPrefix(spec.Locator, registry+"/")
	object := spec.Object
	var want digest.Digest
	if i := strings.Index(object, "@"); i >= 0 {
		want = digest.Digest(object[i+1:])
		if err := want.Validate(); err != nil {
			return ocispec.Descriptor{}, nil, err
		}
		object = want.String()
	}
	if object == "" {
		return ocispec.Descriptor{}, nil, reference.ErrObjectRequired
	}
	if !mirrorsDisabled(ctx) && len(mirrorsFor(registry)) > 0 {
		return ocispec.Descriptor{}, nil, fmt.Errorf("mirrors are configured for %s", registry)
	}
	list, err := hosts(registry)
	if err != nil {
		return ocispec.Descriptor{}, nil, err
	}
	var host *docker.RegistryHost
	for i := range list {
		if list[i].Capabilities&docker.HostCapabilityResolve != 0 {
			host = &list[i]
			break
		}
	}
	if host == nil || host.Client == nil || host.Client.Transport == nil {
		return ocispec.Descriptor{}, nil, fmt.Errorf("no direct host for %s", registry)
	}
	root := host.Path
	if root == "" {
		root = "/v2"
	}
	u := url.URL{Scheme: host.Scheme, Host: host.Host, Path: path.Join(root, repository, "manifests", object)}

	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return ocispec.Descriptor{}, nil, err
	}
	req.Header.Set("Accept", manifestAccept)
	speculated := primeAuth(ctx, *host)
	rt := &authorizedTransport{base: host.Client.Transport, auth: host.Authorizer, header: host.Header, repository: repository}
	resp, err := rt.RoundTrip(req)
	if err != nil {
		if speculated {
			challenges.forget(host.Host)
		}
		return ocispec.Descriptor{}, nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		if speculated && (resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden) {
			challenges.forget(host.Host)
		}
		return ocispec.Descriptor{}, nil, fmt.Errorf("GET %s: %s", u.String(), resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxManifestBytes+1))
	if err != nil {
		return ocispec.Descriptor{}, nil, err
	}
	if int64(len(data)) > maxManifestBytes {
		return ocispec.Descriptor{}, nil, fmt.Errorf("manifest is over the %d-byte limit", maxManifestBytes)
	}
	got := digest.FromBytes(data)
	if want != "" && got != want {
		return ocispec.Descriptor{}, nil, fmt.Errorf("manifest digest %s is not %s", got, want)
	}
	if h := resp.Header.Get("Docker-Content-Digest"); h != "" && h != got.String() {
		return ocispec.Descriptor{}, nil, fmt.Errorf("manifest digest %s is not the %s the registry reported", got, h)
	}
	mediaType, _, _ := strings.Cut(resp.Header.Get("Content-Type"), ";")
	mediaType = strings.TrimSpace(mediaType)
	if !isManifestMediaType(mediaType) {
		mediaType = manifestMediaTypeOf(data)
	}
	if mediaType == "" {
		return ocispec.Descriptor{}, nil, fmt.Errorf("manifest of %s has no media type", ref)
	}
	return ocispec.Descriptor{MediaType: mediaType, Digest: got, Size: int64(len(data))}, data, nil
}

func isManifestMediaType(t string) bool {
	switch t {
	case ocispec.MediaTypeImageManifest, ocispec.MediaTypeImageIndex,
		"application/vnd.docker.distribution.manifest.v2+json",
		"application/vnd.docker.distribution.manifest.list.v2+json":
		return true
	}
	return false
}

// manifestMediaTypeOf infers a manifest's type from its mediaType field, else its shape.
func manifestMediaTypeOf(data []byte) string {
	var m struct {
		MediaType string            `json:"mediaType"`
		Manifests []json.RawMessage `json:"manifests"`
		Layers    []json.RawMessage `json:"layers"`
	}
	if json.Unmarshal(data, &m) != nil {
		return ""
	}
	switch {
	case isManifestMediaType(m.MediaType):
		return m.MediaType
	case m.Manifests != nil:
		return ocispec.MediaTypeImageIndex
	case m.Layers != nil:
		return ocispec.MediaTypeImageManifest
	}
	return ""
}
