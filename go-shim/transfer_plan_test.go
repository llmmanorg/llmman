//go:build !podman

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"testing"

	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

type mapFetcher map[digest.Digest][]byte

func (m mapFetcher) Fetch(_ context.Context, desc ocispec.Descriptor) (io.ReadCloser, error) {
	return io.NopCloser(bytes.NewReader(m[desc.Digest])), nil
}

func TestPlanTransferAcceptsSHA512ChildManifest(t *testing.T) {
	child, _ := json.Marshal(ocispec.Manifest{Config: ocispec.Descriptor{Digest: digest.FromString("cfg"), Size: 3}})
	childDesc := ocispec.Descriptor{
		MediaType: ocispec.MediaTypeImageManifest,
		Digest:    digest.SHA512.FromBytes(child),
		Size:      int64(len(child)),
	}
	root, _ := json.Marshal(ocispec.Index{Manifests: []ocispec.Descriptor{childDesc}})
	rootDesc := ocispec.Descriptor{
		MediaType: ocispec.MediaTypeImageIndex,
		Digest:    digest.FromBytes(root),
		Size:      int64(len(root)),
	}
	fetcher := mapFetcher{childDesc.Digest: child, rootDesc.Digest: root}
	plan, err := planTransfer(context.Background(), fetcher, rootDesc, 2)
	if err != nil {
		t.Fatalf("planTransfer: %v", err)
	}
	if len(plan.manifests) != 2 || len(plan.blobs) != 1 {
		t.Fatalf("plan has %d manifests and %d blobs, want 2 and 1", len(plan.manifests), len(plan.blobs))
	}

	fetcher[childDesc.Digest] = []byte(`{"config":{}}`)
	if _, err := planTransfer(context.Background(), fetcher, rootDesc, 2); err == nil {
		t.Fatal("planTransfer accepted a child manifest that does not match its digest")
	}
}
