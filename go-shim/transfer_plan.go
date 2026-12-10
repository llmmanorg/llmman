//go:build !podman

// transfer_plan.go: works out what a registry-to-registry transfer must move
// (one manifest or an index of them) before anything moves, so concurrency is
// bounded across platforms and shared layers move once.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"

	"github.com/containerd/containerd/v2/core/images"
	"github.com/containerd/containerd/v2/core/remotes"
	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

// planManifest is one manifest to put at the destination.
type planManifest struct {
	desc ocispec.Descriptor
	data []byte
}

// transferPlan is the manifests (children before the root index) and the
// distinct config and layer blobs of an image.
type transferPlan struct {
	manifests []planManifest
	blobs     []planBlob
}

// planBlob is a config or layer blob; kind is how progress names it.
type planBlob struct {
	desc ocispec.Descriptor
	kind string
}

// manifestShape is the part of a manifest or index the plan reads. One struct
// for both, so an index served under a manifest media type is still detected.
type manifestShape struct {
	Config    ocispec.Descriptor   `json:"config"`
	Layers    []ocispec.Descriptor `json:"layers"`
	Manifests []ocispec.Descriptor `json:"manifests"`
}

func (m manifestShape) isIndex(desc ocispec.Descriptor) bool {
	return images.IsIndexType(desc.MediaType) || (m.Config.Digest == "" && len(m.Manifests) > 0)
}

// planTransfer reads root and, for an index, its manifests (up to limit at a
// time). A nested index is refused before anything moves.
func planTransfer(ctx context.Context, fetcher remotes.Fetcher, root ocispec.Descriptor, limit int) (*transferPlan, error) {
	rootData, err := fetchManifestBytes(ctx, fetcher, root)
	if err != nil {
		return nil, err
	}
	var shape manifestShape
	if err := json.Unmarshal(rootData, &shape); err != nil {
		return nil, fmt.Errorf("parse manifest %s: %w", root.Digest, err)
	}
	if !shape.isIndex(root) {
		return planFrom([]planManifest{{desc: root, data: rootData}}, []manifestShape{shape}), nil
	}

	children := distinctBlobs(shape.Manifests...)
	kids := make([]planManifest, len(children))
	shapes := make([]manifestShape, len(children))
	positions := make([]int, len(children))
	for i := range positions {
		positions[i] = i
	}
	err = forEachBounded(ctx, limit, positions, func(ctx context.Context, i int) error {
		child := children[i]
		data, err := fetchManifestBytes(ctx, fetcher, child)
		if err != nil {
			return err
		}
		if err := child.Digest.Validate(); err != nil {
			return fmt.Errorf("manifest %s: %w", child.Digest, err)
		}
		if got := child.Digest.Algorithm().FromBytes(data); got != child.Digest {
			return fmt.Errorf("manifest %s: the source served %s", child.Digest, got)
		}
		var childShape manifestShape
		if err := json.Unmarshal(data, &childShape); err != nil {
			return fmt.Errorf("parse manifest %s: %w", child.Digest, err)
		}
		if childShape.isIndex(child) {
			return fmt.Errorf("manifest %s is an index inside an index, which a transfer does not follow", child.Digest)
		}
		kids[i] = planManifest{desc: child, data: data}
		shapes[i] = childShape
		return nil
	})
	if err != nil {
		return nil, err
	}
	return planFrom(append(kids, planManifest{desc: root, data: rootData}), append(shapes, shape)), nil
}

// planFrom lists the blobs of every image manifest in shapes, each digest once.
func planFrom(manifests []planManifest, shapes []manifestShape) *transferPlan {
	var images []manifestShape
	for i, shape := range shapes {
		if !shape.isIndex(manifests[i].desc) {
			images = append(images, shape)
		}
	}
	return &transferPlan{manifests: manifests, blobs: imageBlobs(images...)}
}

// imageBlobs lists config and layer blobs of shapes, each digest once.
func imageBlobs(shapes ...manifestShape) []planBlob {
	var all []ocispec.Descriptor
	kinds := map[digest.Digest]string{}
	for _, shape := range shapes {
		for _, l := range shape.Layers {
			all = append(all, l)
			if _, ok := kinds[l.Digest]; !ok {
				kinds[l.Digest] = "blob"
			}
		}
		all = append(all, shape.Config)
		kinds[shape.Config.Digest] = "config"
	}
	var blobs []planBlob
	for _, d := range distinctBlobs(all...) {
		blobs = append(blobs, planBlob{desc: d, kind: kinds[d.Digest]})
	}
	return blobs
}

// maxPlannedManifestBytes is the 4 MiB manifest size the distribution spec requires registries to accept.
const maxPlannedManifestBytes = 4 << 20

// fetchManifestBytes reads one manifest of at most maxPlannedManifestBytes.
func fetchManifestBytes(ctx context.Context, fetcher remotes.Fetcher, desc ocispec.Descriptor) ([]byte, error) {
	rc, err := fetcher.Fetch(ctx, desc)
	if err != nil {
		return nil, fmt.Errorf("fetch manifest %s: %w", desc.Digest, err)
	}
	defer rc.Close()
	data, err := io.ReadAll(io.LimitReader(rc, maxPlannedManifestBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read manifest %s: %w", desc.Digest, err)
	}
	if int64(len(data)) > maxPlannedManifestBytes {
		return nil, fmt.Errorf("manifest %s is over the %d-byte limit", desc.Digest, maxPlannedManifestBytes)
	}
	return data, nil
}
