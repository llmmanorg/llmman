//go:build podman

package main

import (
	"context"
	"os"
	"path/filepath"
	"reflect"

	"github.com/opencontainers/go-digest"
	"go.podman.io/image/v5/docker"
	"go.podman.io/image/v5/docker/reference"
	compressiontypes "go.podman.io/image/v5/pkg/compression/types"
	"go.podman.io/image/v5/types"
)

// mountSeedRef is a registry destination that pre-records the source
// repository as a known location for each blob, so the library issues a
// cross-repository mount (no bytes moved) instead of uploading. The record
// comes from the unverified source manifest, so it goes only into a
// per-transfer in-memory cache (see mountSeedCache).
type mountSeedRef struct {
	types.ImageReference
	scope    types.BICTransportScope
	location types.BICLocationReference
}

// mountSeedFor returns dst wrapped to offer src as a mount source when they
// are different repositories of one registry, else dst unchanged.
func mountSeedFor(src, dst types.ImageReference) types.ImageReference {
	from, to := src.DockerReference(), dst.DockerReference()
	if from == nil || to == nil || src.Transport() != docker.Transport || dst.Transport() != docker.Transport {
		return dst
	}
	if reference.Domain(from) != reference.Domain(to) || reference.Path(from) == reference.Path(to) {
		return dst
	}
	return mountSeedRef{
		ImageReference: dst,
		scope:          types.BICTransportScope{Opaque: reference.Domain(to)},
		location:       types.BICLocationReference{Opaque: reference.TrimNamed(from).Name()},
	}
}

// mountSeedCache returns a system context with a per-transfer in-memory blob
// info cache. The library falls back to memory when the cache directory cannot
// be created, so the directory is a path below a regular file; a temp-dir
// database would sync to disk on every write. cleanup removes the file. ok is
// false when there is nothing to seed.
func mountSeedCache(ref types.ImageReference) (sys *types.SystemContext, cleanup func(), ok bool) {
	if _, seeded := ref.(mountSeedRef); !seeded {
		return nil, func() {}, false
	}
	f, err := os.CreateTemp("", "llmman-no-blobinfo-")
	if err != nil {
		return nil, func() {}, false
	}
	_ = f.Close()
	return &types.SystemContext{BlobInfoCacheDir: filepath.Join(f.Name(), "cache")}, func() { _ = os.Remove(f.Name()) }, true
}

func (r mountSeedRef) NewImageDestination(ctx context.Context, sys *types.SystemContext) (types.ImageDestination, error) {
	dest, err := r.ImageReference.NewImageDestination(ctx, sys)
	if err != nil {
		return nil, err
	}
	return mountSeedDest{ImageDestination: dest, ref: r}, nil
}

type mountSeedDest struct {
	types.ImageDestination
	ref mountSeedRef
}

// TryReusingBlob records the source repository as a known location of the
// blob, then lets the library look for it there.
func (d mountSeedDest) TryReusingBlob(ctx context.Context, info types.BlobInfo, cache types.BlobInfoCache, canSubstitute bool) (bool, types.BlobInfo, error) {
	if cache != nil && info.Digest != "" && recordCompression(cache, info.Digest, info.CompressionAlgorithm) {
		cache.RecordKnownLocation(docker.Transport, d.ref.scope, info.Digest, d.ref.location)
	}
	return d.ImageDestination.TryReusingBlob(ctx, info, cache, canSubstitute)
}

// recordCompression records how the blob d is compressed (nil algo means
// uncompressed). The cache method takes a type from the library's internal
// package, hence reflection; it reports false, recording nothing, if the
// method is missing or has an unexpected shape.
func recordCompression(cache types.BlobInfoCache, d digest.Digest, algo *compressiontypes.Algorithm) bool {
	method := reflect.ValueOf(cache).MethodByName("RecordDigestCompressorData")
	if !method.IsValid() {
		return false
	}
	mt := method.Type()
	if mt.NumIn() != 2 || mt.NumOut() != 0 || mt.In(0) != reflect.TypeOf(d) || mt.In(1).Kind() != reflect.Struct {
		return false
	}
	data := reflect.New(mt.In(1)).Elem()
	base, specific := data.FieldByName("BaseVariantCompressor"), data.FieldByName("SpecificVariantCompressor")
	if !base.IsValid() || base.Kind() != reflect.String || !specific.IsValid() || specific.Kind() != reflect.String {
		return false
	}
	name := "uncompressed"
	if algo != nil {
		name = algo.Name()
	}
	base.SetString(name)
	specific.SetString("unknown")
	method.Call([]reflect.Value{reflect.ValueOf(d), data})
	return true
}
