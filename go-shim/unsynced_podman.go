//go:build podman

package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"

	"github.com/opencontainers/go-digest"
	"go.podman.io/image/v5/manifest"
	"go.podman.io/image/v5/types"
)

// unsyncedBlobsRef is an "oci:" reference whose destination skips the
// per-blob fsync. Blobs are renamed into place only after being fully written
// and verified; a power cut can leave one short, which storage::repair and
// digest checks on use catch.
type unsyncedBlobsRef struct {
	types.ImageReference
	dir string // the layout directory, where the library keeps its temporary files
}

func (r unsyncedBlobsRef) NewImageDestination(ctx context.Context, sys *types.SystemContext) (types.ImageDestination, error) {
	dest, err := r.ImageReference.NewImageDestination(ctx, sys)
	if err != nil {
		return nil, err
	}
	shared := ""
	if sys != nil {
		shared = sys.OCISharedBlobDirPath
	}
	return unsyncedBlobsDest{ImageDestination: dest, dir: r.dir, shared: shared}, nil
}

type unsyncedBlobsDest struct {
	types.ImageDestination
	dir    string
	shared string
}

// PutBlob stores stream as the library does (a temporary file renamed to its
// digest's name, readable by everyone), minus the fsync.
func (d unsyncedBlobsDest) PutBlob(ctx context.Context, stream io.Reader, inputInfo types.BlobInfo, cache types.BlobInfoCache, isConfig bool) (_ types.BlobInfo, retErr error) {
	f, err := os.CreateTemp(d.dir, "oci-put-blob")
	if err != nil {
		return types.BlobInfo{}, err
	}
	closed := false
	defer func() {
		if !closed {
			f.Close()
		}
		if retErr != nil {
			os.Remove(f.Name())
		}
	}()

	// A known canonical digest is verified by the copy as it reads; otherwise compute it here.
	known := inputInfo.Digest != "" && inputInfo.Digest.Algorithm() == digest.Canonical
	var sum digest.Digester
	var w io.Writer = f
	if !known {
		sum = digest.Canonical.Digester()
		w = io.MultiWriter(f, sum.Hash())
	}
	size, err := io.Copy(w, stream)
	if err != nil {
		return types.BlobInfo{}, err
	}
	blobDigest := inputInfo.Digest
	if !known {
		blobDigest = sum.Digest()
	}
	if inputInfo.Size != -1 && size != inputInfo.Size {
		return types.BlobInfo{}, fmt.Errorf("size mismatch when copying %s, expected %d, got %d", blobDigest, inputInfo.Size, size)
	}
	if err := blobDigest.Validate(); err != nil {
		return types.BlobInfo{}, err
	}
	if runtime.GOOS != "windows" {
		if err := f.Chmod(0o644); err != nil {
			return types.BlobInfo{}, err
		}
	}
	root := d.shared
	if root == "" {
		root = filepath.Join(d.dir, "blobs")
	}
	path := filepath.Join(root, blobDigest.Algorithm().String(), blobDigest.Encoded())
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return types.BlobInfo{}, err
	}
	closed = true
	if err := f.Close(); err != nil {
		return types.BlobInfo{}, err
	}
	if err := os.Rename(f.Name(), path); err != nil {
		return types.BlobInfo{}, err
	}
	return types.BlobInfo{Digest: blobDigest, Size: size}, nil
}

// SupportedManifestMIMETypes adds Docker schema 2 types so such manifests are
// stored as given; converting to OCI would change the manifest digest.
func (d unsyncedBlobsDest) SupportedManifestMIMETypes() []string {
	return append(d.ImageDestination.SupportedManifestMIMETypes(),
		manifest.DockerV2Schema2MediaType, manifest.DockerV2ListMediaType)
}
