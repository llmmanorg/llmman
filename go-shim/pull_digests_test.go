package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

// A pull keeps layers byte for byte, so uncompressed tar layers keep their digests.
func TestPullKeepsLayerAndManifestDigests(t *testing.T) {
	host := startRegistry(t)
	manifest, layers := seedImage(t, host, "org/plain", "v1", `{"architecture":"amd64","os":"linux"}`, "a", "b")
	dst := t.TempDir()
	if err := pullToLayout(context.Background(), host+"/org/plain:v1", dst); err != nil {
		t.Fatalf("pull: %v", err)
	}
	for _, d := range append([]string{manifest.Digest.Encoded()}, layers[0].Digest.Encoded(), layers[1].Digest.Encoded()) {
		if _, err := os.Stat(filepath.Join(dst, "blobs", "sha256", d)); err != nil {
			t.Errorf("blob %s was not stored under its own digest: %v", d, err)
		}
	}
}

// The caller of a fetch tags it once checked, so the ref keeps what it had.
func TestFetchLeavesTheStoredRef(t *testing.T) {
	host := startRegistry(t)
	config := `{"architecture":"amd64","os":"linux"}`
	ref := host + "/org/moving:v1"
	old, _ := seedImage(t, host, "org/moving", "v1", config, "a")
	dst := t.TempDir()
	if err := pullToLayout(context.Background(), ref, dst); err != nil {
		t.Fatalf("pull: %v", err)
	}
	moved, layers := seedImage(t, host, "org/moving", "v1", config, "a", "b")
	var fetched ocispec.Descriptor
	err := fetchToLayout(context.Background(), ref, dst, func(_ string, desc ocispec.Descriptor) error {
		fetched = desc
		return nil
	})
	if err != nil || fetched.Digest != moved.Digest {
		t.Fatalf("fetched %v, %v, want %v", fetched.Digest, err, moved.Digest)
	}
	if _, err := os.Stat(filepath.Join(dst, "blobs", "sha256", layers[1].Digest.Encoded())); err != nil {
		t.Errorf("the new layer was not stored: %v", err)
	}
	if stored, err := readManifestRef(dst, ref); err != nil || stored.Digest != old.Digest {
		t.Errorf("the ref points at %v, %v, want %v", stored.Digest, err, old.Digest)
	}
}

const (
	dockerSchema2Manifest = "application/vnd.docker.distribution.manifest.v2+json"
	dockerSchema2Config   = "application/vnd.docker.container.image.v1+json"
	dockerSchema2Layer    = "application/vnd.docker.image.rootfs.diff.tar.gzip"
)

// seedSchema2Image puts a Docker schema 2 image (gzip layers) into repo at tag.
func seedSchema2Image(t *testing.T, host, repo, tag string, layers ...string) (ocispec.Descriptor, []ocispec.Descriptor) {
	t.Helper()
	cfg := seedBlob(t, host, repo, []byte(`{"architecture":"amd64","os":"linux","rootfs":{"type":"layers","diff_ids":[]}}`))
	cfg.MediaType = dockerSchema2Config
	var descs []ocispec.Descriptor
	for _, l := range layers {
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		_, _ = zw.Write([]byte(strings.Repeat(l, 4096)))
		_ = zw.Close()
		d := seedBlob(t, host, repo, buf.Bytes())
		d.MediaType = dockerSchema2Layer
		descs = append(descs, d)
	}
	m := ocispec.Manifest{MediaType: dockerSchema2Manifest, Config: cfg, Layers: descs}
	m.SchemaVersion = 2
	return seedManifest(t, host, repo, tag, m, dockerSchema2Manifest), descs
}

// A Docker schema 2 image is stored as is, by tag or digest: manifest bytes, media type and layers.
func TestPullKeepsADockerSchema2ImageAsItIs(t *testing.T) {
	for _, byDigest := range []bool{false, true} {
		name := "by tag"
		if byDigest {
			name = "by digest"
		}
		t.Run(name, func(t *testing.T) {
			host := startRegistry(t)
			manifest, layers := seedSchema2Image(t, host, "org/schema2", "v1", "a", "b")
			ref := host + "/org/schema2:v1"
			if byDigest {
				ref = host + "/org/schema2@" + manifest.Digest.String()
			}
			dst := t.TempDir()
			if err := pullToLayout(context.Background(), ref, dst); err != nil {
				t.Fatalf("pull %s: %v", ref, err)
			}
			for _, d := range []digest.Digest{manifest.Digest, layers[0].Digest, layers[1].Digest} {
				if _, err := os.Stat(filepath.Join(dst, "blobs", "sha256", d.Encoded())); err != nil {
					t.Errorf("blob %s was not stored under its own digest: %v", d, err)
				}
			}
			listed, err := readManifestRef(dst, ref)
			if err != nil {
				t.Fatalf("the pulled reference is not recorded: %v", err)
			}
			if listed.Digest != manifest.Digest || listed.MediaType != dockerSchema2Manifest {
				t.Errorf("recorded %s %s, want %s %s", listed.MediaType, listed.Digest, dockerSchema2Manifest, manifest.Digest)
			}
		})
	}
}
