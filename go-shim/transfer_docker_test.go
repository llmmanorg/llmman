//go:build !podman

// Tests for how a push or transfer moves image blobs (skip, bound, mount, retry),
// run against in-memory registries that count requests.
package main

import (
	"context"
	"net/http"
	"strings"
	"testing"

	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
)

func TestMountHintFor(t *testing.T) {
	for _, tc := range []struct {
		name, src, dst, wantKey, wantRepo string
	}{
		{"same registry", "ghcr.io/org/src:1", "ghcr.io/me/dst:2", "containerd.io/distribution.source.ghcr.io", "org/src"},
		{"port is not part of the key", "127.0.0.1:5000/a/b:1", "127.0.0.1:5000/c/d:1", "containerd.io/distribution.source.127.0.0.1", "a/b"},
		{"other registry", "docker.io/library/x:1", "ghcr.io/me/x:1", "", ""},
		{"other port", "127.0.0.1:5000/a:1", "127.0.0.1:5001/a:1", "", ""},
		{"same repository", "ghcr.io/org/x:1", "ghcr.io/org/x:2", "", ""},
		{"source by digest", "ghcr.io/org/x@sha256:" + strings.Repeat("a", 64), "ghcr.io/me/x:1", "containerd.io/distribution.source.ghcr.io", "org/x"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := mountHintFor(tc.src, tc.dst)
			if tc.wantKey == "" {
				if h != nil {
					t.Fatalf("hint = %+v, want none", h)
				}
				return
			}
			if h == nil || h.key != tc.wantKey || h.repo != tc.wantRepo {
				t.Fatalf("hint = %+v, want %s=%s", h, tc.wantKey, tc.wantRepo)
			}
		})
	}
}

func TestMountHintDoesNotTouchTheDescriptorItWasGiven(t *testing.T) {
	desc := blobDescriptor([]byte("x"))
	desc.Annotations = map[string]string{"keep": "me"}
	hinted := (&mountHint{key: distributionSourcePrefix + "r", repo: "a/b"}).apply(desc)
	if !hasMountHint(hinted) || hasMountHint(desc) || len(desc.Annotations) != 1 {
		t.Fatalf("apply mutated its input or added nothing: %v -> %v", desc.Annotations, hinted.Annotations)
	}
	if got := withoutMountHint(hinted); hasMountHint(got) || got.Annotations["keep"] != "me" {
		t.Fatalf("withoutMountHint = %v", got.Annotations)
	}
	if got := withoutMountHint(blobDescriptor([]byte("y"))); got.Annotations != nil {
		t.Fatalf("a descriptor with no annotations gained %v", got.Annotations)
	}
}

// helpers: seeding a registry over its plain HTTP API

func TestTransferRefusesAnIndexInsideAnIndexBeforeMovingAnything(t *testing.T) {
	srcLog, dstLog := &requestLog{}, &requestLog{}
	src := startLoggedRegistry(t, srcLog, nil)
	dst := startLoggedRegistry(t, dstLog, nil)
	inner := ocispec.Index{MediaType: ocispec.MediaTypeImageIndex}
	inner.SchemaVersion = 2
	innerDesc := seedManifest(t, src, "org/nested", "inner", inner, ocispec.MediaTypeImageIndex)
	outer := ocispec.Index{MediaType: ocispec.MediaTypeImageIndex, Manifests: []ocispec.Descriptor{innerDesc}}
	outer.SchemaVersion = 2
	seedManifest(t, src, "org/nested", "v1", outer, ocispec.MediaTypeImageIndex)

	_, _, err := dockerTransfer(context.Background(), src+"/org/nested:v1", dst+"/me/nested:v1")
	if err == nil || !strings.Contains(err.Error(), "index inside an index") {
		t.Fatalf("err = %v, want the nested index refused", err)
	}
	if n := dstLog.count(http.MethodPut, "/v2/"); n != 0 {
		t.Fatalf("the destination received %d writes before the refusal", n)
	}
}
