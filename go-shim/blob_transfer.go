//go:build !podman

// blob_transfer.go: blob retry and cross-repository mount shared by push and transfer.
package main

import (
	"context"
	"errors"
	"net/url"
	"strings"

	"github.com/containerd/containerd/v2/core/remotes"
	"github.com/containerd/containerd/v2/core/remotes/docker"
	"github.com/containerd/containerd/v2/pkg/labels"
	"github.com/containerd/containerd/v2/pkg/reference"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"github.com/vbauerster/mpb/v8"
)

// isPermanentRegistryErr reports an error a retry cannot fix.
func isPermanentRegistryErr(ctx context.Context) func(error) bool {
	return func(err error) bool {
		return ctx.Err() != nil || errors.Is(err, docker.ErrInvalidAuthorization) || isPermanentRequestErr(err)
	}
}

// moveBlobWithRetry runs attempt from scratch after each transient failure,
// with a fresh bar and upload session. Progress a failed attempt credited to
// key is rolled back so the blob is counted once.
func moveBlobWithRetry(
	ctx context.Context, label, key string, size int64, newBar func() *mpb.Bar,
	attempt func(newBar func() *mpb.Bar) (alreadyExists bool, err error),
) (alreadyExists bool, err error) {
	err = retryStream(ctx, label, key, isPermanentRegistryErr(ctx), func() error {
		var bar *mpb.Bar
		exists, err := attempt(func() *mpb.Bar {
			bar = newBar()
			return bar
		})
		if err != nil {
			if bar != nil {
				progressRollback(key, bar.Current(), size)
			}
			return err
		}
		alreadyExists = exists
		return nil
	})
	return alreadyExists, err
}

// manifestAlreadyThere reports whether the destination already holds desc at
// the pusher's tag. A registry only accepts a manifest whose blobs exist, so
// a hit means nothing is left to push. Any doubt is "no".
func manifestAlreadyThere(ctx context.Context, pusher remotes.Pusher, desc ocispec.Descriptor) bool {
	a, exists, err := beginPush(ctx, pusher, desc)
	if a != nil {
		a.close()
	}
	return err == nil && exists
}

// distributionSourcePrefix starts the annotation containerd's pusher reads as
// "mount this blob from that repository" (key: registry host, value: repo).
const distributionSourcePrefix = labels.LabelDistributionSource + "."

// mountHint is where blobs may be mounted from within the same registry.
type mountHint struct{ key, repo string }

// mountHintFor returns the hint for copying source to destination, or nil for
// different registries or the same repository. A refusal falls back to upload.
func mountHintFor(source, destination string) *mountHint {
	src, ok := locatorOf(source)
	dst, ok2 := locatorOf(destination)
	if !ok || !ok2 || !strings.EqualFold(src.Host, dst.Host) || src.repo == dst.repo {
		return nil
	}
	return &mountHint{key: distributionSourcePrefix + dst.Hostname(), repo: src.repo}
}

type locator struct {
	*url.URL
	repo string
}

func locatorOf(ref string) (locator, bool) {
	spec, err := reference.Parse(ref)
	if err != nil {
		return locator{}, false
	}
	u, err := url.Parse("dummy://" + spec.Locator)
	if err != nil {
		return locator{}, false
	}
	return locator{URL: u, repo: strings.TrimPrefix(u.Path, "/")}, true
}

// apply returns desc annotated so the pusher tries a mount first.
func (h *mountHint) apply(desc ocispec.Descriptor) ocispec.Descriptor {
	if h == nil {
		return desc
	}
	annotations := make(map[string]string, len(desc.Annotations)+1)
	for k, v := range desc.Annotations {
		annotations[k] = v
	}
	annotations[h.key] = h.repo
	desc.Annotations = annotations
	return desc
}

// hasMountHint reports whether desc asks the pusher to try a mount.
func hasMountHint(desc ocispec.Descriptor) bool {
	for k := range desc.Annotations {
		if strings.HasPrefix(k, distributionSourcePrefix) {
			return true
		}
	}
	return false
}

// withoutMountHint returns desc as it was before apply.
func withoutMountHint(desc ocispec.Descriptor) ocispec.Descriptor {
	annotations := make(map[string]string, len(desc.Annotations))
	for k, v := range desc.Annotations {
		if !strings.HasPrefix(k, distributionSourcePrefix) {
			annotations[k] = v
		}
	}
	if len(annotations) == 0 {
		annotations = nil
	}
	desc.Annotations = annotations
	return desc
}
