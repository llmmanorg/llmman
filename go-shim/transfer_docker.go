//go:build !podman

// transfer_docker.go — `llmman transfer`'s docker/containerd-backed
// implementation.
//
// A direct transfer never fully materializes an image locally before
// pushing it: it already knows every blob's digest and size up front from
// the source's own OCI manifest, so it can open a reader on the source
// blob and a writer on the destination blob at the same time and stream
// one directly into the other. This file implements that property for
// OCI registry → OCI registry (dockerTransferOCI): trivial — the source
// manifest already gives every blob's digest/size, so it's a straight
// Fetcher -> Pusher stream per blob. Blobs of all platforms move together, up
// to LLMMAN_MAX_TRANSFER_STREAMS at a time, with a mount attempted first
// within one registry.
//
// No other source kind reaches this file. A HuggingFace source is
// handled in Rust (src/hf/transfer.rs), and so are the ms://, ngc://,
// s3://, gs:// and local-path sources (src/sources), which stage
// through a throwaway local layout and then push it with llmman_push —
// none of them can stream, since none exposes a file's content digest
// ahead of downloading it, and none is the large-model-file case this
// file exists for.
package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"sync/atomic"

	"github.com/containerd/containerd/v2/core/remotes"
	"github.com/containerd/containerd/v2/pkg/reference"
	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"github.com/vbauerster/mpb/v8"
)

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

// dockerTransfer returns whether anything was actually pushed to
// destination — false if the source turned out to already be identical
// (by digest) to what's already there, e.g. re-running a transfer for a
// model that hasn't been updated at its source since the last transfer —
// and the manifest digest that now sits at destination.
//
// That digest is returned even when changed is false: `llmman transfer
// --sign-key` still has to sign an unchanged destination (the content
// being already present says nothing about whether it has been signed),
// and re-resolving the tag afterwards instead would leave a window in
// which it could be repointed at something else between the push and the
// signature. See cmd::transfer.
func dockerTransfer(ctx context.Context, source, destination string) (changed bool, pushed digest.Digest, err error) {
	// A tagless destination (e.g. "docker.io/owner/repo") must default to
	// :latest here explicitly: unlike a local OCI layout's index.json
	// (which always has some ref-name annotation to look up),
	// resolver.Pusher parses the ref as given, and a repository object
	// left empty pushes the manifest addressable only by digest — no tag
	// is ever created, silently, so a plain `docker pull owner/repo`
	// afterwards would find nothing.
	destination = normalizeTag(destination)
	normalized, err := classifySource(source)
	if err != nil {
		return false, "", err
	}
	return dockerTransferOCI(ctx, normalized, destination)
}

// ---------------------------------------------------------------------------
// OCI registry → OCI registry
// ---------------------------------------------------------------------------

func dockerTransferOCI(ctx context.Context, source, destination string) (changed bool, pushed digest.Digest, err error) {
	resolver := newResolver(ctx)
	name, manifestDesc, err := resolver.Resolve(ctx, source)
	if err != nil {
		return false, "", fmt.Errorf("resolve %s: %w", source, err)
	}
	fetcher, err := resolver.Fetcher(ctx, name)
	if err != nil {
		return false, "", fmt.Errorf("create fetcher: %w", err)
	}
	pusher, err := resolver.Pusher(ctx, destination)
	if err != nil {
		return false, "", fmt.Errorf("create pusher: %w", err)
	}

	// The destination ends up with the source's manifest bytes verbatim,
	// so the digest that will be at destination is the one already
	// resolved from source — no separate re-resolve, and nothing to race.
	pushed = manifestDesc.Digest

	// Skip everything if the destination already holds this image.
	if manifestAlreadyThere(ctx, pusher, manifestDesc) {
		return false, pushed, nil
	}

	// Plan all manifests first so blobs of every platform share one bound.
	streams := maxTransferStreams()
	plan, err := planTransfer(ctx, fetcher, manifestDesc, streams)
	if err != nil {
		return false, "", err
	}

	// "Transferring blob/config <digest>" progress bars — "Transferring",
	// not "Copying", because this is genuinely simultaneous: the fetch
	// from source and the push to destination happen at the same time,
	// streamed straight through with nothing landing on local disk in
	// between (see pushStreamLazy). "Copying" is left for llmman_push's
	// own progress bars (pushToRegistry in this file), where the source
	// is already sitting on local disk beforehand — an actual
	// one-directional copy, not a simultaneous transfer.
	//
	// One pool, a fresh bar per attempt: a bar partway through can't be
	// rewound when retryStream restarts a blob.
	prog := newProgressPool(40)
	hint := mountHintFor(name, destination)
	var (
		anyChanged atomic.Bool
		tally      blobTally
	)
	err = forEachBounded(ctx, streams, plan.blobs, func(ctx context.Context, blob planBlob) error {
		desc, kind := hint.apply(blob.desc), blob.kind
		short := shortDigest(desc.Digest)
		alreadyExists, err := moveBlobWithRetry(ctx, kind+" "+short, "", desc.Size,
			func() *mpb.Bar {
				return addLayerBar(prog, "Transferring "+kind+" "+short, "Transferred  "+kind+" "+short, desc.Size, "")
			},
			func(newBar func() *mpb.Bar) (bool, error) {
				return streamBlobFromFetcher(ctx, fetcher, pusher, desc, newBar)
			})
		if err != nil {
			return fmt.Errorf("push %s: %w", desc.Digest, err)
		}
		tally.add(desc.Size, alreadyExists)
		if alreadyExists {
			fmt.Fprintf(os.Stderr, "Transferred %s %s (already present)\n", kind, short)
		} else {
			anyChanged.Store(true)
		}
		return nil
	})
	prog.Wait()
	if err != nil {
		return false, "", err
	}
	if s := tally.summary("Transferred"); s != "" {
		fmt.Fprintln(os.Stderr, s)
	}

	// Manifests last, after every blob they name: children by digest, then
	// the root under the destination's tag. No progress bar (tiny JSON).
	if err := forEachBounded(ctx, streams, plan.manifests[:len(plan.manifests)-1], func(ctx context.Context, m planManifest) error {
		childPusher, err := resolver.Pusher(ctx, destinationByDigest(destination, m.desc.Digest))
		if err != nil {
			return fmt.Errorf("create pusher: %w", err)
		}
		alreadyExists, err := pushBytes(ctx, childPusher, m.desc, m.data)
		if err != nil {
			return fmt.Errorf("push manifest %s: %w", m.desc.Digest, err)
		}
		if !alreadyExists {
			anyChanged.Store(true)
		}
		return nil
	}); err != nil {
		return false, "", err
	}
	root := plan.manifests[len(plan.manifests)-1]
	manifestAlreadyExists, err := pushBytes(ctx, pusher, root.desc, root.data)
	if err != nil {
		return false, "", err
	}
	changed = anyChanged.Load() || !manifestAlreadyExists
	if changed {
		fmt.Fprintln(os.Stderr, "Writing manifest to image destination")
	}
	return changed, pushed, nil
}

// destinationByDigest names dgst in destination's repository without a tag:
// the pusher writes to the reference's tag, which a child manifest must not overwrite.
func destinationByDigest(destination string, dgst digest.Digest) string {
	spec, err := reference.Parse(destination)
	if err != nil {
		return destination
	}
	return spec.Locator + "@" + dgst.String()
}

// streamBlobFromFetcher streams one blob from an OCI registry fetcher
// straight into a registry pusher, without ever touching local disk.
// Wrapped in a per-attempt context so a
// stalled source read (no bytes for dlStallTimeout) cancels this attempt
// instead of hanging forever — the caller (streamOne) is what actually
// retries a failed attempt from scratch via retryStream.
func streamBlobFromFetcher(ctx context.Context, fetcher remotes.Fetcher, pusher remotes.Pusher, desc ocispec.Descriptor, newBar func() *mpb.Bar) (alreadyExists bool, err error) {
	attemptCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	return pushStreamLazy(attemptCtx, pusher, desc, newBar, func() (io.ReadCloser, error) {
		rc, err := fetcher.Fetch(attemptCtx, desc)
		if err != nil {
			return nil, fmt.Errorf("fetch %s: %w", desc.Digest, err)
		}
		r := newStallReadCloser(rc, dlStallTimeout, cancel)
		if progress := newTransferProgress("Transferring "+shortDigest(desc.Digest), desc.Size); progress != nil {
			return &transferProgressReader{ReadCloser: r, progress: progress}, nil
		}
		return r, nil
	})
}
