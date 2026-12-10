// transfer_common.go — backend-agnostic helpers shared by both
// transfer_docker.go (!podman) and transfer_podman.go (podman).
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"

	digest "github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"github.com/vbauerster/mpb/v8/decor"
	"golang.org/x/sync/errgroup"
)

// transferOutcome is the `data` payload of llmman_transfer's response
// envelope (see ffi::TransferOutcome / cmd::transfer::run).
//
// Changed reports whether a transfer actually pushed anything new, or
// found the destination already up to date with the source and did
// nothing. Digest is the manifest digest now at the destination, which
// `--sign-key` signs — carried out of the transfer rather than
// re-resolved from the destination afterwards, so there is no window in
// which the tag could move between what was pushed and what gets signed.
//
// This used to be a bare "changed"/"unchanged" string; the JSON object
// is what made room for Digest.
type transferOutcome struct {
	Changed bool   `json:"changed"`
	Digest  string `json:"digest,omitempty"`
}

// transferResultJSON renders a completed transfer as that payload.
// Returns a plain string rather than the usual *C.char envelope so this
// file stays free of cgo and directly unit-testable; each backend's
// llmman_transfer wraps the result in okResp itself.
//
// A zero digest (an empty digest.Digest, which only arises if a backend
// ever returns success without one) marshals away entirely via omitempty
// rather than as the string "", so a caller sees "absent", not "empty".
func transferResultJSON(changed bool, pushed digest.Digest) string {
	out := transferOutcome{Changed: changed}
	if pushed != "" {
		out.Digest = pushed.String()
	}
	// Cannot fail: two scalar fields, no cycles, no unsupported types.
	data, _ := json.Marshal(out)
	return string(data)
}

// classifySource normalizes an `llmman transfer` source for the registry
// client and rejects anything Rust should already have routed elsewhere
// — see classify.go for why this is a tripwire rather than a decision,
// and in particular why it no longer probes /v2/. A HuggingFace source
// (src/hf/transfer.rs) and the ms:///ngc:///s3:///gs:///local-path
// sources (src/sources) both reach their destination without this shim
// doing the pull at all; only the registry→registry case gets here.
func classifySource(ref string) (normalized string, err error) {
	if r, ok := cutAnyPrefix(ref, "hf://", "huggingface://"); ok {
		if strings.Count(r, "/") < 2 {
			r = "hf.co/" + r
		}
		return r, errHFNotHandledHere(normalizeTag(r))
	}
	normalized = normalizeTag(ref)
	return normalized, notHandledHere(normalized)
}

func cutAnyPrefix(s string, prefixes ...string) (string, bool) {
	for _, p := range prefixes {
		if r, ok := strings.CutPrefix(s, p); ok {
			return r, true
		}
	}
	return s, false
}

func shortDigest(d digest.Digest) string {
	h := d.Hex()
	if len(h) > 12 {
		return h[:12]
	}
	return h
}

// defaultTransferStreams is how many blobs a push or transfer moves at once
// when LLMMAN_MAX_TRANSFER_STREAMS is unset.
const defaultTransferStreams = 8

// transferStreamsFrom parses LLMMAN_MAX_TRANSFER_STREAMS: unset, blank or
// invalid is the default, and 0 means one at a time.
func transferStreamsFrom(value string) int {
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || n < 0 {
		return defaultTransferStreams
	}
	return max(n, 1)
}

// maxTransferStreams is the bound on blobs in flight for one push or transfer.
func maxTransferStreams() int {
	return transferStreamsFrom(os.Getenv("LLMMAN_MAX_TRANSFER_STREAMS"))
}

// forEachBounded calls fn for every item, at most limit at once. The first
// error cancels the rest and is returned; a cancelled ctx is an error too.
func forEachBounded[T any](ctx context.Context, limit int, items []T, fn func(context.Context, T) error) error {
	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(max(limit, 1))
	for _, item := range items {
		if gctx.Err() != nil {
			break
		}
		g.Go(func() error {
			// gctx may have been cancelled while g.Go waited for a slot.
			if gctx.Err() != nil {
				return nil
			}
			return fn(gctx, item)
		})
	}
	if err := g.Wait(); err != nil {
		return err
	}
	return ctx.Err()
}

// distinctBlobs drops descriptors whose digest appeared earlier, keeping order.
func distinctBlobs(descs ...ocispec.Descriptor) []ocispec.Descriptor {
	seen := make(map[digest.Digest]bool, len(descs))
	out := make([]ocispec.Descriptor, 0, len(descs))
	for _, d := range descs {
		if seen[d.Digest] {
			continue
		}
		seen[d.Digest] = true
		out = append(out, d)
	}
	return out
}

// blobTally counts moved and already-present blobs for the final summary line.
type blobTally struct {
	mu                       sync.Mutex
	moved, present           int
	movedBytes, presentBytes int64
}

func (t *blobTally) add(size int64, alreadyThere bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if alreadyThere {
		t.present++
		t.presentBytes += size
	} else {
		t.moved++
		t.movedBytes += size
	}
}

// summary is "" when no blob was considered.
func (t *blobTally) summary(verb string) string {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.moved+t.present == 0 {
		return ""
	}
	size := func(n int64) string { return fmt.Sprintf("% .1f", decor.SizeB1024(n)) }
	return fmt.Sprintf("%s %d blobs (%s); %d already present or mounted (%s)",
		verb, t.moved, size(t.movedBytes), t.present, size(t.presentBytes))
}
