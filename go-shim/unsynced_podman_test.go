//go:build podman

package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/opencontainers/go-digest"
	"go.podman.io/image/v5/transports/alltransports"
	"go.podman.io/image/v5/types"
)

func unsyncedDest(t *testing.T) (types.ImageDestination, string, string) {
	t.Helper()
	layout := t.TempDir()
	scratch, err := os.MkdirTemp(layout, ".scratch-")
	if err != nil {
		t.Fatal(err)
	}
	ref, err := alltransports.ParseImageName("oci:" + scratch + ":" + scratchTag)
	if err != nil {
		t.Fatal(err)
	}
	shared := filepath.Join(layout, "blobs")
	dest, err := unsyncedBlobsRef{ImageReference: ref, dir: scratch}.NewImageDestination(context.Background(), &types.SystemContext{OCISharedBlobDirPath: shared})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dest.Close() })
	return dest, shared, scratch
}

func TestUnsyncedDestinationStoresABlobUnderItsDigest(t *testing.T) {
	data := strings.Repeat("model bytes ", 1000)
	want := digest.FromString(data)
	for name, in := range map[string]types.BlobInfo{
		"digest unknown": {Digest: "", Size: -1},
		"digest known":   {Digest: want, Size: int64(len(data))},
	} {
		dest, shared, scratch := unsyncedDest(t)
		got, err := dest.PutBlob(context.Background(), strings.NewReader(data), in, nil, false)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got.Digest != want || got.Size != int64(len(data)) {
			t.Errorf("%s: PutBlob = %+v, want %s/%d", name, got, want, len(data))
		}
		path := filepath.Join(shared, "sha256", want.Encoded())
		stored, err := os.ReadFile(path)
		if err != nil || string(stored) != data {
			t.Errorf("%s: blob at %s: %v", name, path, err)
		}
		info, _ := os.Stat(path)
		if info == nil {
			t.Fatalf("%s: no blob at %s", name, path)
		}
		if runtime.GOOS != "windows" && info.Mode().Perm() != 0o644 {
			t.Errorf("%s: blob mode = %v, want 0644", name, info.Mode())
		}
		if left, _ := filepath.Glob(filepath.Join(scratch, "oci-put-blob*")); len(left) != 0 {
			t.Errorf("%s: temporary files left behind: %v", name, left)
		}
		if !dest.HasThreadSafePutBlob() {
			t.Errorf("%s: blobs can no longer be put concurrently", name)
		}
	}
}

func TestUnsyncedDestinationLeavesNothingOfAShortOrBrokenBlob(t *testing.T) {
	dest, shared, scratch := unsyncedDest(t)
	data := "twelve bytes"
	_, err := dest.PutBlob(context.Background(), strings.NewReader(data), types.BlobInfo{Digest: digest.FromString(data), Size: 99}, nil, false)
	if err == nil || !strings.Contains(err.Error(), "size mismatch") {
		t.Fatalf("a short blob was accepted: %v", err)
	}
	if _, err := dest.PutBlob(context.Background(), failingReader{}, types.BlobInfo{Size: -1}, nil, false); err == nil {
		t.Fatal("a read error was swallowed")
	}
	if _, err := os.Stat(filepath.Join(shared, "sha256", digest.FromString(data).Encoded())); err == nil {
		t.Error("a blob of the wrong size was stored")
	}
	if left, _ := filepath.Glob(filepath.Join(scratch, "oci-put-blob*")); len(left) != 0 {
		t.Errorf("temporary files left behind: %v", left)
	}
}

type failingReader struct{}

func (failingReader) Read([]byte) (int, error) { return 0, os.ErrDeadlineExceeded }

func TestACopyThatCannotFindALocalFileIsNotRetried(t *testing.T) {
	missing := fmt.Errorf("manifest list: open /layout/blobs/sha256/x: %w", fs.ErrNotExist)
	if !copyErrorIsPermanent(fmt.Errorf("copy image: %w", missing)) {
		t.Error("a missing local file is retried")
	}
	if !copyErrorIsPermanent(stopRetry{errors.New("no room")}) {
		t.Error("a stopRetry error is retried")
	}
	if copyErrorIsPermanent(errors.New("read: connection reset by peer")) {
		t.Error("a network failure is not retried")
	}
}
