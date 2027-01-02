package main

import (
	"encoding/json"
	"testing"
)

// Skipped bytes are part of completed (the bar still fills for a cached
// layer) and tracked apart so the client can leave their jump out of its
// speed and time-left estimate.
func TestProgressTracksSkippedBytesApartFromCompleted(t *testing.T) {
	const key = "test::progress_skipped"
	t.Cleanup(func() { progressDone(key) })
	progressReset(key, "pulling")
	progressAddTotal(key, 1000)
	progressAddCompleted(key, 200)
	progressAddSkipped(key, 150)

	snap := currentProgress(key)
	if snap.Skipped != 150 {
		t.Fatalf("skipped = %d, want 150", snap.Skipped)
	}
	if snap.Total != 1000 || snap.Completed != 200 {
		t.Fatalf("total/completed changed by skipped: %+v", snap)
	}
	data, err := json.Marshal(snap)
	if err != nil {
		t.Fatal(err)
	}
	var wire map[string]any
	if err := json.Unmarshal(data, &wire); err != nil {
		t.Fatal(err)
	}
	if skipped, ok := wire["skipped"].(float64); !ok || skipped != 150 {
		t.Fatalf("JSON skipped = %v, want 150 (%s)", wire["skipped"], data)
	}

	// A failed attempt rolls its skipped bytes back with its completed
	// and total bytes, so a retry does not leave a stale skip behind.
	progressRollback(key, 200, 1000, 150)
	if got := currentProgress(key); got != (progressSnapshot{Status: "pulling"}) {
		t.Fatalf("after rollback = %+v, want only the status left", got)
	}
}

func TestProgressSkippedIgnoresEmptyKeysAndNonPositiveDeltas(t *testing.T) {
	const key = "test::progress_skipped_noop"
	t.Cleanup(func() { progressDone(key) })
	progressReset(key, "pulling")
	progressAddSkipped("", 10)
	progressAddSkipped(key, 0)
	progressAddSkipped(key, -5)
	if got := currentProgress(key); got.Skipped != 0 || got.Total != 0 || got.Completed != 0 {
		t.Fatalf("snapshot = %+v, want zero counts", got)
	}
	if got := currentProgress("test::progress_never_tracked"); got != (progressSnapshot{}) {
		t.Fatalf("untracked snapshot = %+v, want zero value", got)
	}
}
