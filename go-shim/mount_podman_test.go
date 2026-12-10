//go:build podman

package main

import (
	"testing"

	"go.podman.io/image/v5/transports/alltransports"
	"go.podman.io/image/v5/types"
)

func TestMountSeedForOnlyWithinOneRegistry(t *testing.T) {
	ref := func(s string) types.ImageReference {
		t.Helper()
		r, err := alltransports.ParseImageName("docker://" + s)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	cases := []struct {
		name, src, dst string
		seeded         bool
	}{
		{"two repositories of one registry", "reg.example:5000/lib/src:v1", "reg.example:5000/me/dst:v1", true},
		{"the same repository", "reg.example:5000/lib/src:v1", "reg.example:5000/lib/src:v2", false},
		{"two registries", "reg.example:5000/lib/src:v1", "other.example:5000/lib/src:v1", false},
		{"two ports of one host", "reg.example:5000/lib/src:v1", "reg.example:5001/me/dst:v1", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dst := ref(c.dst)
			_, got := mountSeedFor(ref(c.src), dst).(mountSeedRef)
			if got != c.seeded {
				t.Fatalf("seeded = %t, want %t", got, c.seeded)
			}
		})
	}
	seeded := mountSeedFor(ref(cases[0].src), ref(cases[0].dst)).(mountSeedRef)
	if seeded.scope.Opaque != "reg.example:5000" || seeded.location.Opaque != "reg.example:5000/lib/src" {
		t.Fatalf("scope %q, location %q; want the registry and the source repository without its tag", seeded.scope.Opaque, seeded.location.Opaque)
	}
}
