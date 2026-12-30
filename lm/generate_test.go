// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestRolloutPicksHighest(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	m := newModel(6, 4, 3, 4, rng)
	c := corpusFromWords([]string{"<unk>", "a", "b", "c", "d", "e"})
	sc := newScratch(m)
	const n, k = 4, 6
	best := math.Inf(-1)
	want := ""
	rng = rand.New(rand.NewSource(2))
	for range k {
		text, lp := generate(m, c, "a b", n, 1, rng, sc)
		if lp > best {
			best = lp
			want = text
		}
	}
	rng = rand.New(rand.NewSource(2))
	got, lp := bestGenerate(m, c, "a b", n, k, 1, rng, sc)
	if got != want || lp != best {
		t.Fatalf("got %q logp %g, want %q logp %g", got, lp, want, best)
	}
	if math.IsNaN(lp) || math.IsInf(lp, 0) {
		t.Fatalf("logp %g", lp)
	}
}
