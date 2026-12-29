// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestWeightsRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	m := newModel(4, 3, 2, 3, rng)
	m.setUnigramBias(&Corpus{Words: []string{"<unk>", "a", "b", "c"}, Seq: []int{1, 1, 2}, Train: 3})
	words := []string{"<unk>", "a", "b", "c"}
	path := filepath.Join(t.TempDir(), "weights.bin")
	if err := saveWeights(path, m, words); err != nil {
		t.Fatal(err)
	}
	got, gotWords, err := loadWeights(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotWords) != len(words) {
		t.Fatalf("words %v", gotWords)
	}
	for i := range words {
		if gotWords[i] != words[i] {
			t.Fatalf("word %d %q", i, gotWords[i])
		}
	}
	if got.Vocab != m.Vocab || got.Dim != m.Dim || got.Ctx != m.Ctx || got.Hidden != m.Hidden {
		t.Fatalf("shape %d %d %d %d", got.Vocab, got.Dim, got.Ctx, got.Hidden)
	}
	for i, want := range m.tensors() {
		have := got.tensors()[i]
		if len(have) != len(want) {
			t.Fatalf("tensor %d len %d", i, len(have))
		}
		for j := range want {
			if have[j] != want[j] || math.IsNaN(float64(have[j])) {
				t.Fatalf("tensor %d [%d] = %g want %g", i, j, have[j], want[j])
			}
		}
	}
}

func TestWeightsBadMagic(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights.bin")
	if err := os.WriteFile(path, []byte("not-a-model"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadWeights(path); err == nil {
		t.Fatal("expected an error")
	}
}
