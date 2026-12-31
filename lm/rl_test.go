// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestKLIdentical(t *testing.T) {
	pi := []float32{0.2, 0.3, 0.5}
	dst := make([]float32, len(pi))
	kl := klDlogits(pi, pi, dst, 1, 0, 0)
	if math.Abs(kl) > 1e-5 {
		t.Fatalf("kl %g", kl)
	}
	for i, v := range dst {
		if math.Abs(float64(v)) > 1e-4 {
			t.Fatalf("dlogits[%d]=%g", i, v)
		}
	}
}

func TestReinforceStep(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const vocab, dim, ctx, hidden = 5, 4, 3, 4
	m := newModel(vocab, dim, ctx, hidden, rng)
	for i := range m.B2 {
		m.B2[i] = -4
	}
	m.B2[1] = 4
	seq := make([]int, 30)
	for i := range seq {
		seq[i] = 1
	}
	c := &Corpus{Words: []string{"<unk>", "a", "b", "c", "d"}, Seq: seq, Train: len(seq)}
	ref := cloneModel(m)
	b2 := append([]float32(nil), m.B2...)
	refW := append([]float32(nil), ref.W1...)
	before := append([]float32(nil), m.W1...)
	tr := newTrainer(m, 1e-2, 2)
	reward, kl := tr.reinforce(ref, c.batch(4, ctx, rng), 0, 0, rng)
	if reward < 0 || reward > 1 || math.IsNaN(reward) || math.IsNaN(kl) {
		t.Fatalf("reward %g kl %g", reward, kl)
	}
	if reward < 0.5 {
		t.Fatalf("peaked policy reward %g", reward)
	}
	for i := range b2 {
		if m.B2[i] != b2[i] {
			t.Fatalf("B2[%d] moved", i)
		}
	}
	for i := range refW {
		if ref.W1[i] != refW[i] {
			t.Fatal("reference moved")
		}
	}
	moved := false
	for i := range before {
		if m.W1[i] != before[i] {
			moved = true
			break
		}
	}
	if !moved {
		t.Fatal("policy did not move")
	}
}
