// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"testing"
)

func TestMul(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	m, k, n := 5, 7, 3
	a := randMat(rng, m*k)
	b := randMat(rng, k*n)
	got := make([]float32, m*n)
	mul(a, m, k, b, n, got)
	want := naiveMul(a, m, k, b, n)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4 {
			t.Fatalf("C[%d]=%g want %g", i, got[i], want[i])
		}
	}
}

func TestGramRankOne(t *testing.T) {
	ctx, dim := 4, 4
	A := make([]float32, ctx*dim)
	for i := 0; i < ctx; i++ {
		A[i*dim] = 1
	}
	gs := newGram(ctx, dim)
	gramForward(A, &gs)
	// Every row is the same vector v, so G^4 v is sqrt(ctx) v after rescaling.
	gain := float32(math.Sqrt(float64(ctx)))
	for i := range A {
		if math.Abs(float64(gs.Y[i]-gain*A[i])) > 1e-4 {
			t.Fatalf("Y[%d]=%g want %g", i, gs.Y[i], gain*A[i])
		}
	}
}

func TestGramGrad(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	ctx, dim := 3, 2
	A := randMat(rng, ctx*dim)
	gs := newGram(ctx, dim)
	loss := func(X []float32) float32 {
		gramForward(X, &gs)
		var s float32
		for _, v := range gs.Y {
			s += v
		}
		return s
	}
	base := loss(A)
	for i := range gs.dY {
		gs.dY[i] = 1
	}
	gramBackward(A, &gs)
	eps := float32(1e-3)
	for i := range A {
		A[i] += eps
		num := (loss(A) - base) / eps
		A[i] -= eps
		if math.Abs(float64(num-gs.dA[i])) > 2e-2 {
			t.Fatalf("dA[%d] numeric %g analytic %g", i, num, gs.dA[i])
		}
	}
}

func TestModelGrad(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	m := newModel(5, 3, 4, 3, rng)
	sc := newScratch(m)
	ids := []int{1, 2, 3, 1}
	target := 4
	dEmb := make([]float32, len(m.Emb))
	dW1 := make([]float32, len(m.W1))
	dB1 := make([]float32, len(m.B1))
	dW2 := make([]float32, len(m.W2))
	dB2 := make([]float32, len(m.B2))
	loss0 := m.lossGrad(ids, target, sc, dEmb, dW1, dB1, dW2, dB2)
	eps := float32(1e-3)
	check := func(name string, p, g []float32, idx int) {
		t.Helper()
		p[idx] += eps
		lp := m.nll(ids, target, sc)
		p[idx] -= eps
		num := (lp - loss0) / eps
		if math.Abs(float64(num-g[idx])) > 5e-2 {
			t.Fatalf("%s[%d] numeric %g analytic %g", name, idx, num, g[idx])
		}
	}
	check("emb", m.Emb, dEmb, ids[0]*m.Dim+1)
	check("w1", m.W1, dW1, 7)
	check("w2", m.W2, dW2, target*m.Hidden+1)
	check("b1", m.B1, dB1, 2)
}

func TestTrainerStep(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	const vocab, dim, ctx, hidden = 5, 4, 3, 4
	m := newModel(vocab, dim, ctx, hidden, rng)
	seq := make([]int, 40)
	for i := range seq {
		seq[i] = 1 + rng.Intn(vocab-1)
	}
	c := &Corpus{Words: make([]string, vocab), Seq: seq, Train: 30}
	tr := newTrainer(m, 1e-2, 2)
	loss1 := tr.step(c.batch(4, ctx, rng))
	loss2 := tr.step(c.batch(4, ctx, rng))
	if !finite(float64(loss1)) || !finite(float64(loss2)) {
		t.Fatalf("loss %g %g", loss1, loss2)
	}
}

func randMat(rng *rand.Rand, n int) []float32 {
	a := make([]float32, n)
	for i := range a {
		a[i] = float32(rng.NormFloat64())
	}
	return a
}

func naiveMul(a []float32, m, k int, b []float32, n int) []float32 {
	c := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for p := 0; p < k; p++ {
			ap := a[i*k+p]
			for j := 0; j < n; j++ {
				c[i*n+j] += ap * b[p*n+j]
			}
		}
	}
	return c
}
