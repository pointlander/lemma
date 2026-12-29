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
	// Every row is the unit vector v, so N = A. After rescaling,
	// G2 N = sqrt(ctx) v, and the residual makes Y = (1+sqrt(ctx)) v.
	gain := 1 + float32(math.Sqrt(float64(ctx)))
	for i := range A {
		if math.Abs(float64(gs.Y[i]-gain*A[i])) > 1e-4 {
			t.Fatalf("Y[%d]=%g want %g", i, gs.Y[i], gain*A[i])
		}
	}
	for i := 0; i < ctx; i++ {
		A[i*dim] = 2
	}
	gramForward(A, &gs)
	// Length 2. The mix is sqrt(ctx) in the unit direction, added to v.
	want := float32(2 + math.Sqrt(float64(ctx)))
	for i := 0; i < ctx; i++ {
		if math.Abs(float64(gs.Y[i*dim]-want)) > 1e-4 {
			t.Fatalf("Y[%d]=%g want %g", i*dim, gs.Y[i*dim], want)
		}
		for j := 1; j < dim; j++ {
			if gs.Y[i*dim+j] != 0 {
				t.Fatalf("Y[%d]=%g", i*dim+j, gs.Y[i*dim+j])
			}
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
	for i := range m.Wp {
		m.Wp[i] = 0.1
	}
	sc := newScratch(m)
	ids := []int{1, 2, 3, 1}
	target := 4
	dEmb := make([]float32, len(m.Emb))
	dW1 := make([]float32, len(m.W1))
	dB1 := make([]float32, len(m.B1))
	dWp := make([]float32, len(m.Wp))
	dBp := make([]float32, len(m.Bp))
	dB2 := make([]float32, len(m.B2))
	loss0 := m.lossGrad(ids, target, sc, dEmb, dW1, dB1, dWp, dBp, dB2)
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
	check("wp", m.Wp, dWp, 1)
	check("b2", m.B2, dB2, target)
}

func TestProjectionReachesW1(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	m := newModel(5, 3, 4, 3, rng)
	sc := newScratch(m)
	dEmb := make([]float32, len(m.Emb))
	dW1 := make([]float32, len(m.W1))
	dB1 := make([]float32, len(m.B1))
	dWp := make([]float32, len(m.Wp))
	dBp := make([]float32, len(m.Bp))
	dB2 := make([]float32, len(m.B2))
	m.lossGrad([]int{1, 2, 3, 1}, 4, sc, dEmb, dW1, dB1, dWp, dBp, dB2)
	var sum float64
	for _, g := range dW1 {
		sum += float64(g) * float64(g)
	}
	if sum == 0 {
		t.Fatal("W1 gradient is zero")
	}
}

func TestUnigramBias(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	const vocab, dim, ctx, hidden = 4, 3, 2, 3
	m := newModel(vocab, dim, ctx, hidden, rng)
	// The identity is the bias alone. newModel draws a small Wp.
	clear(m.Wp)
	seq := []int{1, 1, 1, 2, 2, 3}
	c := &Corpus{Words: []string{"<unk>", "a", "b", "c"}, Seq: seq, Train: len(seq)}
	m.setUnigramBias(c)
	got := m.nll([]int{1, 2}, 1, newScratch(m))
	want := float32(-math.Log(4.0 / 10.0))
	if math.Abs(float64(got-want)) > 1e-4 {
		t.Fatalf("nll %g want %g", got, want)
	}
}

func TestBiasStaysPut(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const vocab, dim, ctx, hidden = 5, 4, 3, 4
	m := newModel(vocab, dim, ctx, hidden, rng)
	seq := make([]int, 40)
	for i := range seq {
		seq[i] = 1 + rng.Intn(vocab-1)
	}
	c := &Corpus{Words: []string{"<unk>", "a", "b", "c", "d"}, Seq: seq, Train: 30}
	m.setUnigramBias(c)
	b2 := append([]float32(nil), m.B2...)
	emb := append([]float32(nil), m.Emb...)
	w1 := append([]float32(nil), m.W1...)
	tr := newTrainer(m, 1e-2, 1)
	tr.step(c.batch(4, ctx, rng))
	for i := range b2 {
		if m.B2[i] != b2[i] {
			t.Fatalf("B2[%d] = %g, was %g", i, m.B2[i], b2[i])
		}
	}
	moved := false
	for i := range emb {
		if m.Emb[i] != emb[i] {
			moved = true
			break
		}
	}
	for i := range w1 {
		if m.W1[i] != w1[i] {
			moved = true
			break
		}
	}
	if !moved {
		t.Fatal("no parameter moved")
	}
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
