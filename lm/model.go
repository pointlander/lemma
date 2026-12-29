// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
)

// Model is a next-word predictor.
//
// Rows of a context are 64-wide gaussian word vectors. gramForward mixes
// them, and one tanh feedforward layer reads the flattened product. A linear
// map turns the hidden state into next-word logits.
type Model struct {
	Vocab  int
	Dim    int
	Ctx    int
	Hidden int
	In     int
	Emb    []float32
	W1     []float32
	B1     []float32
	W2     []float32
	B2     []float32
}

func newModel(vocab, dim, ctx, hidden int, rng *rand.Rand) *Model {
	if vocab < 1 || dim < 1 || ctx < 1 || hidden < 1 {
		panic("model size")
	}
	in := ctx * dim
	m := &Model{
		Vocab: vocab, Dim: dim, Ctx: ctx, Hidden: hidden, In: in,
		Emb: make([]float32, vocab*dim),
		W1:  make([]float32, hidden*in),
		B1:  make([]float32, hidden),
		W2:  make([]float32, vocab*hidden),
		B2:  make([]float32, vocab),
	}
	stdEmb := 1 / math.Sqrt(float64(dim))
	for i := range m.Emb {
		m.Emb[i] = float32(rng.NormFloat64() * stdEmb)
	}
	std1 := math.Sqrt(1 / float64(in))
	for i := range m.W1 {
		m.W1[i] = float32(rng.NormFloat64() * std1)
	}
	std2 := 0.02
	for i := range m.W2 {
		m.W2[i] = float32(rng.NormFloat64() * std2)
	}
	return m
}

func (m *Model) parameters() int {
	return len(m.Emb) + len(m.W1) + len(m.B1) + len(m.W2) + len(m.B2)
}

func (m *Model) tensors() [][]float32 {
	return [][]float32{m.Emb, m.W1, m.B1, m.W2, m.B2}
}

// scratch is the working memory for one window.
type scratch struct {
	A []float32
	gramState
	hpre, h   []float32
	dh, dhpre []float32
	logits    []float32
	prob      []float32
	dlogits   []float32
}

func newScratch(m *Model) *scratch {
	return &scratch{
		A:         make([]float32, m.Ctx*m.Dim),
		gramState: newGram(m.Ctx, m.Dim),
		hpre:      make([]float32, m.Hidden),
		h:         make([]float32, m.Hidden),
		dh:        make([]float32, m.Hidden),
		dhpre:     make([]float32, m.Hidden),
		logits:    make([]float32, m.Vocab),
		prob:      make([]float32, m.Vocab),
		dlogits:   make([]float32, m.Vocab),
	}
}

// gather writes one row per context id into A. A negative id is a zero row,
// used when a prompt is shorter than the window.
func (m *Model) gather(ids []int, A []float32) {
	if len(ids) != m.Ctx {
		panic("context length")
	}
	dim := m.Dim
	for i, id := range ids {
		row := A[i*dim : (i+1)*dim]
		if id < 0 {
			clear(row)
			continue
		}
		if id >= m.Vocab {
			panic("word id")
		}
		copy(row, m.Emb[id*dim:(id+1)*dim])
	}
}

func (m *Model) forward(A []float32, sc *scratch) {
	gramForward(A, &sc.gramState)
	mulVec(m.W1, m.Hidden, m.In, sc.Y, sc.hpre)
	for i := range sc.hpre {
		sc.hpre[i] += m.B1[i]
		sc.h[i] = tanh32(sc.hpre[i])
	}
	mulVec(m.W2, m.Vocab, m.Hidden, sc.h, sc.logits)
	for i := range sc.logits {
		sc.logits[i] += m.B2[i]
	}
	softmax(sc.logits, sc.prob)
}

// nll is the cross-entropy of the current probabilities at target.
func nllAt(prob []float32, target int) float32 {
	p := float64(prob[target])
	if p < 1e-20 {
		return 46
	}
	return float32(-math.Log(p))
}

func softmax(logits, prob []float32) {
	max := logits[0]
	for _, v := range logits[1:] {
		if v > max {
			max = v
		}
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v - max))
	}
	inv := 1 / sum
	for i, v := range logits {
		prob[i] = float32(math.Exp(float64(v-max)) * inv)
	}
}

// lossGrad runs one window and adds parameter gradients. Grad buffers are not cleared.
func (m *Model) lossGrad(ids []int, target int, sc *scratch, dEmb, dW1, dB1, dW2, dB2 []float32) float32 {
	m.gather(ids, sc.A)
	m.forward(sc.A, sc)
	nll := nllAt(sc.prob, target)
	for i := range sc.dlogits {
		sc.dlogits[i] = sc.prob[i]
	}
	sc.dlogits[target] -= 1

	for i := 0; i < m.Vocab; i++ {
		gi := sc.dlogits[i]
		dB2[i] += gi
		if gi != 0 {
			axpy(dW2[i*m.Hidden:(i+1)*m.Hidden], sc.h, gi)
		}
	}
	mulAT(m.W2, m.Vocab, m.Hidden, sc.dlogits, 1, sc.dh)
	for i := range sc.dh {
		h := sc.h[i]
		sc.dhpre[i] = sc.dh[i] * (1 - h*h)
		dB1[i] += sc.dhpre[i]
		axpy(dW1[i*m.In:(i+1)*m.In], sc.Y, sc.dhpre[i])
	}
	mulAT(m.W1, m.Hidden, m.In, sc.dhpre, 1, sc.dY)
	gramBackward(sc.A, &sc.gramState)

	dim := m.Dim
	for i, id := range ids {
		if id < 0 {
			continue
		}
		axpy(dEmb[id*dim:(id+1)*dim], sc.dA[i*dim:(i+1)*dim], 1)
	}
	return nll
}

// nll scores one window without writing gradients.
func (m *Model) nll(ids []int, target int, sc *scratch) float32 {
	m.gather(ids, sc.A)
	m.forward(sc.A, sc)
	return nllAt(sc.prob, target)
}
