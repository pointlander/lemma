// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"math/rand"
	"sync"
)

const (
	gradClip = 1
	// embStep is the word-vector Adam step as a fraction of the main step.
	// The unigram bias is frozen, so its scale is 0.
	embStep = 0.1
)

type adam struct {
	lr, b1, b2, eps float32
	scale           []float32
	t               int
	m, v            [][]float32
}

func newAdam(params [][]float32, lr float32, scales []float32) *adam {
	if len(scales) != len(params) {
		panic("adam scales")
	}
	a := &adam{
		lr: lr, b1: 0.9, b2: 0.999, eps: 1e-8,
		scale: scales,
		m:     make([][]float32, len(params)),
		v:     make([][]float32, len(params)),
	}
	for i, p := range params {
		a.m[i] = make([]float32, len(p))
		a.v[i] = make([]float32, len(p))
	}
	return a
}

func (a *adam) step(params, grads [][]float32) {
	a.t++
	bc1 := float32(1 - math.Pow(float64(a.b1), float64(a.t)))
	bc2 := float32(1 - math.Pow(float64(a.b2), float64(a.t)))
	for k, p := range params {
		if a.scale[k] == 0 {
			continue
		}
		m, v, g := a.m[k], a.v[k], grads[k]
		step := a.lr * a.scale[k]
		for i := range p {
			gi := g[i]
			m[i] = a.b1*m[i] + (1-a.b1)*gi
			v[i] = a.b2*v[i] + (1-a.b2)*gi*gi
			mh := m[i] / bc1
			vh := v[i] / bc2
			p[i] -= step * mh / (sqrt32(vh) + a.eps)
		}
	}
}

type worker struct {
	sc, refSc *scratch
	rng       *rand.Rand
	dEmb      []float32
	dW1       []float32
	dB1       []float32
	dWp       []float32
	dBp       []float32
	dB2       []float32
}

func newWorker(m *Model) *worker {
	return &worker{
		sc:    newScratch(m),
		refSc: newScratch(m),
		dEmb:  make([]float32, len(m.Emb)),
		dW1:   make([]float32, len(m.W1)),
		dB1:   make([]float32, len(m.B1)),
		dWp:   make([]float32, len(m.Wp)),
		dBp:   make([]float32, len(m.Bp)),
		dB2:   make([]float32, len(m.B2)),
	}
}

func (w *worker) zero() {
	clear(w.dEmb)
	clear(w.dW1)
	clear(w.dB1)
	clear(w.dWp)
	clear(w.dBp)
	clear(w.dB2)
}

func (w *worker) grads() [][]float32 {
	return [][]float32{w.dEmb, w.dW1, w.dB1, w.dWp, w.dBp, w.dB2}
}

// trainer applies Adam to mean gradients of a batch.
type trainer struct {
	m       *Model
	opt     *adam
	workers []*worker
	acc     [][]float32
}

func newTrainer(m *Model, lr float32, nWorker int) *trainer {
	if nWorker < 1 {
		nWorker = 1
	}
	ws := make([]*worker, nWorker)
	for i := range ws {
		ws[i] = newWorker(m)
	}
	params := m.tensors()
	acc := make([][]float32, len(params))
	for i, p := range params {
		acc[i] = make([]float32, len(p))
	}
	// Emb, W1, B1, Wp, Bp, B2. The unigram bias does not take a step.
	scales := []float32{embStep, 1, 1, 1, 1, 0}
	return &trainer{m: m, opt: newAdam(params, lr, scales), workers: ws, acc: acc}
}

func (tr *trainer) step(batch []example) float32 {
	if len(batch) == 0 {
		return 0
	}
	for _, w := range tr.workers {
		w.zero()
	}
	var loss float64
	var mu sync.Mutex
	jobs := make(chan example)
	var wg sync.WaitGroup
	wg.Add(len(tr.workers))
	for _, w := range tr.workers {
		go func(w *worker) {
			defer wg.Done()
			var local float64
			for ex := range jobs {
				local += float64(tr.m.lossGrad(ex.ids, ex.target, w.sc, w.dEmb, w.dW1, w.dB1, w.dWp, w.dBp, w.dB2))
			}
			mu.Lock()
			loss += local
			mu.Unlock()
		}(w)
	}
	for _, ex := range batch {
		jobs <- ex
	}
	close(jobs)
	wg.Wait()

	inv := float32(1 / float64(len(batch)))
	for i := range tr.acc {
		clear(tr.acc[i])
		if tr.opt.scale[i] == 0 {
			continue
		}
		for _, w := range tr.workers {
			axpy(tr.acc[i], w.grads()[i], inv)
		}
	}
	if !finite(loss) || !clip(tr.acc, gradClip) {
		return float32(loss / float64(len(batch)))
	}
	tr.opt.step(tr.m.tensors(), tr.acc)
	return float32(loss / float64(len(batch)))
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// clip scales grads so their Euclidean norm is at most max.
// It returns false when the norm is not finite, and leaves the grads unchanged.
func clip(grads [][]float32, max float32) bool {
	var ss float64
	for _, g := range grads {
		for _, v := range g {
			ss += float64(v) * float64(v)
		}
	}
	if !finite(ss) {
		return false
	}
	n := math.Sqrt(ss)
	if n <= float64(max) || n == 0 {
		return true
	}
	s := float32(float64(max) / n)
	for _, g := range grads {
		scale(g, s)
	}
	return true
}

func meanNLL(m *Model, exs []example, sc *scratch) float64 {
	if len(exs) == 0 {
		return 0
	}
	var s float64
	for _, ex := range exs {
		s += float64(m.nll(ex.ids, ex.target, sc))
	}
	return s / float64(len(exs))
}
