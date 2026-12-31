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
	// klBeta pulls the policy toward the frozen starting weights.
	klBeta = 0.05
	// baselineDecay is the moving-average weight of the reward baseline.
	baselineDecay = 0.99
)

// policy is a next-word policy trained by REINFORCE.
// The reward is 1 when the sampled word is the word that follows in the book.
// The advantage is that reward minus a moving average. A KL penalty keeps the
// policy near the frozen copy of the starting weights.
type policy struct {
	tr       *trainer
	ref      *Model
	baseline float64
	beta     float32
}

func newPolicy(m *Model, lr float32, nWorker int) *policy {
	return &policy{
		tr:  newTrainer(m, lr, nWorker),
		ref: cloneModel(m),
		// Any constant baseline is unbiased. Starting at 1 gives a miss a
		// negative advantage before the average reward has moved.
		baseline: 1,
		beta:     klBeta,
	}
}

func (p *policy) step(batch []example, rng *rand.Rand) (reward, kl float64) {
	reward, kl = p.tr.reinforce(p.ref, batch, p.baseline, p.beta, rng)
	p.baseline = baselineDecay*p.baseline + (1-baselineDecay)*reward
	return reward, kl
}

func (tr *trainer) reinforce(ref *Model, batch []example, baseline float64, beta float32, rng *rand.Rand) (reward, kl float64) {
	if len(batch) == 0 {
		return 0, 0
	}
	for _, w := range tr.workers {
		w.zero()
		w.rng = rand.New(rand.NewSource(rng.Int63()))
	}
	var sumR, sumKL float64
	var mu sync.Mutex
	jobs := make(chan example)
	var wg sync.WaitGroup
	wg.Add(len(tr.workers))
	for _, w := range tr.workers {
		go func(w *worker) {
			defer wg.Done()
			var localR, localKL float64
			for ex := range jobs {
				r, k := reinforceOne(tr.m, ref, ex, w.sc, w.refSc, baseline, beta, w.rng, w.dEmb, w.dW1, w.dB1, w.dWp, w.dBp, w.dB2)
				localR += r
				localKL += k
			}
			mu.Lock()
			sumR += localR
			sumKL += localKL
			mu.Unlock()
		}(w)
	}
	for _, ex := range batch {
		jobs <- ex
	}
	close(jobs)
	wg.Wait()

	n := float64(len(batch))
	reward, kl = sumR/n, sumKL/n
	inv := float32(1 / n)
	for i := range tr.acc {
		clear(tr.acc[i])
		if tr.opt.scale[i] == 0 {
			continue
		}
		for _, w := range tr.workers {
			axpy(tr.acc[i], w.grads()[i], inv)
		}
	}
	if !finite(reward) || !finite(kl) || !clip(tr.acc, gradClip) {
		return reward, kl
	}
	tr.opt.step(tr.m.tensors(), tr.acc)
	return reward, kl
}

// reinforceOne samples one next word and accumulates the policy gradient.
// The returned KL is the divergence of the policy from the frozen reference
// before the update.
func reinforceOne(m, ref *Model, ex example, sc, refSc *scratch, baseline float64, beta float32, rng *rand.Rand, dEmb, dW1, dB1, dWp, dBp, dB2 []float32) (reward, kl float64) {
	m.gather(ex.ids, sc.A)
	m.forward(sc.A, sc)
	action := sample(sc.prob, rng)
	if action == ex.target {
		reward = 1
	}
	ref.gather(ex.ids, refSc.A)
	ref.forward(refSc.A, refSc)
	kl = klDlogits(sc.prob, refSc.prob, sc.dlogits, beta, float32(reward-baseline), action)
	m.backward(ex.ids, sc, dEmb, dW1, dB1, dWp, dBp, dB2)
	return reward, kl
}

// klDlogits writes the logit gradient of
//
//	advantage * (-log π(action)) + beta * KL(π || ref)
//
// and returns the KL.
func klDlogits(pi, ref, dst []float32, beta, advantage float32, action int) float64 {
	var kl float64
	for i := range pi {
		p := math.Max(float64(pi[i]), 1e-20)
		r := math.Max(float64(ref[i]), 1e-20)
		kl += float64(pi[i]) * (math.Log(p) - math.Log(r))
	}
	for i := range dst {
		p := math.Max(float64(pi[i]), 1e-20)
		r := math.Max(float64(ref[i]), 1e-20)
		klg := float64(pi[i]) * (math.Log(p) - math.Log(r) - kl)
		ce := float64(pi[i])
		if i == action {
			ce -= 1
		}
		dst[i] = advantage*float32(ce) + beta*float32(klg)
	}
	return kl
}
