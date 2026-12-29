// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "math"

// gramState holds one window's Gram square.
//
// A is the context matrix, one word vector per row. N is A with each row
// divided by its length, so the Gram is a matrix of cosines. The forward
// pass computes
//
//	G = N Nᵀ
//	G2 = G G
//	Y = A + G2 N
//
// and rescales G and G2 so each has Frobenius norm sqrt(ctx). The positive
// scales keep the products inside float32. The residual A leaves each word,
// at its own length, in its own row.
type gramState struct {
	ctx, dim int
	scale    float32
	sG, s2   float32
	scales   []float32
	G, G2    []float32
	N        []float32
	Y        []float32
	dY, dA   []float32
	dN       []float32
	T        []float32
	dG, dG2  []float32
	tmp      []float32
}

func newGram(ctx, dim int) gramState {
	if ctx < 1 || dim < 1 {
		panic("gram size")
	}
	n := ctx * ctx
	a := func(k int) []float32 { return make([]float32, k) }
	return gramState{
		ctx: ctx, dim: dim,
		scale:  float32(math.Sqrt(float64(ctx))),
		scales: a(ctx),
		G:      a(n), G2: a(n),
		N: a(ctx * dim),
		Y: a(ctx * dim), dY: a(ctx * dim), dA: a(ctx * dim), dN: a(ctx * dim), tmp: a(ctx * dim),
		T: a(n), dG: a(n), dG2: a(n),
	}
}

const minScale = 1e-8

// normalize rescales x to Frobenius norm gs.scale and returns the norm it had.
// A vanishing matrix is cleared and reported as scale 0.
func (gs *gramState) normalize(x []float32) float32 {
	s := frobenius(x)
	if !(s >= minScale) {
		clear(x)
		return 0
	}
	scale(x, gs.scale/s)
	return s
}

// rowNormalize writes each row of A divided by its length into N.
// A vanishing row is cleared and its scale is 0.
func (gs *gramState) rowNormalize(A []float32) {
	ctx, dim := gs.ctx, gs.dim
	for i := 0; i < ctx; i++ {
		row := A[i*dim : (i+1)*dim]
		var ss float64
		for _, v := range row {
			ss += float64(v) * float64(v)
		}
		s := math.Sqrt(ss)
		dst := gs.N[i*dim : (i+1)*dim]
		if !(s >= minScale) {
			clear(dst)
			gs.scales[i] = 0
			continue
		}
		gs.scales[i] = float32(s)
		inv := float32(1 / s)
		for j, v := range row {
			dst[j] = v * inv
		}
	}
}

// gramForward writes Y = A + G2 N into gs.Y.
// A is [ctx, dim] row-major and is not modified.
func gramForward(A []float32, gs *gramState) {
	ctx, dim := gs.ctx, gs.dim
	if len(A) < ctx*dim {
		panic("gram A")
	}
	gs.rowNormalize(A)
	mulBT(gs.N, ctx, dim, gs.N, ctx, gs.G)
	gs.sG = gs.normalize(gs.G)
	mul(gs.G, ctx, ctx, gs.G, ctx, gs.G2)
	gs.s2 = gs.normalize(gs.G2)
	mul(gs.G2, ctx, ctx, gs.N, dim, gs.Y)
	for i := range gs.Y {
		gs.Y[i] += A[i]
	}
}

// gramBackward writes dA for the loss derivative dY.
// A is the same matrix passed to gramForward.
func gramBackward(A []float32, gs *gramState) {
	ctx, dim := gs.ctx, gs.dim
	copy(gs.dA, gs.dY)
	if gs.s2 == 0 || gs.sG == 0 {
		return
	}
	// The added term is G2 N, and G2 is symmetric.
	mulBT(gs.dY, ctx, dim, gs.N, ctx, gs.dG2)
	mul(gs.G2, ctx, ctx, gs.dY, dim, gs.dN)
	normBackward(gs.dG2, gs.G2, gs.s2, gs.scale, gs.T)

	// G2 raw = G G.
	mul(gs.T, ctx, ctx, gs.G, ctx, gs.dG)
	mul(gs.G, ctx, ctx, gs.T, ctx, gs.dG2)
	axpy(gs.dG, gs.dG2, 1)
	normBackward(gs.dG, gs.G, gs.sG, gs.scale, gs.T)

	// G raw = N Nᵀ, so dN += dG N + dGᵀ N.
	mul(gs.T, ctx, ctx, gs.N, dim, gs.tmp)
	axpy(gs.dN, gs.tmp, 1)
	mulAT(gs.T, ctx, ctx, gs.N, dim, gs.tmp)
	axpy(gs.dN, gs.tmp, 1)
	gs.rowNormBackward()
}

// rowNormBackward adds the derivative of N = row-normalized A into dA.
func (gs *gramState) rowNormBackward() {
	ctx, dim := gs.ctx, gs.dim
	for i := 0; i < ctx; i++ {
		s := float64(gs.scales[i])
		if s == 0 {
			continue
		}
		n := gs.N[i*dim : (i+1)*dim]
		g := gs.dN[i*dim : (i+1)*dim]
		var dot float64
		for j := 0; j < dim; j++ {
			dot += float64(n[j]) * float64(g[j])
		}
		inv := 1 / s
		dst := gs.dA[i*dim : (i+1)*dim]
		for j := 0; j < dim; j++ {
			dst[j] += float32((float64(g[j]) - float64(n[j])*dot) * inv)
		}
	}
}

// normBackward writes the derivative of M given the derivative of M retargeted
// to Frobenius norm target. s is the norm M had before that rescaling, and
// hat is the rescaled matrix.
func normBackward(dHat, hat []float32, s, target float32, dRaw []float32) {
	var dot float64
	for i := range hat {
		dot += float64(hat[i]) * float64(dHat[i])
	}
	factor := float32(float64(target) / float64(s))
	sub := float32(dot / (float64(target) * float64(target)))
	for i := range dRaw {
		dRaw[i] = factor * (dHat[i] - hat[i]*sub)
	}
}
