// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"simd"
)

func sqrt32(x float32) float32 { return float32(math.Sqrt(float64(x))) }
func tanh32(x float32) float32 { return float32(math.Tanh(float64(x))) }

func dot(x, y []float32) float32 {
	n := len(x)
	if len(y) < n {
		panic("dot length")
	}
	var a simd.Float32s
	w := a.Len()
	var i int
	for i = 0; i+w <= n; i += w {
		u := simd.LoadFloat32s(x[i : i+w])
		v := simd.LoadFloat32s(y[i : i+w])
		a = u.MulAdd(v, a)
	}
	if i < n {
		u, _ := simd.LoadFloat32sPart(x[i:])
		v, _ := simd.LoadFloat32sPart(y[i:])
		a = u.MulAdd(v, a)
	}
	return sum(a)
}

func sum(x simd.Float32s) float32 {
	var buf [16]float32
	n := x.Len()
	if n > len(buf) {
		panic("simd width")
	}
	x.Store(buf[:n])
	var r float32
	for i := 0; i < n; i++ {
		r += buf[i]
	}
	return r
}

// axpy adds a*x to y. A zero scale leaves y unchanged.
func axpy(y, x []float32, a float32) {
	n := len(x)
	if len(y) < n {
		panic("axpy length")
	}
	if a == 0 || n == 0 {
		return
	}
	var lane simd.Float32s
	w := lane.Len()
	scale := simd.BroadcastFloat32s(a)
	i := 0
	for ; i+w <= n; i += w {
		yv := simd.LoadFloat32s(y[i : i+w])
		xv := simd.LoadFloat32s(x[i : i+w])
		xv.MulAdd(scale, yv).Store(y[i : i+w])
	}
	if i < n {
		yv, _ := simd.LoadFloat32sPart(y[i:n])
		xv, _ := simd.LoadFloat32sPart(x[i:n])
		xv.MulAdd(scale, yv).StorePart(y[i:n])
	}
}

// scale multiplies every entry of x by a.
func scale(x []float32, a float32) {
	if a == 1 || len(x) == 0 {
		return
	}
	var lane simd.Float32s
	w := lane.Len()
	s := simd.BroadcastFloat32s(a)
	i := 0
	for ; i+w <= len(x); i += w {
		simd.LoadFloat32s(x[i : i+w]).Mul(s).Store(x[i : i+w])
	}
	for ; i < len(x); i++ {
		x[i] *= a
	}
}

// mul sets C = A @ B. A is [M, K], B is [K, N], C is [M, N], all row-major.
func mul(A []float32, M, K int, B []float32, N int, C []float32) {
	if len(A) < M*K || len(B) < K*N || len(C) < M*N {
		panic("mul length")
	}
	var lane simd.Float32s
	w := lane.Len()
	zero := simd.BroadcastFloat32s(0)
	for i := 0; i < M; i++ {
		ai := A[i*K : i*K+K]
		ci := C[i*N : i*N+N]
		j := 0
		for ; j+w <= N; j += w {
			zero.Store(ci[j : j+w])
		}
		for ; j < N; j++ {
			ci[j] = 0
		}
		for p := 0; p < K; p++ {
			ap := ai[p]
			bp := B[p*N : p*N+N]
			sc := simd.BroadcastFloat32s(ap)
			j = 0
			for ; j+w <= N; j += w {
				cv := simd.LoadFloat32s(ci[j : j+w])
				bv := simd.LoadFloat32s(bp[j : j+w])
				bv.MulAdd(sc, cv).Store(ci[j : j+w])
			}
			for ; j < N; j++ {
				ci[j] += ap * bp[j]
			}
		}
	}
}

// mulAT sets C = A^T @ B. A is [K, M], B is [K, N], C is [M, N].
func mulAT(A []float32, K, M int, B []float32, N int, C []float32) {
	if len(A) < K*M || len(B) < K*N || len(C) < M*N {
		panic("mulAT length")
	}
	var lane simd.Float32s
	w := lane.Len()
	zero := simd.BroadcastFloat32s(0)
	j := 0
	for ; j+w <= M*N; j += w {
		zero.Store(C[j : j+w])
	}
	for ; j < M*N; j++ {
		C[j] = 0
	}
	for k := 0; k < K; k++ {
		ak := A[k*M : k*M+M]
		bk := B[k*N : k*N+N]
		for m := 0; m < M; m++ {
			a := ak[m]
			if a == 0 {
				continue
			}
			axpy(C[m*N:m*N+N], bk, a)
		}
	}
}

// mulBT sets C = A @ B^T. A is [M, K], B is [N, K], C is [M, N].
func mulBT(A []float32, M, K int, B []float32, N int, C []float32) {
	if len(A) < M*K || len(B) < N*K || len(C) < M*N {
		panic("mulBT length")
	}
	for m := 0; m < M; m++ {
		am := A[m*K : m*K+K]
		cm := C[m*N : m*N+N]
		for n := 0; n < N; n++ {
			cm[n] = dot(am, B[n*K:n*K+K])
		}
	}
}

// mulVec sets y = A @ x. A is [M, K] row-major and x has length K.
func mulVec(A []float32, M, K int, x, y []float32) {
	if len(A) < M*K || len(x) < K || len(y) < M {
		panic("mulVec length")
	}
	for i := 0; i < M; i++ {
		y[i] = dot(A[i*K:i*K+K], x)
	}
}

func frobenius(x []float32) float32 {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	return float32(math.Sqrt(s))
}
