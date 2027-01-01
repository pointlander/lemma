// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"sort"
	"strconv"
	"strings"
)

// A set is a finite set of nonnegative integers, stored sorted.
// Addition is Minkowski addition, {a+b}. Multiplication is Minkowski
// multiplication, {a*b}.
type set []int64

func (s set) String() string {
	if len(s) == 0 {
		return "{}"
	}
	parts := make([]string, len(s))
	for i, v := range s {
		parts[i] = strconv.FormatInt(v, 10)
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func insert(s set, x int64) set {
	i := sort.Search(len(s), func(i int) bool { return s[i] >= x })
	if i < len(s) && s[i] == x {
		return s
	}
	s = append(s, 0)
	copy(s[i+1:], s[i:])
	s[i] = x
	return s
}

func withZero(x int64) set {
	return insert(insert(nil, 0), x)
}

func minkowskiAdd(a, b set) set {
	out := make(set, 0, len(a)*len(b))
	for _, x := range a {
		for _, y := range b {
			out = insert(out, x+y)
		}
	}
	return out
}

func minkowskiMul(a, b set) set {
	out := make(set, 0, len(a)*len(b))
	for _, x := range a {
		for _, y := range b {
			out = insert(out, x*y)
		}
	}
	return out
}

// matrixOf builds A. Column k of a row is the singleton of that measurement,
// in tenths of a centimeter. Singletons are closed under Minkowski sum and
// product, so G = A Aᵀ and GA stay matrices of singletons.
func matrixOf(flowers []flower) [][4]set {
	a := make([][4]set, len(flowers))
	for i, f := range flowers {
		for k, v := range f.tenths {
			a[i][k] = set{v}
		}
	}
	return a
}

// gramApply returns the rows of GA, with G = A Aᵀ. Sum and product are Minkowski.
func gramApply(a [][4]set) [][4]set {
	n := len(a)
	g := make([][]set, n)
	for i := range g {
		g[i] = make([]set, n)
	}
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			acc := minkowskiMul(a[i][0], a[j][0])
			for k := 1; k < 4; k++ {
				acc = minkowskiAdd(acc, minkowskiMul(a[i][k], a[j][k]))
			}
			g[i][j] = acc
			g[j][i] = acc
		}
	}
	out := make([][4]set, n)
	for i := 0; i < n; i++ {
		for c := 0; c < 4; c++ {
			acc := minkowskiMul(g[i][0], a[0][c])
			for j := 1; j < n; j++ {
				acc = minkowskiAdd(acc, minkowskiMul(g[i][j], a[j][c]))
			}
			out[i][c] = acc
		}
	}
	return out
}

// cosine is a million times one minus the cosine of two GA rows. A Gram
// multiply rescales rows, so the direction is what still separates them.
func cosine(a, b [4]set) int64 {
	var dot, na, nb float64
	for k := 0; k < 4; k++ {
		x := float64(a[k][0])
		y := float64(b[k][0])
		dot += x * y
		na += x * x
		nb += y * y
	}
	sim := dot / math.Sqrt(na*nb)
	if sim > 1 {
		sim = 1
	} else if sim < -1 {
		sim = -1
	}
	return int64(math.Round((1 - sim) * 1_000_000))
}

func cosineDistances(rows [][4]set) [][]int64 {
	n := len(rows)
	dist := make([][]int64, n)
	for i := range dist {
		dist[i] = make([]int64, n)
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			d := cosine(rows[i], rows[j])
			dist[i][j] = d
			dist[j][i] = d
		}
	}
	return dist
}

// wasserstein is a million times the 1-Wasserstein distance between the
// uniform measures on a and b. Ties smaller than the gap between distinct
// integer sets stay in order.
func wasserstein(a, b set) int64 {
	n, m := len(a), len(b)
	if n == 0 || m == 0 {
		return 0
	}
	pts := make([]int, 0, n+m+2)
	seen := make([]bool, n*m+1)
	add := func(t int) {
		if !seen[t] {
			seen[t] = true
			pts = append(pts, t)
		}
	}
	for i := 0; i <= n; i++ {
		add(i * m)
	}
	for j := 0; j <= m; j++ {
		add(j * n)
	}
	sort.Ints(pts)
	var num int64
	den := int64(n * m)
	for k := 0; k+1 < len(pts); k++ {
		left, right := pts[k], pts[k+1]
		ia := left / m
		ib := left / n
		diff := a[ia] - b[ib]
		if diff < 0 {
			diff = -diff
		}
		num += int64(right-left) * diff
	}
	return (num*1_000_000 + den/2) / den
}

func distances(embs []set) [][]int64 {
	n := len(embs)
	dist := make([][]int64, n)
	for i := range dist {
		dist[i] = make([]int64, n)
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			d := wasserstein(embs[i], embs[j])
			dist[i][j] = d
			dist[j][i] = d
		}
	}
	return dist
}

// kMedoids returns one index per cluster and the cluster of every row.
// The first medoid minimizes the total distance. Each later medoid maximizes
// the distance to the medoids already chosen. Swaps follow PAM while the
// total distance falls.
func kMedoids(dist [][]int64, k int) (medoids []int, assign []int, err error) {
	n := len(dist)
	if k < 1 || k > n {
		return nil, nil, errK(k, n)
	}
	medoids = make([]int, 0, k)
	best, bestI := int64(math.MaxInt64), 0
	for i := 0; i < n; i++ {
		var sum int64
		for j := 0; j < n; j++ {
			sum += dist[i][j]
		}
		if sum < best {
			best, bestI = sum, i
		}
	}
	medoids = append(medoids, bestI)
	for len(medoids) < k {
		used := make([]bool, n)
		for _, m := range medoids {
			used[m] = true
		}
		far, farI := int64(-1), 0
		for i := 0; i < n; i++ {
			if used[i] {
				continue
			}
			md := int64(math.MaxInt64)
			for _, m := range medoids {
				if dist[i][m] < md {
					md = dist[i][m]
				}
			}
			if md > far {
				far, farI = md, i
			}
		}
		medoids = append(medoids, farI)
	}
	for {
		cost := medoidCost(dist, medoids)
		bestDelta := int64(0)
		bi, bh := 0, 0
		used := make([]bool, n)
		for _, m := range medoids {
			used[m] = true
		}
		for mi := range medoids {
			for h := 0; h < n; h++ {
				if used[h] {
					continue
				}
				trial := append([]int(nil), medoids...)
				trial[mi] = h
				delta := medoidCost(dist, trial) - cost
				if delta < bestDelta {
					bestDelta = delta
					bi, bh = mi, h
				}
			}
		}
		if bestDelta >= 0 {
			break
		}
		medoids[bi] = bh
	}
	assign = make([]int, n)
	for i := 0; i < n; i++ {
		best, bestC := int64(math.MaxInt64), 0
		for c, m := range medoids {
			if dist[i][m] < best {
				best, bestC = dist[i][m], c
			}
		}
		assign[i] = bestC
	}
	return medoids, assign, nil
}

func medoidCost(dist [][]int64, medoids []int) int64 {
	var sum int64
	for i := range dist {
		best := int64(math.MaxInt64)
		for _, m := range medoids {
			if dist[i][m] < best {
				best = dist[i][m]
			}
		}
		sum += best
	}
	return sum
}
