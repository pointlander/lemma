// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bufio"
	"fmt"
	"io"
	"strings"
)

// A set is a finite set of nonnegative rationals, stored sorted and reduced.
// Addition of two sets is Minkowski addition, {a+b}. Multiplication is
// Minkowski multiplication, {a*b}. The Gram matrix G = A Aᵀ sums those
// products down each pair of rows. The principal eigenvector is the normalized
// orbit of the all-ones vector of sets under multiplication by G.

type num struct {
	n int64
	d int64
}

func newNum(n, d int64) num {
	if d < 0 {
		n, d = -n, -d
	}
	g := gcd(abs(n), d)
	return num{n / g, d / g}
}

func abs(n int64) int64 {
	if n < 0 {
		return -n
	}
	return n
}

func gcd(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	if a == 0 {
		return 1
	}
	return a
}

func (x num) add(y num) num {
	return newNum(x.n*y.d+y.n*x.d, x.d*y.d)
}

func (x num) mul(y num) num {
	return newNum(x.n*y.n, x.d*y.d)
}

func (x num) div(y num) num {
	return newNum(x.n*y.d, x.d*y.n)
}

func (x num) cmp(y num) int {
	// Cross-multiply. Nonnegative values, so the sign is the comparison.
	left := x.n * y.d
	right := y.n * x.d
	switch {
	case left < right:
		return -1
	case left > right:
		return 1
	default:
		return 0
	}
}

func (x num) String() string {
	if x.d == 1 {
		return fmt.Sprintf("%d", x.n)
	}
	return fmt.Sprintf("%d/%d", x.n, x.d)
}

type set []num

func singleton(n int64) set {
	return set{newNum(n, 1)}
}

func (s set) String() string {
	if len(s) == 0 {
		return "{}"
	}
	parts := make([]string, len(s))
	for i, x := range s {
		parts[i] = x.String()
	}
	return "{" + strings.Join(parts, ",") + "}"
}

func minkowskiAdd(a, b set) set {
	out := make(set, 0, len(a)*len(b))
	for _, x := range a {
		for _, y := range b {
			out = insert(out, x.add(y))
		}
	}
	return out
}

func minkowskiMul(a, b set) set {
	out := make(set, 0, len(a)*len(b))
	for _, x := range a {
		for _, y := range b {
			out = insert(out, x.mul(y))
		}
	}
	return out
}

func insert(s set, x num) set {
	for i, y := range s {
		switch x.cmp(y) {
		case 0:
			return s
		case -1:
			s = append(s, num{})
			copy(s[i+1:], s[i:])
			s[i] = x
			return s
		}
	}
	return append(s, x)
}

func equalSet(a, b set) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func equalVec(a, b []set) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !equalSet(a[i], b[i]) {
			return false
		}
	}
	return true
}

func gram(rows [][]set) ([][]set, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("empty matrix")
	}
	width := len(rows[0])
	if width == 0 {
		return nil, fmt.Errorf("empty row")
	}
	for i, row := range rows {
		if len(row) != width {
			return nil, fmt.Errorf("row %d has %d columns, row 0 has %d", i, len(row), width)
		}
		for j, cell := range row {
			if len(cell) == 0 {
				return nil, fmt.Errorf("row %d column %d is empty", i, j)
			}
		}
	}
	n := len(rows)
	g := make([][]set, n)
	for i := range n {
		g[i] = make([]set, n)
		for j := range n {
			acc := minkowskiMul(rows[i][0], rows[j][0])
			for k := 1; k < width; k++ {
				acc = minkowskiAdd(acc, minkowskiMul(rows[i][k], rows[j][k]))
			}
			g[i][j] = acc
		}
	}
	return g, nil
}

const setCap = 512

// eigenvector multiplies the all-ones vector by G. It stops when Gv = λ ⊗ v
// for one set λ, using Minkowski product. Otherwise each step divides every
// element by the largest one and continues, up to steps multiplications.
func eigenvector(g [][]set, steps int) (v []set, lambda set, stable bool) {
	if steps < 1 {
		steps = 1
	}
	n := len(g)
	v = make([]set, n)
	for i := range v {
		v[i] = singleton(1)
	}
	for range steps {
		image := apply(g, v)
		if lam, ok := factorScale(image, v); ok {
			return v, lam, true
		}
		if tooBig(image) {
			return v, nil, false
		}
		nv := scaleByMax(image)
		if equalVec(nv, v) {
			return nv, nil, false
		}
		v = nv
	}
	return v, nil, false
}

func apply(g [][]set, v []set) []set {
	n := len(g)
	out := make([]set, n)
	for i := range n {
		acc := minkowskiMul(g[i][0], v[0])
		for j := 1; j < n; j++ {
			acc = minkowskiAdd(acc, minkowskiMul(g[i][j], v[j]))
		}
		out[i] = acc
	}
	return out
}

func tooBig(v []set) bool {
	for _, s := range v {
		if len(s) > setCap {
			return true
		}
	}
	return false
}

func scaleByMax(v []set) []set {
	max := newNum(0, 1)
	seen := false
	for _, s := range v {
		for _, x := range s {
			if !seen || x.cmp(max) > 0 {
				max = x
				seen = true
			}
		}
	}
	if !seen || max.cmp(newNum(0, 1)) == 0 {
		return v
	}
	out := make([]set, len(v))
	for i, s := range v {
		out[i] = make(set, 0, len(s))
		for _, x := range s {
			out[i] = insert(out[i], x.div(max))
		}
	}
	return out
}

// factorScale reports λ when image_i = λ ⊗ v_i for every row, with one common
// set λ. A singleton component determines λ by dividing each image element.
// A {0} component matches only a {0} image and does not determine λ.
func factorScale(image, v []set) (set, bool) {
	var lambda set
	have := false
	for i := range v {
		if len(v[i]) == 0 || len(image[i]) == 0 {
			return nil, false
		}
		if isZero(v[i]) {
			if !isZero(image[i]) {
				return nil, false
			}
			continue
		}
		if len(v[i]) == 1 {
			cand := make(set, 0, len(image[i]))
			for _, x := range image[i] {
				cand = insert(cand, x.div(v[i][0]))
			}
			if !have {
				lambda = cand
				have = true
				continue
			}
			if !equalSet(lambda, cand) {
				return nil, false
			}
			continue
		}
		if !have || !equalSet(image[i], minkowskiMul(lambda, v[i])) {
			return nil, false
		}
	}
	if !have {
		return nil, false
	}
	return lambda, true
}

func isZero(s set) bool {
	return len(s) == 1 && s[0].n == 0
}

func parse(r io.Reader) ([][]set, error) {
	sc := bufio.NewScanner(r)
	var rows [][]set
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		row := make([]set, len(fields))
		for i, field := range fields {
			cell, err := parseSet(field)
			if err != nil {
				return nil, fmt.Errorf("line %d: %s", lineNo, err)
			}
			row[i] = cell
		}
		rows = append(rows, row)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("no rows")
	}
	return rows, nil
}

func parseSet(field string) (set, error) {
	field = strings.TrimPrefix(field, "{")
	field = strings.TrimSuffix(field, "}")
	if field == "" {
		return nil, fmt.Errorf("empty set")
	}
	parts := strings.Split(field, ",")
	var s set
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty element")
		}
		var n int64
		for _, r := range part {
			if r < '0' || r > '9' {
				return nil, fmt.Errorf("bad element %q", part)
			}
			n = n*10 + int64(r-'0')
		}
		s = insert(s, newNum(n, 1))
	}
	return s, nil
}
