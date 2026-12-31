// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bufio"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"
)

// Strings are a semiring. The product is concatenation. The sum is the longer
// string, and, for equal lengths, the lexicographically larger one. Every
// comparison walks the strings. G = A Aᵀ is built in this semiring, and the
// principal eigenvector is a vector of strings, one per row.

func mul(a, b string) string {
	return a + b
}

// cmp reports the semiring order: longer first, then lexicographic.
// It returns 1 when a is strictly above b, -1 when b is strictly above a.
func cmp(a, b string) int {
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		_, aw := utf8.DecodeRuneInString(a[i:])
		_, bw := utf8.DecodeRuneInString(b[j:])
		i += aw
		j += bw
	}
	switch {
	case i < len(a):
		return 1
	case j < len(b):
		return -1
	}
	i, j = 0, 0
	for i < len(a) {
		ar, aw := utf8.DecodeRuneInString(a[i:])
		br, bw := utf8.DecodeRuneInString(b[j:])
		if ar < br {
			return -1
		}
		if ar > br {
			return 1
		}
		i += aw
		j += bw
	}
	return 0
}

func add(a, b string) string {
	if cmp(a, b) >= 0 {
		return a
	}
	return b
}

func gram(rows [][]string) ([][]string, error) {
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
	}
	n := len(rows)
	g := make([][]string, n)
	for i := range n {
		g[i] = make([]string, n)
		for j := range n {
			acc := mul(rows[i][0], rows[j][0])
			for k := 1; k < width; k++ {
				acc = add(acc, mul(rows[i][k], rows[j][k]))
			}
			g[i][j] = acc
		}
	}
	return g, nil
}

// eigenvector is the principal string vector of G.
// Policy iteration picks, for each row, the column whose concatenation is
// dominant, and stores that Gram entry as the component. It stops when the
// choice is consistent with the vector it produced.
func eigenvector(g [][]string) ([]string, []int) {
	n := len(g)
	v := make([]string, n)
	s := make([]int, n)
	for range n*n + 1 {
		nv := make([]string, n)
		ns := make([]int, n)
		same := true
		for i := range n {
			bestJ := 0
			best := mul(g[i][0], v[0])
			for j := 1; j < n; j++ {
				cand := mul(g[i][j], v[j])
				if cmp(best, cand) < 0 {
					best = cand
					bestJ = j
				}
			}
			ns[i] = bestJ
			nv[i] = g[i][bestJ]
			if ns[i] != s[i] || nv[i] != v[i] {
				same = false
			}
		}
		v, s = nv, ns
		if same {
			return v, s
		}
	}
	return v, s
}

// apply multiplies G by v in the string semiring.
func apply(g [][]string, v []string) []string {
	n := len(g)
	out := make([]string, n)
	for i := range n {
		best := mul(g[i][0], v[0])
		for j := 1; j < n; j++ {
			best = add(best, mul(g[i][j], v[j]))
		}
		out[i] = best
	}
	return out
}

// parse reads one row per line. Columns are whitespace-separated strings.
// Blank lines and lines starting with # are skipped.
func parse(r io.Reader) ([][]string, error) {
	sc := bufio.NewScanner(r)
	var rows [][]string
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		for _, f := range fields {
			if !utf8.ValidString(f) {
				return nil, fmt.Errorf("line %d: invalid utf-8", lineNo)
			}
		}
		rows = append(rows, fields)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("no rows")
	}
	return rows, nil
}
