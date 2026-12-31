// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"unicode/utf8"
)

// embed is one row of positive character counts, in alphabet order.
// Every coordinate starts at 1, so a string that omits a character stays positive.
type matrix struct {
	rows     [][]string
	alphabet []rune
	a        [][]float64 // rows × alphabet
	g        [][]float64 // A Aᵀ
}

func build(rows [][]string) (matrix, error) {
	if len(rows) == 0 {
		return matrix{}, fmt.Errorf("empty matrix")
	}
	width := len(rows[0])
	if width == 0 {
		return matrix{}, fmt.Errorf("empty row")
	}
	for i, row := range rows {
		if len(row) != width {
			return matrix{}, fmt.Errorf("row %d has %d columns, row 0 has %d", i, len(row), width)
		}
	}
	alpha := alphabet(rows)
	index := make(map[rune]int, len(alpha))
	for i, r := range alpha {
		index[r] = i
	}
	a := make([][]float64, len(rows))
	for i, row := range rows {
		a[i] = embedRow(row, index, len(alpha))
	}
	return matrix{rows: rows, alphabet: alpha, a: a, g: gram(a)}, nil
}

func alphabet(rows [][]string) []rune {
	seen := map[rune]struct{}{}
	for _, row := range rows {
		for _, cell := range row {
			for _, r := range cell {
				seen[r] = struct{}{}
			}
		}
	}
	out := make([]rune, 0, len(seen))
	for r := range seen {
		out = append(out, r)
	}
	slices.Sort(out)
	return out
}

func embedRow(row []string, index map[rune]int, dim int) []float64 {
	if dim == 0 {
		// No characters anywhere. One positive coordinate keeps A Aᵀ defined.
		v := make([]float64, len(row))
		for i := range v {
			v[i] = 1
		}
		return v
	}
	v := make([]float64, dim)
	for _, cell := range row {
		for i := range v {
			v[i]++
		}
		for _, r := range cell {
			v[index[r]]++
		}
	}
	return v
}

func gram(a [][]float64) [][]float64 {
	n := len(a)
	g := make([][]float64, n)
	for i := range g {
		g[i] = make([]float64, n)
		for j := range n {
			g[i][j] = dot(a[i], a[j])
		}
	}
	return g
}

func dot(x, y []float64) float64 {
	var s float64
	for i := range x {
		s += x[i] * y[i]
	}
	return s
}

func norm(x []float64) float64 {
	return math.Sqrt(dot(x, x))
}

// principal multiplies a positive vector by G, steps times, and returns the
// unit vector. G has positive entries, so the iterate stays positive and
// lines up with the principal eigenvector.
func principal(g [][]float64, steps int) []float64 {
	if steps < 1 {
		steps = 1
	}
	n := len(g)
	x := make([]float64, n)
	for i := range x {
		x[i] = 1
	}
	y := make([]float64, n)
	for range steps {
		for i := range y {
			s := 0.0
			for j := range n {
				s += g[i][j] * x[j]
			}
			y[i] = s
		}
		scale := norm(y)
		for i := range x {
			x[i] = y[i] / scale
		}
	}
	return x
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
