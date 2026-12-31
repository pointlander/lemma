// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"strings"
	"testing"
)

func TestEqualRowsAreUniform(t *testing.T) {
	rows := [][]string{
		{"cat", "dog"},
		{"cat", "dog"},
		{"cat", "dog"},
	}
	m, err := build(rows)
	if err != nil {
		t.Fatal(err)
	}
	v := principal(m.g, 1)
	want := 1 / math.Sqrt(3)
	for i := range v {
		if math.Abs(v[i]-want) > 1e-12 {
			t.Fatalf("v[%d]=%g want %g", i, v[i], want)
		}
	}
}

func TestPrincipalMatchesClosedForm(t *testing.T) {
	rows := [][]string{
		{"aa", "aa"},
		{"b", "c"},
	}
	m, err := build(rows)
	if err != nil {
		t.Fatal(err)
	}
	// G is 2×2, positive, and symmetric. The principal unit eigenvector is
	// the positive solution of the quadratic.
	a := m.g[0][0]
	b := m.g[0][1]
	c := m.g[1][1]
	disc := math.Sqrt((a-c)*(a-c) + 4*b*b)
	lam := (a + c + disc) / 2
	raw := []float64{b, lam - a}
	scale := norm(raw)
	want := []float64{raw[0] / scale, raw[1] / scale}
	got := principal(m.g, 16)
	cos := dot(got, want) / (norm(got) * norm(want))
	if cos < 1-1e-9 {
		t.Fatalf("cosine %g\ngot %v\nwant %v", cos, got, want)
	}
}

func TestParseRectangular(t *testing.T) {
	rows, err := parse(strings.NewReader("# comment\n\nking henry\nwar war\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 || len(rows[0]) != 2 || rows[1][1] != "war" {
		t.Fatalf("%v", rows)
	}
	if _, err := build([][]string{{"a", "b"}, {"c"}}); err == nil {
		t.Fatal("expected a ragged matrix to fail")
	}
}
