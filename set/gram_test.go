// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"strings"
	"testing"
)

func TestMinkowski(t *testing.T) {
	a := set{newNum(1, 1), newNum(2, 1)}
	b := set{newNum(10, 1), newNum(20, 1)}
	sum := minkowskiAdd(a, b)
	if sum.String() != "{11,12,21,22}" {
		t.Fatalf("sum %s", sum)
	}
	prod := minkowskiMul(a, set{newNum(3, 1), newNum(4, 1)})
	if prod.String() != "{3,4,6,8}" {
		t.Fatalf("product %s", prod)
	}
	// A singleton factor distributes over Minkowski addition.
	c := singleton(5)
	left := minkowskiMul(minkowskiAdd(a, b), c)
	right := minkowskiAdd(minkowskiMul(a, c), minkowskiMul(b, c))
	if !equalSet(left, right) {
		t.Fatalf("distributivity %s %s", left, right)
	}
}

func TestGramEntry(t *testing.T) {
	rows, err := parse(strings.NewReader("{1,2} {1}\n{0} {3}\n"))
	if err != nil {
		t.Fatal(err)
	}
	g, err := gram(rows)
	if err != nil {
		t.Fatal(err)
	}
	// {1,2}*{0} + {1}*{3} = {0} + {3} = {3}
	if g[0][1].String() != "{3}" {
		t.Fatalf("G_01 = %s", g[0][1])
	}
	// {1,2}*{1,2} + {1}*{1} = {1,2,4} + {1} = {2,3,5}
	if g[0][0].String() != "{2,3,5}" {
		t.Fatalf("G_00 = %s", g[0][0])
	}
	if !equalSet(g[0][1], g[1][0]) {
		t.Fatalf("Gram not symmetric: %s %s", g[0][1], g[1][0])
	}
}

func TestSingletonEigenvector(t *testing.T) {
	// Both rows are {1} {1}. G is the all-{2} matrix.
	// G (1,1) = (4,4), so the normalized eigenvector is (1,1) with eigenvalue 4.
	rows, err := parse(strings.NewReader("{1} {1}\n{1} {1}\n"))
	if err != nil {
		t.Fatal(err)
	}
	g, err := gram(rows)
	if err != nil {
		t.Fatal(err)
	}
	v, lambda, stable := eigenvector(g, 4)
	if !stable {
		t.Fatal("expected a fixed direction")
	}
	if lambda.String() != "{4}" {
		t.Fatalf("eigenvalue %s", lambda)
	}
	if v[0].String() != "{1}" || v[1].String() != "{1}" {
		t.Fatalf("vector %s %s", v[0], v[1])
	}
	image := apply(g, v)
	for i := range v {
		if !equalSet(image[i], minkowskiMul(lambda, v[i])) {
			t.Fatalf("row %d image %s", i, image[i])
		}
	}
}

func TestSetEigenvector(t *testing.T) {
	// Both rows are {1,2} {1}. G is the all-{2,3,5} matrix.
	// G(1,1) = ({4,5,6,7,8,10}, same set), so λ is that sum.
	rows, err := parse(strings.NewReader("{1,2} {1}\n{1,2} {1}\n"))
	if err != nil {
		t.Fatal(err)
	}
	g, err := gram(rows)
	if err != nil {
		t.Fatal(err)
	}
	v, lambda, stable := eigenvector(g, 4)
	if !stable {
		t.Fatal("expected a fixed direction")
	}
	if lambda.String() != "{4,5,6,7,8,10}" {
		t.Fatalf("eigenvalue %s", lambda)
	}
	if v[0].String() != "{1}" || v[1].String() != "{1}" {
		t.Fatalf("vector %s %s", v[0], v[1])
	}
	image := apply(g, v)
	for i := range v {
		if !equalSet(image[i], minkowskiMul(lambda, v[i])) {
			t.Fatalf("row %d image %s", i, image[i])
		}
	}
}

func TestPowerReachesEigenvector(t *testing.T) {
	// One column [1, 2] has Gram [[1, 2], [2, 4]].
	// The all-ones start is not an eigenvector. One normalization lands on
	// (1/2, 1), and G times that vector is 5 times itself.
	rows, err := parse(strings.NewReader("{1}\n{2}\n"))
	if err != nil {
		t.Fatal(err)
	}
	g, err := gram(rows)
	if err != nil {
		t.Fatal(err)
	}
	if g[0][1].String() != "{2}" || g[1][1].String() != "{4}" {
		t.Fatalf("Gram %s %s", g[0][1], g[1][1])
	}
	v, lambda, stable := eigenvector(g, 4)
	if !stable {
		t.Fatal("expected a fixed direction")
	}
	if lambda.String() != "{5}" {
		t.Fatalf("eigenvalue %s", lambda)
	}
	if v[0].String() != "{1/2}" || v[1].String() != "{1}" {
		t.Fatalf("vector %s %s", v[0], v[1])
	}
	image := apply(g, v)
	for i := range v {
		if !equalSet(image[i], minkowskiMul(lambda, v[i])) {
			t.Fatalf("row %d image %s", i, image[i])
		}
	}
}

func TestParseRectangular(t *testing.T) {
	rows, err := parse(strings.NewReader("# comment\n\n{1,2} {3}\n4 5,6\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 || rows[0][0].String() != "{1,2}" || rows[1][1].String() != "{5,6}" {
		t.Fatalf("%s %s", rows[0][0], rows[1][1])
	}
	if _, err := gram([][]set{{singleton(1), singleton(2)}, {singleton(3)}}); err == nil {
		t.Fatal("expected a ragged matrix to fail")
	}
}
