// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "testing"

func TestMinkowski(t *testing.T) {
	sum := minkowskiAdd(withZero(2), withZero(3))
	if sum.String() != "{0,2,3,5}" {
		t.Fatalf("sum %s", sum)
	}
	prod := minkowskiMul(set{1, 2}, set{3, 4})
	if prod.String() != "{3,4,6,8}" {
		t.Fatalf("product %s", prod)
	}
}

func TestGramApply(t *testing.T) {
	// A has rows (1, 2, 0, 0) and (3, 4, 0, 0).
	// AᵀA = diag-block [[10, 14], [14, 20]], so GA rows are (38, 54) and (86, 122).
	a := [][4]set{
		{{1}, {2}, {0}, {0}},
		{{3}, {4}, {0}, {0}},
	}
	got := gramApply(a)
	if got[0][0].String() != "{38}" || got[0][1].String() != "{54}" || got[0][2].String() != "{0}" {
		t.Fatalf("row 0 %s %s %s %s", got[0][0], got[0][1], got[0][2], got[0][3])
	}
	if got[1][0].String() != "{86}" || got[1][1].String() != "{122}" {
		t.Fatalf("row 1 %s %s", got[1][0], got[1][1])
	}
	for i := range got {
		for k := range got[i] {
			if len(got[i][k]) != 1 {
				t.Fatalf("cell %d,%d grew to %s", i, k, got[i][k])
			}
		}
	}
}

func TestWasserstein(t *testing.T) {
	same := set{0, 2, 5}
	if wasserstein(same, append(set(nil), same...)) != 0 {
		t.Fatal("distance to itself")
	}
	// Half the mass sits on equal endpoints and half differs by 2, so W1 = 1.
	if got := wasserstein(set{0, 4}, set{0, 2}); got != 1_000_000 {
		t.Fatalf("w1 %d", got)
	}
	if wasserstein(set{0, 2}, set{0, 4}) != 1_000_000 {
		t.Fatal("not symmetric")
	}
}

func TestMedoidsSplitTwoGroups(t *testing.T) {
	embs := []set{{0}, {0}, {0}, {100}, {100}, {100}}
	medoids, assign, err := kMedoids(distances(embs), 2)
	if err != nil {
		t.Fatal(err)
	}
	if assign[0] != assign[1] || assign[1] != assign[2] {
		t.Fatalf("zeros split: %v", assign)
	}
	if assign[3] != assign[4] || assign[4] != assign[5] {
		t.Fatalf("hundreds split: %v", assign)
	}
	if assign[0] == assign[3] {
		t.Fatalf("groups merged: %v medoids %v", assign, medoids)
	}
}

func TestIrisClusters(t *testing.T) {
	flowers, err := load("")
	if err != nil {
		t.Fatal(err)
	}
	if len(flowers) != 150 {
		t.Fatalf("rows %d", len(flowers))
	}
	if flowers[0].tenths != [4]int64{51, 35, 14, 2} || flowers[0].label != "Iris-setosa" {
		t.Fatalf("first %+v", flowers[0])
	}
	_, assign, embs, err := cluster(flowers, 3)
	if err != nil {
		t.Fatal(err)
	}
	var counts [3][3]int
	index := map[string]int{
		"Iris-setosa":     0,
		"Iris-versicolor": 1,
		"Iris-virginica":  2,
	}
	for i, f := range flowers {
		counts[assign[i]][index[f.label]]++
	}
	got := map[[3]int]int{}
	matched := 0
	for _, row := range counts {
		got[row]++
		best := row[0]
		if row[1] > best {
			best = row[1]
		}
		if row[2] > best {
			best = row[2]
		}
		matched += best
	}
	// Order of clusters can change. The three rows are the result.
	for _, row := range embs {
		for _, cell := range row {
			if len(cell) != 1 {
				t.Fatalf("embedding cell %s", cell)
			}
		}
	}
	want := map[[3]int]int{
		{50, 0, 0}: 1,
		{0, 47, 0}: 1,
		{0, 3, 50}: 1,
	}
	if len(got) != len(want) {
		t.Fatalf("contingency %v", counts)
	}
	for row, n := range want {
		if got[row] != n {
			t.Fatalf("contingency %v", counts)
		}
	}
	if matched != 147 {
		t.Fatalf("purity %d/150", matched)
	}
}

func TestParseTenths(t *testing.T) {
	v, err := parseTenths("5.1")
	if err != nil || v != 51 {
		t.Fatalf("%d %v", v, err)
	}
	if _, err := parseTenths("-1.0"); err == nil {
		t.Fatal("accepted a negative")
	}
	v, err = parseTenths("5")
	if err != nil || v != 50 {
		t.Fatalf("integer %d %v", v, err)
	}
}
