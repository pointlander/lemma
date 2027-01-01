// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "testing"

func TestMinkowskiEmbedding(t *testing.T) {
	sum := minkowskiAdd(withZero(2), withZero(3))
	if sum.String() != "{0,2,3,5}" {
		t.Fatalf("sum %s", sum)
	}
	// ({0,2} ⊕ {0,3}) ⊗ ({0,4} ⊕ {0,5})
	got := embed([4]int64{2, 3, 4, 5})
	if got.String() != "{0,8,10,12,15,18,20,25,27,45}" {
		t.Fatalf("embed %s", got)
	}
	// 5.1, 3.5, 1.4, 0.2 in tenths.
	first := embed([4]int64{51, 35, 14, 2})
	if first.String() != "{0,70,102,172,490,560,714,816,1204,1376}" {
		t.Fatalf("first %s", first)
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
	_, assign, err := cluster(flowers, 3)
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
	want := map[[3]int]int{
		{50, 4, 0}:  1,
		{0, 46, 15}: 1,
		{0, 0, 35}:  1,
	}
	if len(got) != len(want) {
		t.Fatalf("contingency %v", counts)
	}
	for row, n := range want {
		if got[row] != n {
			t.Fatalf("contingency %v", counts)
		}
	}
	if matched != 131 {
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
