// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"strings"
	"testing"
)

func TestSemiring(t *testing.T) {
	if mul("ab", "cd") != "abcd" || mul("", "ab") != "ab" || mul("ab", "") != "ab" {
		t.Fatal("concatenation")
	}
	if add("aa", "b") != "aa" || add("b", "aa") != "aa" {
		t.Fatal("longer string wins")
	}
	if add("ab", "ba") != "ba" || add("ba", "ab") != "ba" {
		t.Fatal("lexicographic tie break")
	}
	if add("aa", "aa") != "aa" {
		t.Fatal("idempotent")
	}
	a, b, c := "ab", "c", "de"
	left := mul(add(a, b), c)
	right := add(mul(a, c), mul(b, c))
	if left != right {
		t.Fatalf("right distributivity %q %q", left, right)
	}
	left = mul(c, add(a, b))
	right = add(mul(c, a), mul(c, b))
	if left != right {
		t.Fatalf("left distributivity %q %q", left, right)
	}
}

func TestGramEntry(t *testing.T) {
	g, err := gram([][]string{
		{"ab", "c"},
		{"d", "ef"},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Pairs for G_01 are ab·d = abd and c·ef = cef. Equal length, c > a.
	if g[0][1] != "cef" {
		t.Fatalf("G_01 = %q", g[0][1])
	}
	if g[0][0] != "abab" || g[1][1] != "efef" {
		t.Fatalf("diagonal %q %q", g[0][0], g[1][1])
	}
}

func TestEigenRelation(t *testing.T) {
	cases := [][][]string{
		{
			{"king", "king", "henry"},
			{"henry", "war", "war"},
			{"fool", "fool", "fool"},
		},
		{
			{"aa"},
			{"b"},
		},
		{
			{"a", "bbb"},
			{"ccc", "d"},
		},
	}
	for _, rows := range cases {
		g, err := gram(rows)
		if err != nil {
			t.Fatal(err)
		}
		v, s := eigenvector(g)
		image := apply(g, v)
		for i := range v {
			want := mul(v[i], v[s[i]])
			if image[i] != want {
				t.Fatalf("row %d image %q want %q\nrows %v\nv %v\ns %v", i, image[i], want, rows, v, s)
			}
			// The stored component is the Gram entry that the policy chose.
			if v[i] != g[i][s[i]] {
				t.Fatalf("component %q is not G[%d][%d]=%q", v[i], i, s[i], g[i][s[i]])
			}
		}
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
	if _, err := gram([][]string{{"a", "b"}, {"c"}}); err == nil {
		t.Fatal("expected a ragged matrix to fail")
	}
}
