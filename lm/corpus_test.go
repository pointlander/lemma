// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"math"
	"testing"
)

func TestCorpusSplit(t *testing.T) {
	c, err := loadCorpus("../pg100.txt", context, 0.9)
	if err != nil {
		t.Fatal(err)
	}
	want := int(float64(len(c.Seq)) * 0.9)
	if c.Train != want {
		t.Fatalf("train=%d want %d of %d", c.Train, want, len(c.Seq))
	}
	hold := len(c.Seq) - c.Train
	if hold < len(c.Seq)/20 {
		t.Fatalf("holdout %d is not about 10%% of %d", hold, len(c.Seq))
	}
	for _, id := range c.Seq[:c.Train] {
		if id == unkID {
			t.Fatal("training token mapped to unk")
		}
	}
	ex := c.holdoutExamples(context, 8)
	if len(ex) != 8 {
		t.Fatalf("holdout examples %d", len(ex))
	}
	for _, e := range ex {
		if len(e.ids) != context {
			t.Fatalf("context %d", len(e.ids))
		}
	}
	if len(c.Words) < 1000 {
		t.Fatalf("vocab %d", len(c.Words))
	}
	uni := c.unigramNLL(ex)
	if !(uni > 0) || math.IsNaN(uni) {
		t.Fatalf("unigram %g", uni)
	}
}

func TestPunctWord(t *testing.T) {
	if !isPunctWord(",") || !isPunctWord(".") || isPunctWord("exit") || isPunctWord("hear\u2019st") || isPunctWord("") {
		t.Fatal("punctuation check")
	}
}

func TestTokenize(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"To be, or not to be.", []string{"to", "be", ",", "or", "not", "to", "be", "."}},
		{"hear\u2019st", []string{"hear\u2019st"}},
		{"well-tuned", []string{"well", "-", "tuned"}},
		{"[_Exit._]", []string{"[", "_", "exit", ".", "_", "]"}},
		{"\u2018Thou\u2019.", []string{"\u2018", "thou", "\u2019", "."}},
		{"th\u2019 expense", []string{"th", "\u2019", "expense"}},
		{"\u2019tis", []string{"\u2019", "tis"}},
	}
	for _, tc := range cases {
		got := tokenize(tc.in)
		if len(got) != len(tc.want) {
			t.Fatalf("%q got %v", tc.in, got)
		}
		for i := range tc.want {
			if got[i] != tc.want[i] {
				t.Fatalf("%q got %v", tc.in, got)
			}
		}
	}
}
