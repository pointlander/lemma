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

func TestTokenize(t *testing.T) {
	got := tokenize("To be, or not to be.")
	want := []string{"To", "be", "or", "not", "to", "be"}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %v", got)
		}
	}
}
