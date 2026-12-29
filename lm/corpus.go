// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"unicode"
)

// unkID is the word id for a holdout token that never occurred in training.
const unkID = 0

// Corpus is the word sequence of a book split into a training prefix and a holdout tail.
type Corpus struct {
	Words []string
	Index map[string]int
	Seq   []int
	Train int
	OOV   int
}

type example struct {
	ids    []int
	target int
}

func loadCorpus(path string, ctx int, frac float64) (*Corpus, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	words := tokenize(stripGutenberg(string(b)))
	if len(words) <= ctx+1 {
		return nil, fmt.Errorf("%s: need more than %d words", path, ctx+1)
	}
	if !(frac > 0 && frac < 1) {
		return nil, fmt.Errorf("train fraction must be between 0 and 1")
	}
	train := int(float64(len(words)) * frac)
	if train <= ctx || train >= len(words) {
		return nil, fmt.Errorf("%s: split leaves no train or holdout window", path)
	}
	c := &Corpus{
		Words: []string{"<unk>"},
		Index: map[string]int{"<unk>": unkID},
		Seq:   make([]int, len(words)),
		Train: train,
	}
	seen := make([]string, 0, 1024)
	have := make(map[string]struct{}, 1024)
	for _, w := range words[:train] {
		if _, ok := have[w]; ok {
			continue
		}
		have[w] = struct{}{}
		seen = append(seen, w)
	}
	sort.Strings(seen)
	for _, w := range seen {
		c.Index[w] = len(c.Words)
		c.Words = append(c.Words, w)
	}
	for i, w := range words {
		id, ok := c.Index[w]
		if !ok {
			id = unkID
			if i >= train {
				c.OOV++
			}
		}
		c.Seq[i] = id
	}
	return c, nil
}

func stripGutenberg(s string) string {
	const start = "*** START OF THE PROJECT GUTENBERG EBOOK"
	const end = "*** END OF THE PROJECT GUTENBERG EBOOK"
	if i := strings.Index(s, start); i >= 0 {
		s = s[i:]
		if nl := strings.IndexByte(s, '\n'); nl >= 0 {
			s = s[nl+1:]
		}
	}
	if i := strings.Index(s, end); i >= 0 {
		s = s[:i]
	}
	return s
}

// tokenize splits text into words and folds case. An apostrophe stays inside a
// word when it sits between letters or digits, as in hear’st. Every other
// punctuation mark is its own word.
func tokenize(text string) []string {
	rs := []rune(text)
	words := make([]string, 0, len(rs)/5)
	var b strings.Builder
	flush := func() {
		if b.Len() == 0 {
			return
		}
		w := strings.ToLower(b.String())
		b.Reset()
		if hasLetterOrDigit(w) {
			words = append(words, w)
		}
	}
	for i, r := range rs {
		if isWordRune(r) {
			b.WriteRune(r)
			continue
		}
		if isApostrophe(r) && b.Len() > 0 && i+1 < len(rs) && isWordRune(rs[i+1]) {
			b.WriteRune(r)
			continue
		}
		flush()
		if unicode.IsPunct(r) {
			words = append(words, string(r))
		}
	}
	flush()
	return words
}

func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r)
}

func isApostrophe(r rune) bool {
	return r == '\'' || r == '’'
}

func isPunctWord(w string) bool {
	if w == "" {
		return false
	}
	for _, r := range w {
		if !unicode.IsPunct(r) {
			return false
		}
	}
	return true
}

// contentExamples keeps windows whose target is not punctuation.
func (c *Corpus) contentExamples(exs []example) []example {
	out := make([]example, 0, len(exs))
	for _, ex := range exs {
		if ex.target < 0 || ex.target >= len(c.Words) || isPunctWord(c.Words[ex.target]) {
			continue
		}
		out = append(out, ex)
	}
	return out
}

func hasLetterOrDigit(w string) bool {
	for _, r := range w {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

func (c *Corpus) encode(words []string) []int {
	ids := make([]int, len(words))
	for i, w := range words {
		id, ok := c.Index[w]
		if !ok {
			id = unkID
		}
		ids[i] = id
	}
	return ids
}

// batch samples training windows. The target index is inside the training prefix,
// so the holdout tail is not a label and is not in the context.
func (c *Corpus) batch(n, ctx int, rng *rand.Rand) []example {
	span := c.Train - ctx
	if span < 1 {
		panic("no training windows")
	}
	out := make([]example, n)
	for i := range out {
		t := ctx + rng.Intn(span)
		ids := make([]int, ctx)
		copy(ids, c.Seq[t-ctx:t])
		out[i] = example{ids: ids, target: c.Seq[t]}
	}
	return out
}

// holdoutExamples returns n windows spaced across the holdout tail.
func (c *Corpus) holdoutExamples(ctx, n int) []example {
	first := c.Train
	if first < ctx {
		first = ctx
	}
	last := len(c.Seq) - 1
	if last < first || n < 1 {
		return nil
	}
	count := last - first + 1
	if n > count {
		n = count
	}
	out := make([]example, n)
	for i := range out {
		t := first
		if n > 1 {
			t = first + (count-1)*i/(n-1)
		}
		ids := make([]int, ctx)
		copy(ids, c.Seq[t-ctx:t])
		out[i] = example{ids: ids, target: c.Seq[t]}
	}
	return out
}

// unigramNLL is add-one smoothed unigram cross-entropy on the training prefix.
func (c *Corpus) unigramNLL(exs []example) float64 {
	counts := make([]int, len(c.Words))
	for _, id := range c.Seq[:c.Train] {
		counts[id]++
	}
	total := float64(c.Train + len(c.Words))
	var s float64
	for _, ex := range exs {
		p := float64(counts[ex.target]+1) / total
		s += -math.Log(p)
	}
	return s / float64(len(exs))
}
