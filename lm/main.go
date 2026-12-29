// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command lm trains a word language model on the first 90% of pg100.txt and
// scores the last 10%.
//
// Each word is a 64-wide float32 vector drawn from a gaussian. The forward
// pass stacks 100 word vectors into A, forms the Gram matrix G = A Aᵀ, squares
// that matrix twice, and multiplies by A. The product goes through one
// feedforward layer with tanh activations and a linear map to next-word
// logits. Products are float32 SIMD.
//
//	GOEXPERIMENT=simd go run ./lm
package main

import (
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"time"
)

const (
	vecDim  = 64
	context = 100
	hidden  = 128
)

func main() {
	file := flag.String("file", "pg100.txt", "training text")
	steps := flag.Int("steps", 500, "Adam steps")
	batch := flag.Int("batch", 8, "windows per step")
	lr := flag.Float64("lr", 1e-3, "Adam step size")
	seed := flag.Int64("seed", 1, "random seed")
	evalN := flag.Int("eval", 256, "holdout windows")
	every := flag.Int("every", 50, "steps between holdout scores")
	prompt := flag.String("prompt", "To be, or not to be", "text to continue")
	genN := flag.Int("gen", 40, "words to generate after training")
	temp := flag.Float64("temp", 1, "sampling temperature")
	flag.Parse()
	if err := run(*file, *prompt, *steps, *batch, *evalN, *every, *genN, *lr, *temp, *seed); err != nil {
		fmt.Fprintf(os.Stderr, "lm: %s\n", err)
		os.Exit(1)
	}
}

func run(path, prompt string, steps, batch, evalN, every, genN int, lr, temp float64, seed int64) error {
	if steps < 0 || batch < 1 || evalN < 1 || every < 1 || genN < 0 {
		return fmt.Errorf("steps, gen, and the sizes must be non-negative, with batch, eval, and every at least 1")
	}
	if !(lr > 0) || !(temp > 0) {
		return fmt.Errorf("learning rate and temperature must be positive")
	}
	corpus, err := loadCorpus(path, context, 0.9)
	if err != nil {
		alt := "../" + path
		corpus, err = loadCorpus(alt, context, 0.9)
		if err != nil {
			return err
		}
		path = alt
	}
	fmt.Printf("corpus %s words=%d train=%d hold=%d vocab=%d oov=%d\n",
		path, len(corpus.Seq), corpus.Train, len(corpus.Seq)-corpus.Train, len(corpus.Words), corpus.OOV)

	rng := rand.New(rand.NewSource(seed))
	m := newModel(len(corpus.Words), vecDim, context, hidden, rng)
	fmt.Printf("vectors %d  context %d  hidden %d  parameters %d\n", vecDim, context, hidden, m.parameters())
	fmt.Printf("forward G = A Aᵀ, square twice, Y = G^4 A, then tanh feedforward\n")

	hold := corpus.holdoutExamples(context, evalN)
	if len(hold) == 0 {
		return fmt.Errorf("no holdout windows")
	}
	uni := corpus.unigramNLL(hold)
	fmt.Printf("unigram holdout nll %.4f  ppl %.1f  on %d windows\n", uni, math.Exp(uni), len(hold))

	nw := runtime.GOMAXPROCS(0)
	if nw > batch {
		nw = batch
	}
	tr := newTrainer(m, float32(lr), nw)
	sc := newScratch(m)
	nll := meanNLL(m, hold, sc)
	fmt.Printf("step 0 holdout nll %.4f  ppl %.1f\n", nll, math.Exp(nll))

	tick := time.Now()
	since := 0
	var trainSum float64
	for step := 1; step <= steps; step++ {
		loss := tr.step(corpus.batch(batch, context, rng))
		trainSum += float64(loss)
		since++
		if step%every == 0 || step == steps {
			el := time.Since(tick)
			nll = meanNLL(m, hold, sc)
			fmt.Printf("step %d train %.4f  holdout nll %.4f  ppl %.1f  %.1fms/step\n",
				step, trainSum/float64(since), nll, math.Exp(nll), float64(el.Milliseconds())/float64(since))
			tick = time.Now()
			since = 0
			trainSum = 0
		}
	}
	if genN > 0 {
		fmt.Println(generate(m, corpus, prompt, genN, float32(temp), rng, sc))
	}
	return nil
}

func generate(m *Model, c *Corpus, prompt string, n int, temp float32, rng *rand.Rand, sc *scratch) string {
	ids := c.encode(tokenize(prompt))
	words := tokenize(prompt)
	if len(words) == 0 {
		words = []string{"<unk>"}
		ids = []int{unkID}
	}
	for range n {
		window := make([]int, m.Ctx)
		for i := range window {
			window[i] = -1
		}
		src := ids
		if len(src) > m.Ctx {
			src = src[len(src)-m.Ctx:]
		}
		copy(window[m.Ctx-len(src):], src)
		m.gather(window, sc.A)
		m.forward(sc.A, sc)
		next := draw(sc.prob, temp, rng)
		ids = append(ids, next)
		words = append(words, mWord(c, next))
	}
	return strings.Join(words, " ")
}

func mWord(c *Corpus, id int) string {
	if id < 0 || id >= len(c.Words) {
		return "<unk>"
	}
	return c.Words[id]
}

func draw(prob []float32, temp float32, rng *rand.Rand) int {
	if temp == 1 {
		return sample(prob, rng)
	}
	wts := make([]float64, len(prob))
	maxLog := math.Inf(-1)
	for i, p := range prob {
		lp := math.Log(math.Max(float64(p), 1e-20)) / float64(temp)
		wts[i] = lp
		if lp > maxLog {
			maxLog = lp
		}
	}
	var sum float64
	for i, lp := range wts {
		w := math.Exp(lp - maxLog)
		wts[i] = w
		sum += w
	}
	r := rng.Float64() * sum
	for i, w := range wts {
		r -= w
		if r <= 0 {
			return i
		}
	}
	return len(wts) - 1
}

func sample(prob []float32, rng *rand.Rand) int {
	r := rng.Float64()
	var c float64
	for i, p := range prob {
		c += float64(p)
		if c >= r {
			return i
		}
	}
	return len(prob) - 1
}
