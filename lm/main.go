// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command lm trains a word language model on the first 90% of pg100.txt and
// scores the last 10%.
//
// Each word is a 64-wide float32 vector drawn from a gaussian. Case is folded.
// The forward pass stacks 100 word vectors into A, divides each row by its
// length, forms the Gram matrix, squares it once, and adds that mix back onto
// the original rows. A tanh feedforward layer reads the residual. The next-word
// logit is the dot product of a 64-wide projection with the word vector, plus
// the frozen training unigram bias. Word vectors take a tenth of the Adam step.
// Products are float32 SIMD. Training samples the next word and reinforces the
// samples that match the book, starting from weights.bin when that file exists.
// The parameters and vocabulary are written back to weights.bin. With -infer
// the program loads that file and prints the greedy continuation.
//
//	GOEXPERIMENT=simd go run ./lm
//	GOEXPERIMENT=simd go run ./lm -infer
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
	steps := flag.Int("steps", 0, "Adam steps (0 means one pass over the training prefix)")
	batch := flag.Int("batch", 32, "windows per step")
	lr := flag.Float64("lr", 1e-3, "Adam step size (word vectors use a tenth)")
	seed := flag.Int64("seed", 1, "random seed")
	evalN := flag.Int("eval", 256, "holdout windows")
	every := flag.Int("every", 500, "steps between holdout scores")
	prompt := flag.String("prompt", "To be, or not to be", "text to continue")
	genN := flag.Int("gen", 40, "words to generate after training")
	infer := flag.Bool("infer", false, "load weights.bin and print the greedy continuation")
	flag.Parse()
	var err error
	if *infer {
		err = inferRun(*prompt, *genN)
	} else {
		err = run(*file, *prompt, *steps, *batch, *evalN, *every, *genN, *lr, *seed)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "lm: %s\n", err)
		os.Exit(1)
	}
}

func run(path, prompt string, steps, batch, evalN, every, genN int, lr float64, seed int64) error {
	if steps < 0 || batch < 1 || evalN < 1 || every < 1 || genN < 0 {
		return fmt.Errorf("steps, gen, and the sizes must be non-negative, with batch, eval, and every at least 1")
	}
	if !(lr > 0) {
		return fmt.Errorf("learning rate must be positive")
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

	windows := corpus.Train - context
	if steps == 0 {
		steps = (windows + batch - 1) / batch
	}
	rng := rand.New(rand.NewSource(seed))
	m, start, err := startModel(corpus, rng)
	if err != nil {
		return err
	}
	fmt.Printf("vectors %d  context %d  hidden %d  parameters %d\n", m.Dim, m.Ctx, m.Hidden, m.parameters())
	fmt.Printf("forward N = row-normalized A, G = N Nᵀ, G2 = G^2, Y = A + G2 N, tanh, logits tied to word vectors\n")
	fmt.Printf("reinforcement from %s  steps %d  batch %d  windows %d\n", start, steps, batch, windows)

	hold := corpus.holdoutExamples(context, evalN)
	if len(hold) == 0 {
		return fmt.Errorf("no holdout windows")
	}
	content := corpus.contentExamples(hold)
	uni := corpus.unigramNLL(hold)
	fmt.Printf("unigram holdout nll %.4f  ppl %.1f  on %d windows\n", uni, math.Exp(uni), len(hold))
	if len(content) > 0 {
		uniC := corpus.unigramNLL(content)
		fmt.Printf("unigram content nll %.4f  ppl %.1f  on %d windows\n", uniC, math.Exp(uniC), len(content))
	}

	nw := runtime.GOMAXPROCS(0)
	if nw > batch {
		nw = batch
	}
	pol := newPolicy(m, float32(lr), nw)
	sc := newScratch(m)
	report := func(step int, reward, kl, ms float64) {
		nll := meanNLL(m, hold, sc)
		nllC := 0.0
		hasContent := len(content) > 0
		if hasContent {
			nllC = meanNLL(m, content, sc)
		}
		if step == 0 {
			if hasContent {
				fmt.Printf("step 0 holdout nll %.4f  ppl %.1f  content nll %.4f  ppl %.1f\n",
					nll, math.Exp(nll), nllC, math.Exp(nllC))
				return
			}
			fmt.Printf("step 0 holdout nll %.4f  ppl %.1f\n", nll, math.Exp(nll))
			return
		}
		if hasContent {
			fmt.Printf("step %d reward %.4f  kl %.4f  holdout nll %.4f  ppl %.1f  content nll %.4f  ppl %.1f  %.1fms/step\n",
				step, reward, kl, nll, math.Exp(nll), nllC, math.Exp(nllC), ms)
			return
		}
		fmt.Printf("step %d reward %.4f  kl %.4f  holdout nll %.4f  ppl %.1f  %.1fms/step\n",
			step, reward, kl, nll, math.Exp(nll), ms)
	}
	report(0, 0, 0, 0)

	tick := time.Now()
	since := 0
	var rewardSum, klSum float64
	for step := 1; step <= steps; step++ {
		reward, kl := pol.step(corpus.batch(batch, context, rng), rng)
		rewardSum += reward
		klSum += kl
		since++
		if step%every == 0 || step == steps {
			el := time.Since(tick)
			n := float64(since)
			report(step, rewardSum/n, klSum/n, float64(el.Milliseconds())/n)
			tick = time.Now()
			since = 0
			rewardSum = 0
			klSum = 0
		}
	}
	if err := saveWeights(weightsFile, m, corpus.Words); err != nil {
		return err
	}
	fmt.Printf("saved %s\n", weightsFile)
	if genN > 0 {
		fmt.Println(greedy(m, corpus, prompt, genN, sc))
	}
	return nil
}

func startModel(corpus *Corpus, rng *rand.Rand) (*Model, string, error) {
	m, words, path, err := openWeights()
	if err == nil {
		if m.Dim != vecDim || m.Ctx != context || m.Hidden != hidden {
			return nil, "", fmt.Errorf("%s: shape dim %d ctx %d hidden %d", path, m.Dim, m.Ctx, m.Hidden)
		}
		if len(words) != len(corpus.Words) {
			return nil, "", fmt.Errorf("%s: vocab %d, corpus %d", path, len(words), len(corpus.Words))
		}
		for i := range words {
			if words[i] != corpus.Words[i] {
				return nil, "", fmt.Errorf("%s: word %d is %q, corpus has %q", path, i, words[i], corpus.Words[i])
			}
		}
		return m, path, nil
	}
	if !os.IsNotExist(err) {
		return nil, "", err
	}
	m = newModel(len(corpus.Words), vecDim, context, hidden, rng)
	m.setUnigramBias(corpus)
	return m, "unigram initialization", nil
}

func inferRun(prompt string, genN int) error {
	if genN < 0 {
		return fmt.Errorf("gen must be non-negative")
	}
	m, words, path, err := openWeights()
	if err != nil {
		return err
	}
	fmt.Printf("loaded %s  parameters %d  vocab %d\n", path, m.parameters(), m.Vocab)
	if genN == 0 {
		return nil
	}
	fmt.Println(greedy(m, corpusFromWords(words), prompt, genN, newScratch(m)))
	return nil
}

// bestGenerate draws k continuations and returns the one with the highest
// model log probability. The score is the sum of log p of the generated
// tokens under the untempered next-word distribution.
func bestGenerate(m *Model, c *Corpus, prompt string, n, k int, temp float32, rng *rand.Rand, sc *scratch) (string, float64) {
	bestLogp := math.Inf(-1)
	best := ""
	for range k {
		text, logp := generate(m, c, prompt, n, temp, rng, sc)
		if logp > bestLogp {
			bestLogp = logp
			best = text
		}
	}
	return best, bestLogp
}

func generate(m *Model, c *Corpus, prompt string, n int, temp float32, rng *rand.Rand, sc *scratch) (string, float64) {
	return complete(m, c, prompt, n, sc, func(prob []float32) int {
		return draw(prob, temp, rng)
	})
}

func greedy(m *Model, c *Corpus, prompt string, n int, sc *scratch) string {
	text, _ := complete(m, c, prompt, n, sc, argmax)
	return text
}

func complete(m *Model, c *Corpus, prompt string, n int, sc *scratch, next func([]float32) int) (string, float64) {
	ids := c.encode(tokenize(prompt))
	words := tokenize(prompt)
	if len(words) == 0 {
		words = []string{"<unk>"}
		ids = []int{unkID}
	}
	var logp float64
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
		choice := next(sc.prob)
		logp -= float64(nllAt(sc.prob, choice))
		ids = append(ids, choice)
		words = append(words, mWord(c, choice))
	}
	return strings.Join(words, " "), logp
}

func argmax(prob []float32) int {
	best := 0
	for i, v := range prob {
		if v > prob[best] {
			best = i
		}
	}
	return best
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
