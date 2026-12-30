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
// Products are float32 SIMD. The default run is one pass over the training prefix.
// The parameters and vocabulary are written to weights.bin. With -infer the
// program loads that file, draws several continuations, and prints the most
// probable.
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
	temp := flag.Float64("temp", 1, "sampling temperature")
	rollouts := flag.Int("rollouts", 8, "inference samples; the most probable is printed")
	infer := flag.Bool("infer", false, "load weights.bin and continue the prompt")
	flag.Parse()
	var err error
	if *infer {
		err = inferRun(*prompt, *genN, *rollouts, *temp, *seed)
	} else {
		err = run(*file, *prompt, *steps, *batch, *evalN, *every, *genN, *lr, *temp, *seed)
	}
	if err != nil {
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

	windows := corpus.Train - context
	if steps == 0 {
		steps = (windows + batch - 1) / batch
	}
	rng := rand.New(rand.NewSource(seed))
	m := newModel(len(corpus.Words), vecDim, context, hidden, rng)
	m.setUnigramBias(corpus)
	fmt.Printf("vectors %d  context %d  hidden %d  parameters %d\n", vecDim, context, hidden, m.parameters())
	fmt.Printf("forward N = row-normalized A, G = N Nᵀ, G2 = G^2, Y = A + G2 N, tanh, logits tied to word vectors\n")
	fmt.Printf("steps %d  batch %d  windows %d\n", steps, batch, windows)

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
	tr := newTrainer(m, float32(lr), nw)
	sc := newScratch(m)
	report := func(step int, train float64, ms float64) {
		nll := meanNLL(m, hold, sc)
		if len(content) == 0 {
			fmt.Printf("step %d holdout nll %.4f  ppl %.1f\n", step, nll, math.Exp(nll))
			return
		}
		nllC := meanNLL(m, content, sc)
		if step == 0 {
			fmt.Printf("step 0 holdout nll %.4f  ppl %.1f  content nll %.4f  ppl %.1f\n",
				nll, math.Exp(nll), nllC, math.Exp(nllC))
			return
		}
		fmt.Printf("step %d train %.4f  holdout nll %.4f  ppl %.1f  content nll %.4f  ppl %.1f  %.1fms/step\n",
			step, train, nll, math.Exp(nll), nllC, math.Exp(nllC), ms)
	}
	report(0, 0, 0)

	tick := time.Now()
	since := 0
	var trainSum float64
	for step := 1; step <= steps; step++ {
		loss := tr.step(corpus.batch(batch, context, rng))
		trainSum += float64(loss)
		since++
		if step%every == 0 || step == steps {
			el := time.Since(tick)
			report(step, trainSum/float64(since), float64(el.Milliseconds())/float64(since))
			tick = time.Now()
			since = 0
			trainSum = 0
		}
	}
	if err := saveWeights(weightsFile, m, corpus.Words); err != nil {
		return err
	}
	fmt.Printf("saved %s\n", weightsFile)
	if genN > 0 {
		text, _ := generate(m, corpus, prompt, genN, float32(temp), rng, sc)
		fmt.Println(text)
	}
	return nil
}

func inferRun(prompt string, genN, rollouts int, temp float64, seed int64) error {
	if genN < 0 {
		return fmt.Errorf("gen must be non-negative")
	}
	if rollouts < 1 {
		return fmt.Errorf("rollouts must be at least 1")
	}
	if !(temp > 0) {
		return fmt.Errorf("temperature must be positive")
	}
	path := weightsFile
	m, words, err := loadWeights(path)
	if err != nil && os.IsNotExist(err) {
		path = "../" + weightsFile
		m, words, err = loadWeights(path)
	}
	if err != nil {
		return err
	}
	fmt.Printf("loaded %s  parameters %d  vocab %d\n", path, m.parameters(), m.Vocab)
	if genN == 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(seed))
	text, logp := bestGenerate(m, corpusFromWords(words), prompt, genN, rollouts, float32(temp), rng, newScratch(m))
	fmt.Printf("logp %.2f  rollouts %d\n", logp, rollouts)
	fmt.Println(text)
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
		next := draw(sc.prob, temp, rng)
		logp -= float64(nllAt(sc.prob, next))
		ids = append(ids, next)
		words = append(words, mWord(c, next))
	}
	return strings.Join(words, " "), logp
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
