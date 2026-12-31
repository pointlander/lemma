// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

const weightsFile = "weights.bin"

const (
	weightsMagic   = "lemma-lm"
	weightsVersion = 1
)

// saveWeights writes the parameter tensors and the vocabulary.
// The tensors are Emb, W1, B1, Wp, Bp, and B2, in that order.
func saveWeights(path string, m *Model, words []string) error {
	if len(words) != m.Vocab {
		return fmt.Errorf("%s: %d words for vocab %d", path, len(words), m.Vocab)
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	ok := false
	defer func() {
		if !ok {
			os.Remove(tmp)
		}
	}()
	w := bufio.NewWriter(f)
	if err := writeWeights(w, m, words); err != nil {
		f.Close()
		return err
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	ok = true
	return nil
}

func writeWeights(w io.Writer, m *Model, words []string) error {
	if _, err := io.WriteString(w, weightsMagic); err != nil {
		return err
	}
	hdr := []uint32{weightsVersion, uint32(m.Vocab), uint32(m.Dim), uint32(m.Ctx), uint32(m.Hidden)}
	if err := binary.Write(w, binary.LittleEndian, hdr); err != nil {
		return err
	}
	for _, t := range m.tensors() {
		if err := binary.Write(w, binary.LittleEndian, t); err != nil {
			return err
		}
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(len(words))); err != nil {
		return err
	}
	for _, word := range words {
		b := []byte(word)
		if err := binary.Write(w, binary.LittleEndian, uint32(len(b))); err != nil {
			return err
		}
		if _, err := w.Write(b); err != nil {
			return err
		}
	}
	return nil
}

// openWeights loads weights.bin from the working directory, or from the
// parent directory when the file is not there.
func openWeights() (*Model, []string, string, error) {
	m, words, err := loadWeights(weightsFile)
	if err == nil {
		return m, words, weightsFile, nil
	}
	if !os.IsNotExist(err) {
		return nil, nil, "", err
	}
	alt := "../" + weightsFile
	m, words, err2 := loadWeights(alt)
	if err2 == nil {
		return m, words, alt, nil
	}
	if !os.IsNotExist(err2) {
		return nil, nil, "", err2
	}
	return nil, nil, "", err
}

// loadWeights reads a file written by saveWeights.
func loadWeights(path string) (*Model, []string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	return readWeights(bufio.NewReader(f), path)
}

func readWeights(r io.Reader, path string) (*Model, []string, error) {
	magic := make([]byte, len(weightsMagic))
	if _, err := io.ReadFull(r, magic); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	if string(magic) != weightsMagic {
		return nil, nil, fmt.Errorf("%s: bad magic", path)
	}
	var hdr [5]uint32
	if err := binary.Read(r, binary.LittleEndian, &hdr); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	if hdr[0] != weightsVersion {
		return nil, nil, fmt.Errorf("%s: version %d", path, hdr[0])
	}
	vocab, dim, ctx, hidden := int(hdr[1]), int(hdr[2]), int(hdr[3]), int(hdr[4])
	if !modelShapeOK(vocab, dim, ctx, hidden) {
		return nil, nil, fmt.Errorf("%s: shape %d %d %d %d", path, vocab, dim, ctx, hidden)
	}
	m := allocModel(vocab, dim, ctx, hidden)
	for _, t := range m.tensors() {
		if err := binary.Read(r, binary.LittleEndian, t); err != nil {
			return nil, nil, fmt.Errorf("%s: %w", path, err)
		}
	}
	var n uint32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	if int(n) != vocab {
		return nil, nil, fmt.Errorf("%s: %d words for vocab %d", path, n, vocab)
	}
	words := make([]string, vocab)
	for i := range words {
		var nb uint32
		if err := binary.Read(r, binary.LittleEndian, &nb); err != nil {
			return nil, nil, fmt.Errorf("%s: %w", path, err)
		}
		if nb > 1<<20 {
			return nil, nil, fmt.Errorf("%s: word %d is %d bytes", path, i, nb)
		}
		b := make([]byte, nb)
		if _, err := io.ReadFull(r, b); err != nil {
			return nil, nil, fmt.Errorf("%s: %w", path, err)
		}
		words[i] = string(b)
	}
	return m, words, nil
}

func modelShapeOK(vocab, dim, ctx, hidden int) bool {
	if vocab < 1 || dim < 1 || ctx < 1 || hidden < 1 {
		return false
	}
	if vocab > 1<<24 || dim > 1<<12 || ctx > 1<<12 || hidden > 1<<16 {
		return false
	}
	if vocab > math.MaxInt/dim || hidden > math.MaxInt/(ctx*dim) {
		return false
	}
	return true
}

// corpusFromWords builds the index inference needs to encode a prompt.
func corpusFromWords(words []string) *Corpus {
	c := &Corpus{Words: words, Index: make(map[string]int, len(words))}
	for i, w := range words {
		c.Index[w] = i
	}
	return c
}
