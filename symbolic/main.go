// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command symbolic prints the principal eigenvector of a matrix of strings.
//
// Each string is a strictly positive vector of character counts. A row is the
// sum of its strings. The Gram matrix is G = A Aᵀ, and repeated multiplication
// by G aligns a positive vector with the principal eigenvector of G.
//
//	go run ./symbolic
//	go run ./symbolic -file matrix.txt
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
)

func main() {
	file := flag.String("file", "", "matrix file, one row per line")
	steps := flag.Int("steps", 16, "multiplications by the Gram matrix")
	flag.Parse()
	rows, err := load(*file)
	if err != nil {
		fmt.Fprintf(os.Stderr, "symbolic: %s\n", err)
		os.Exit(1)
	}
	m, err := build(rows)
	if err != nil {
		fmt.Fprintf(os.Stderr, "symbolic: %s\n", err)
		os.Exit(1)
	}
	v := principal(m.g, *steps)
	fmt.Printf("rows %d  cols %d  alphabet %d  steps %d\n", len(m.rows), len(m.rows[0]), len(m.alphabet), *steps)
	if len(m.alphabet) == 0 {
		fmt.Println("alphabet (none)")
	} else {
		chars := make([]string, len(m.alphabet))
		for i, r := range m.alphabet {
			chars[i] = string(r)
		}
		fmt.Printf("alphabet %s\n", strings.Join(chars, " "))
	}
	fmt.Println("eigenvector of G = A Aᵀ")
	for i, row := range m.rows {
		fmt.Printf("% .6f  %s\n", v[i], strings.Join(row, " "))
	}
}

func load(path string) ([][]string, error) {
	if path == "" {
		return demo, nil
	}
	f, err := os.Open(path)
	if err != nil {
		alt := "../" + path
		f, err = os.Open(alt)
		if err != nil {
			return nil, err
		}
	}
	defer f.Close()
	return parse(f)
}

// demo is a small matrix whose rows are not the same bag of characters.
var demo = [][]string{
	{"king", "king", "henry"},
	{"henry", "war", "war"},
	{"fool", "fool", "fool"},
}
