// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command symbolic prints the principal eigenvector of a matrix of strings.
//
// The product of two strings is concatenation. The sum is the longer string,
// or the lexicographically larger one when the lengths match. G = A Aᵀ and
// the eigenvector are computed with those operations alone.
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
	flag.Parse()
	rows, err := load(*file)
	if err != nil {
		fmt.Fprintf(os.Stderr, "symbolic: %s\n", err)
		os.Exit(1)
	}
	g, err := gram(rows)
	if err != nil {
		fmt.Fprintf(os.Stderr, "symbolic: %s\n", err)
		os.Exit(1)
	}
	v, s := eigenvector(g)
	fmt.Printf("rows %d  cols %d\n", len(rows), len(rows[0]))
	fmt.Println("Gram matrix G = A Aᵀ")
	for _, row := range g {
		fmt.Println(strings.Join(row, "  "))
	}
	fmt.Println("eigenvector")
	for i, row := range rows {
		fmt.Printf("%s  -> %d  %s\n", v[i], s[i], strings.Join(row, " "))
	}
}

func load(path string) ([][]string, error) {
	if path == "" {
		return demo, nil
	}
	f, err := os.Open(path)
	if err != nil {
		f, err = os.Open("../" + path)
		if err != nil {
			return nil, err
		}
	}
	defer f.Close()
	return parse(f)
}

// demo is a small matrix whose rows are different strings.
var demo = [][]string{
	{"king", "king", "henry"},
	{"henry", "war", "war"},
	{"fool", "fool", "fool"},
}
