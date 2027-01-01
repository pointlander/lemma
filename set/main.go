// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command set prints the principal eigenvector of a matrix of sets.
//
// The sum of two sets is their Minkowski sum, {a+b}. The product is their
// Minkowski product, {a*b}. G = A Aᵀ and the multiplications by G use only
// those two operations. Each step divides by the largest element so the
// vector records a direction.
//
//	go run ./set
//	go run ./set -file matrix.txt
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
)

func main() {
	file := flag.String("file", "", "matrix file, one row of sets per line")
	steps := flag.Int("steps", 8, "multiplications by the Gram matrix")
	flag.Parse()
	rows, err := load(*file)
	if err != nil {
		fmt.Fprintf(os.Stderr, "set: %s\n", err)
		os.Exit(1)
	}
	g, err := gram(rows)
	if err != nil {
		fmt.Fprintf(os.Stderr, "set: %s\n", err)
		os.Exit(1)
	}
	v, lambda, stable := eigenvector(g, *steps)
	state := "not stable"
	if stable {
		state = "stable"
	}
	fmt.Printf("rows %d  cols %d  steps %d  %s\n", len(rows), len(rows[0]), *steps, state)
	fmt.Println("Gram matrix G = A Aᵀ")
	for _, row := range g {
		fmt.Println(joinSets(row))
	}
	if stable {
		fmt.Printf("eigenvalue %s\n", lambda)
	}
	fmt.Println("eigenvector")
	for i := range rows {
		fmt.Printf("%s  %s\n", v[i], joinSets(rows[i]))
	}
}

func joinSets(row []set) string {
	parts := make([]string, len(row))
	for i, s := range row {
		parts[i] = s.String()
	}
	return strings.Join(parts, "  ")
}

func load(path string) ([][]set, error) {
	if path == "" {
		return parse(strings.NewReader(demo))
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

// demo repeats one row. Every Gram entry is the same set, so the all-ones
// vector is an eigenvector. The eigenvalue is that set added to itself.
const demo = "{1,2} {1}\n{1,2} {1}\n"
