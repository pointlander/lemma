// Copyright 2026 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Command sets clusters the Fisher iris measurements by a Minkowski embedding.
//
// Each measurement is stored as an integer number of tenths of a centimeter.
// The embedding of one flower is the set
//
//	({0, sepal length} ⊕ {0, sepal width}) ⊗ ({0, petal length} ⊕ {0, petal width})
//
// where ⊕ is Minkowski addition and ⊗ is Minkowski multiplication. Clustering
// is k-medoids under the 1-Wasserstein distance between those sets. The
// species names are not an input to the clustering. They are only counted
// afterwards.
//
//	go run ./sets
//	go run ./sets -file iris.zip
package main

import (
	"archive/zip"
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

func main() {
	file := flag.String("file", "", "iris zip file (default iris.zip)")
	k := flag.Int("k", 3, "number of clusters")
	flag.Parse()
	flowers, err := load(*file)
	if err != nil {
		fmt.Fprintf(os.Stderr, "sets: %s\n", err)
		os.Exit(1)
	}
	medoids, assign, err := cluster(flowers, *k)
	if err != nil {
		fmt.Fprintf(os.Stderr, "sets: %s\n", err)
		os.Exit(1)
	}
	report(flowers, medoids, assign)
}

type flower struct {
	tenths [4]int64
	label  string
}

func cluster(flowers []flower, k int) (medoids []int, assign []int, err error) {
	embs := make([]set, len(flowers))
	for i, f := range flowers {
		embs[i] = embed(f.tenths)
	}
	return kMedoids(distances(embs), k)
}

func report(flowers []flower, medoids []int, assign []int) {
	labels := labelOrder(flowers)
	order := make([]int, len(medoids))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		return medoids[order[a]] < medoids[order[b]]
	})
	matched := 0
	fmt.Printf("samples %d  clusters %d\n", len(flowers), len(medoids))
	fmt.Println("measurements are tenths of a centimeter")
	fmt.Println("embedding ({0, sepal length} ⊕ {0, sepal width}) ⊗ ({0, petal length} ⊕ {0, petal width})")
	for _, c := range order {
		counts := make([]int, len(labels))
		n := 0
		for i, a := range assign {
			if a != c {
				continue
			}
			n++
			counts[labelIndex(labels, flowers[i].label)]++
		}
		best := 0
		for _, count := range counts {
			if count > best {
				best = count
			}
		}
		matched += best
		fmt.Printf("cluster medoid %d  n=%d  %s\n", medoids[c], n, flowers[medoids[c]].label)
		for i, label := range labels {
			fmt.Printf("  %s %d\n", label, counts[i])
		}
		fmt.Printf("  %s\n", embed(flowers[medoids[c]].tenths))
	}
	fmt.Printf("purity %d/%d\n", matched, len(flowers))
}

func labelOrder(flowers []flower) []string {
	known := []string{"Iris-setosa", "Iris-versicolor", "Iris-virginica"}
	have := map[string]bool{}
	for _, f := range flowers {
		have[f.label] = true
	}
	var labels []string
	for _, label := range known {
		if have[label] {
			labels = append(labels, label)
			delete(have, label)
		}
	}
	extra := make([]string, 0, len(have))
	for label := range have {
		extra = append(extra, label)
	}
	sort.Strings(extra)
	return append(labels, extra...)
}

func labelIndex(labels []string, label string) int {
	for i, name := range labels {
		if name == label {
			return i
		}
	}
	return 0
}

func load(path string) ([]flower, error) {
	names := []string{"iris.zip", "../iris.zip"}
	if path != "" {
		names = []string{path, "../" + path}
	}
	var first error
	for _, name := range names {
		z, err := zip.OpenReader(name)
		if err != nil {
			if first == nil {
				first = err
			}
			continue
		}
		flowers, err := readIris(z)
		z.Close()
		if err != nil {
			return nil, err
		}
		return flowers, nil
	}
	return nil, first
}

func readIris(z *zip.ReadCloser) ([]flower, error) {
	var data *zip.File
	for _, f := range z.File {
		if f.Name == "iris.data" || strings.HasSuffix(f.Name, "/iris.data") {
			data = f
			break
		}
	}
	if data == nil {
		return nil, fmt.Errorf("iris.data not found")
	}
	rc, err := data.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	r := csv.NewReader(rc)
	r.FieldsPerRecord = -1
	var flowers []flower
	line := 0
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		line++
		if err != nil {
			return nil, err
		}
		if len(rec) == 0 || (len(rec) == 1 && strings.TrimSpace(rec[0]) == "") {
			continue
		}
		if len(rec) < 5 {
			return nil, fmt.Errorf("line %d: want 4 measurements and a label", line)
		}
		var tenths [4]int64
		for i := 0; i < 4; i++ {
			v, err := parseTenths(rec[i])
			if err != nil {
				return nil, fmt.Errorf("line %d: %s", line, err)
			}
			tenths[i] = v
		}
		flowers = append(flowers, flower{tenths: tenths, label: strings.TrimSpace(rec[4])})
	}
	if len(flowers) == 0 {
		return nil, fmt.Errorf("no rows")
	}
	return flowers, nil
}

func parseTenths(s string) (int64, error) {
	s = strings.TrimSpace(s)
	whole, frac, ok := strings.Cut(s, ".")
	if !ok {
		frac = "0"
	}
	if whole == "" || len(frac) != 1 || strings.HasPrefix(s, "-") {
		return 0, fmt.Errorf("bad measurement %q", s)
	}
	w, err := strconv.ParseInt(whole, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("bad measurement %q", s)
	}
	if frac[0] < '0' || frac[0] > '9' {
		return 0, fmt.Errorf("bad measurement %q", s)
	}
	return w*10 + int64(frac[0]-'0'), nil
}

func errK(k, n int) error {
	return fmt.Errorf("k=%d is outside 1..%d", k, n)
}
