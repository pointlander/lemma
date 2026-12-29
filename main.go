// Copyright 2025 The Lemma Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"archive/zip"
	"bytes"
	"embed"
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"math"
	"math/cmplx"
	"math/rand"
	"os"
	"strconv"
	"text/tabwriter"

	"gonum.org/v1/gonum/mat"
)

//go:embed iris.zip
var Iris embed.FS

// Fisher is the fisher iris data
type Fisher struct {
	Measures []float64
	Label    string
	Cluster  int
	Index    int
}

// Labels maps iris labels to ints
var Labels = map[string]int{
	"Iris-setosa":     0,
	"Iris-versicolor": 1,
	"Iris-virginica":  2,
}

// Inverse is the labels inverse map
var Inverse = [3]string{
	"Iris-setosa",
	"Iris-versicolor",
	"Iris-virginica",
}

// Load loads the iris data set
func Load() []Fisher {
	file, err := Iris.Open("iris.zip")
	if err != nil {
		panic(err)
	}
	defer file.Close()

	data, err := io.ReadAll(file)
	if err != nil {
		panic(err)
	}

	fisher := make([]Fisher, 0, 8)
	reader, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		panic(err)
	}
	for _, f := range reader.File {
		if f.Name == "iris.data" {
			iris, err := f.Open()
			if err != nil {
				panic(err)
			}
			reader := csv.NewReader(iris)
			data, err := reader.ReadAll()
			if err != nil {
				panic(err)
			}
			for i, item := range data {
				record := Fisher{
					Measures: make([]float64, 4),
					Label:    item[4],
					Index:    i,
				}
				for ii := range item[:4] {
					f, err := strconv.ParseFloat(item[ii], 64)
					if err != nil {
						panic(err)
					}
					record.Measures[ii] = f
				}
				fisher = append(fisher, record)
			}
			iris.Close()
		}
	}
	return fisher
}

// Random generates a random iris data set
func Random(seed int64) []Fisher {
	fisher, rng := make([]Fisher, 150), rand.New(rand.NewSource(seed))
	for i := range fisher {
		fisher[i].Measures = make([]float64, 4)
		for ii := range fisher[i].Measures {
			fisher[i].Measures[ii] = rng.Float64()
		}
		fisher[i].Label = fmt.Sprintf("%d", i)
		fisher[i].Index = i
	}
	return fisher
}

var (
	// FlagEigen is which vector is used
	FlagEigen = flag.Int("eigen", 0, "which vector is used")
	// FlagAttention is which vector is used
	FlagAttention = flag.Int("attention", 0, "which vector is used")
)

func main() {
	flag.Parse()

	const (
		// S is the scaling factor for the softmax
		S = 1.0 - 1e-300
	)

	softmax := func(values []float64) {
		max := 0.0
		for _, v := range values {
			if v > max {
				max = v
			}
		}
		s := max * S
		sum := 0.0
		for j, value := range values {
			values[j] = math.Exp(value - s)
			sum += values[j]
		}
		for j, value := range values {
			values[j] = value / sum
		}
	}

	dot := func(a, b []float64) float64 {
		x := 0.0
		for i, value := range a {
			x += value * b[i]
		}
		return x
	}

	abs := func(a []float64) float64 {
		return math.Sqrt(dot(a, a))
	}

	cs := func(a, b []float64) float64 {
		ab := dot(a, b)
		aa := dot(a, a)
		bb := dot(b, b)
		if aa <= 0 {
			return 0
		}
		if bb <= 0 {
			return 0
		}
		return ab / (math.Sqrt(aa) * math.Sqrt(bb))
	}

	type Result struct {
		CosineSimilarity       float64
		EigenValue             float64
		MagnitudeEigenvector   float64
		MagnitudeSelfAttention float64
	}
	process := func(iris []Fisher, sm bool) Result {
		data := make([]float64, 0, 4*len(iris))
		for _, value := range iris {
			//n := dot(value.Measures, value.Measures)
			//n = math.Sqrt(n)
			/*for _, value := range value.Measures {
				data = append(data, value/n)
			}*/
			data = append(data, value.Measures...)
		}
		// self attention
		a := mat.NewDense(len(iris), 4, data)
		adj := mat.NewDense(len(iris), len(iris), nil)
		adj.Mul(a, a.T())
		cp := mat.NewDense(len(iris), len(iris), nil)
		cp.Copy(adj)
		for r := range len(iris) {
			row := make([]float64, len(iris))
			for ii := range row {
				row[ii] = cp.At(r, ii)
			}
			if sm {
				softmax(row)
			}
			cp.SetRow(r, row)
		}
		x := mat.NewDense(len(iris), 4, nil)
		x.Mul(cp, a)
		// eigenvector
		var eig mat.Eigen
		ok := eig.Factorize(adj, mat.EigenRight)
		if !ok {
			panic("Eigenvalue decomposition failed.")
		}
		eigenvectors := mat.NewCDense(len(iris), len(iris), nil)
		eig.VectorsTo(eigenvectors)
		i, j := make([]float64, 0, len(iris)), make([]float64, 0, len(iris))
		for r := range len(iris) {
			i = append(i, cmplx.Abs(eigenvectors.At(r, *FlagEigen)))
			j = append(j, x.At(r, *FlagAttention))
		}
		values := eig.Values(nil)
		return Result{
			CosineSimilarity:       cs(i, j),
			EigenValue:             cmplx.Abs(values[0]),
			MagnitudeEigenvector:   abs(i),
			MagnitudeSelfAttention: abs(j),
		}
	}

	results, iris, count1, count2 := []Result{}, Load(), 0, 0

	// test with softmax
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 1, ' ', 0)
	fmt.Fprintf(w, "|eigenvalue\t|mag eigenvector\t|mag self attention\t|cosine similarity (with softmax)|\n")
	fmt.Fprintf(w, "| -----------: \t| -----------: \t| -----------: \t| -----------: \t|\n")
	result := process(iris, true)
	if result.CosineSimilarity < .95 {
		count1++
	}
	results = append(results, result)
	for i := range 128 {
		iris := Random(int64(i + 1))
		result := process(iris, true)
		if result.CosineSimilarity < .95 {
			count1++
		}
		results = append(results, result)
	}
	for _, value := range results {
		fmt.Fprintf(w, "|%f\t|%f\t|%f\t|%f|\n", value.EigenValue, value.MagnitudeEigenvector, value.MagnitudeSelfAttention, value.CosineSimilarity)
	}
	fmt.Fprintln(w)

	// test without softmax
	results = []Result{}
	fmt.Fprintf(w, "|eigenvalue\t|mag eigenvector\t|mag self attention\t|cosine similarity (without softmax)|\n")
	fmt.Fprintf(w, "| -----------: \t| -----------: \t| -----------: \t| -----------: \t|\n")
	result = process(iris, false)
	if result.CosineSimilarity < .99 {
		count2++
	}
	results = append(results, result)
	for i := range 128 {
		iris := Random(int64(i + 1))
		result := process(iris, false)
		if result.CosineSimilarity < .99 {
			count2++
		}
		results = append(results, result)
	}
	for _, value := range results {
		fmt.Fprintf(w, "|%f\t|%f\t|%f\t|%f|\n", value.EigenValue, value.MagnitudeEigenvector, value.MagnitudeSelfAttention, value.CosineSimilarity)
	}
	w.Flush()
	fmt.Println()
	fmt.Printf("%d/129 outside of cosine similarity of .95 (with softmax)\n", count1)
	fmt.Printf("%d/129 outside of cosine similarity of .99 (without softmax)\n", count2)

	// Repeated multiplication by G. cur starts as G = A Aᵀ and becomes G^k.
	// G^k A is the softmax-free attention product with the Gram matrix multiplied by itself.
	type iterRow struct {
		eigen float64
		magV  float64
		mag   []float64
		cosP  []float64
		cosN  []float64
	}
	steps := []int{0, 1, 2, 4, 8, 16}
	iterate := func(set []Fisher) iterRow {
		n := len(set)
		data := make([]float64, 0, 4*n)
		for _, value := range set {
			data = append(data, value.Measures...)
		}
		a := mat.NewDense(n, 4, data)
		adj := mat.NewDense(n, n, nil)
		adj.Mul(a, a.T())

		sym := mat.NewSymDense(n, nil)
		for r := range n {
			for c := r; c < n; c++ {
				sym.SetSym(r, c, adj.At(r, c))
			}
		}
		var es mat.EigenSym
		if !es.Factorize(sym, true) {
			panic("Eigenvalue decomposition failed.")
		}
		var vectors mat.Dense
		es.VectorsTo(&vectors)
		values := es.Values(nil)
		principal := make([]float64, n)
		next := make([]float64, n)
		for r := range n {
			principal[r] = vectors.At(r, n-1)
			next[r] = vectors.At(r, n-2)
		}
		column := make([]float64, n)
		for r := range n {
			column[r] = a.At(r, *FlagAttention)
		}
		// The Perron vector is positive. Flip the computed vector onto that ray.
		if dot(principal, column) < 0 {
			for r := range principal {
				principal[r] = -principal[r]
			}
		}

		row := iterRow{
			eigen: values[n-1],
			magV:  abs(principal),
			mag:   make([]float64, len(steps)),
			cosP:  make([]float64, len(steps)),
			cosN:  make([]float64, len(steps)),
		}
		record := func(i int, v []float64) {
			row.mag[i] = abs(v)
			row.cosP[i] = cs(principal, v)
			row.cosN[i] = cs(next, v)
		}
		record(0, column)

		cur := mat.NewDense(n, n, nil)
		cur.Copy(adj)
		nxt := mat.NewDense(n, n, nil)
		prod := mat.NewDense(n, 4, nil)
		stepIndex := 1
		for step := 1; step <= steps[len(steps)-1]; step++ {
			if step > 1 {
				nxt.Mul(cur, adj)
				cur, nxt = nxt, cur
			}
			if stepIndex < len(steps) && step == steps[stepIndex] {
				prod.Mul(cur, a)
				v := make([]float64, n)
				for r := range n {
					v[r] = prod.At(r, *FlagAttention)
				}
				record(stepIndex, v)
				stepIndex++
			}
		}
		return row
	}

	sets := make([][]Fisher, 0, 129)
	sets = append(sets, iris)
	for i := range 128 {
		sets = append(sets, Random(int64(i+1)))
	}
	outside := make([]int, len(steps))
	minCos := make([]float64, len(steps))
	maxNext := make([]float64, len(steps))
	for i := range minCos {
		minCos[i] = 1
	}
	fmt.Println()
	w = tabwriter.NewWriter(os.Stdout, 0, 0, 1, ' ', 0)
	fmt.Fprintf(w, "|k\t|eigenvalue\t|mag eigenvector\t|mag G^k a\t|cosine principal\t|cosine next|\n")
	fmt.Fprintf(w, "| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t|\n")
	irisRow := iterate(iris)
	for i, step := range steps {
		fmt.Fprintf(w, "|%d\t|%f\t|%f\t|%.6e\t|%.12f\t|%.6e|\n",
			step, irisRow.eigen, irisRow.magV, irisRow.mag[i], irisRow.cosP[i], irisRow.cosN[i])
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "|eigenvalue\t|mag eigenvector\t|mag G^1 a\t|mag G^16 a\t|cosine k=0\t|cosine k=1\t|cosine k=2\t|cosine k=4\t|cosine k=8\t|cosine k=16\t|next k=0\t|next k=16|\n")
	fmt.Fprintf(w, "| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t| -----------: \t|\n")
	for _, set := range sets {
		row := iterate(set)
		for i := range steps {
			if row.cosP[i] < .99 {
				outside[i]++
			}
			if row.cosP[i] < minCos[i] {
				minCos[i] = row.cosP[i]
			}
			if math.Abs(row.cosN[i]) > maxNext[i] {
				maxNext[i] = math.Abs(row.cosN[i])
			}
		}
		fmt.Fprintf(w, "|%f\t|%f\t|%.6e\t|%.6e\t|%.12f\t|%.12f\t|%.12f\t|%.12f\t|%.12f\t|%.12f\t|%.6e\t|%.6e|\n",
			row.eigen, row.magV, row.mag[1], row.mag[5],
			row.cosP[0], row.cosP[1], row.cosP[2], row.cosP[3], row.cosP[4], row.cosP[5],
			row.cosN[0], row.cosN[5])
	}
	w.Flush()
	fmt.Println()
	for i, step := range steps {
		fmt.Printf("%d/129 outside of cosine similarity of .99 for G^%d (min cosine %.12f, max abs cosine with the next eigenvector %.6e)\n",
			outside[i], step, minCos[i], maxNext[i])
	}
}
