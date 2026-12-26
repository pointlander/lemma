# Lemma

Lean 4 proof that transform-free, softmax-free self-attention computes the principal eigenvector of the sample Gram matrix. The statement and the surrounding experiment are in the repository [README](../README.md#proof).

The development uses Lean 4.37.1 and mathlib v4.37.1. From this directory:

```sh
lake exe cache get
lake build Lemma
```

The proof is `Lemma/Attention.lean`.
