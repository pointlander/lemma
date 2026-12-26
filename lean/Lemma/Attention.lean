/-
Self-attention without input transforms and without softmax computes the
principal eigenvector of the sample Gram matrix.

`main.go` builds a sample matrix `A` whose rows are positive vectors, the
Gram matrix `G = A * Aᵀ`, and the product `G * A`. Column `c` of that product
is `G` applied to column `c` of `A`. No query, key, or value matrix is
inserted, and this is the branch with softmax turned off.

* `G` is symmetric, positive semidefinite, and entrywise positive.
* Its largest eigenvalue is therefore simple and has a strictly positive unit
  eigenvector `v`.
* Multiplication by `G` is one step of the power method. The squared cosine
  with `v` does not decrease, and the normalized iterates converge to `v`.
* Every positive column of `A` has a positive component along `v`, so every
  feature's attention output converges to that same eigenvector.
* An eigenvector for any smaller eigenvalue is orthogonal to `v`, so those
  iterates become orthogonal to it.
* When `A` has a single column, one multiplication is already a positive
  multiple of `v`. The direction agrees and the magnitude does not.
-/

module

import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Tactic.Field
import Mathlib.Topology.Algebra.GroupWithZero
import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Topology.Algebra.Monoid

namespace Lemma

open Matrix WithLp Finset Filter
open scoped BigOperators

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]

/-! ### What the program computes -/

/-- Sample Gram matrix. Entry `(i, j)` is the dot product of rows `i` and `j`. -/
def gram (A : Matrix ι κ ℝ) : Matrix ι ι ℝ :=
  A * Aᵀ

/-- Feature `c` across samples. -/
def column (A : Matrix ι κ ℝ) (c : κ) : ι → ℝ :=
  fun i => A i c

/-- Transform-free, softmax-free attention on feature `c`: column `c` of `G * A`. -/
def attention (A : Matrix ι κ ℝ) (c : κ) : ι → ℝ :=
  gram A *ᵥ column A c

/-- Squared cosine, the square of the similarity reported in the README. -/
noncomputable def cosineSq (x y : ι → ℝ) : ℝ :=
  (x ⬝ᵥ y) ^ 2 / ((x ⬝ᵥ x) * (y ⬝ᵥ y))

/-- Cosine similarity, as computed by `cs` in `main.go`. -/
noncomputable def cosine (x y : ι → ℝ) : ℝ :=
  (x ⬝ᵥ y) / (Real.sqrt (x ⬝ᵥ x) * Real.sqrt (y ⬝ᵥ y))

lemma gram_apply (A : Matrix ι κ ℝ) (i j : ι) :
    gram A i j = ∑ k, A i k * A j k := by
  simp [gram, Matrix.mul_apply, Matrix.transpose_apply]

lemma gram_isHermitian (A : Matrix ι κ ℝ) : (gram A).IsHermitian := by
  simpa [gram, conjTranspose_eq_transpose_of_trivial] using
    isHermitian_mul_conjTranspose_self A

lemma gram_pos {A : Matrix ι κ ℝ} [Nonempty κ] (hA : ∀ i k, 0 < A i k) (i j : ι) :
    0 < gram A i j := by
  rw [gram_apply]
  exact sum_pos (fun k _ => mul_pos (hA i k) (hA j k)) univ_nonempty

lemma column_pos {A : Matrix ι κ ℝ} (hA : ∀ i k, 0 < A i k) (c : κ) (i : ι) :
    0 < column A c i :=
  hA i c

/-! ### Eigen-coordinates -/

variable {G : Matrix ι ι ℝ} (hG : G.IsHermitian)

noncomputable def eigVec (i : ι) : ι → ℝ :=
  (hG.eigenvectorBasis i).ofLp

noncomputable def coord (x : ι → ℝ) (i : ι) : ℝ :=
  eigVec hG i ⬝ᵥ x

lemma coord_eq_repr (x : ι → ℝ) (i : ι) :
    hG.eigenvectorBasis.repr (toLp 2 x) i = coord hG x i := by
  rw [OrthonormalBasis.repr_apply_apply, EuclideanSpace.inner_eq_star_dotProduct]
  simp [coord, eigVec, star_trivial, dotProduct_comm]

lemma eigVec_normSq (i : ι) : eigVec hG i ⬝ᵥ eigVec hG i = 1 := by
  have h := hG.eigenvectorBasis.inner_eq_one i
  rw [EuclideanSpace.inner_eq_star_dotProduct] at h
  simpa [eigVec, star_trivial, dotProduct_comm] using h

lemma eigVec_dot_eigVec (i j : ι) :
    eigVec hG i ⬝ᵥ eigVec hG j = if i = j then (1 : ℝ) else 0 := by
  by_cases hij : i = j
  · simp [hij, eigVec_normSq]
  · have h0 := hG.eigenvectorBasis.inner_eq_zero hij
    rw [EuclideanSpace.inner_eq_star_dotProduct] at h0
    simpa [eigVec, star_trivial, dotProduct_comm, hij] using h0

lemma coord_eigVec (i j : ι) :
    coord hG (eigVec hG i) j = if i = j then (1 : ℝ) else 0 := by
  rw [coord, eigVec_dot_eigVec]
  simp [eq_comm]

lemma expand (x : ι → ℝ) : x = ∑ i, coord hG x i • eigVec hG i := by
  have hsum := hG.eigenvectorBasis.sum_repr (toLp 2 x)
  apply_fun ofLp at hsum
  simpa [coord_eq_repr, eigVec, ofLp_sum, ofLp_smul, ofLp_toLp] using hsum.symm

lemma dot_eq_sum_coord (x y : ι → ℝ) :
    x ⬝ᵥ y = ∑ i, coord hG x i * coord hG y i := by
  conv_lhs => rw [expand hG y]
  rw [dotProduct_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [dotProduct_smul, smul_eq_mul, dotProduct_comm x (eigVec hG i), ← coord, mul_comm]

lemma normSq_eq (x : ι → ℝ) : x ⬝ᵥ x = ∑ i, coord hG x i ^ 2 := by
  rw [dot_eq_sum_coord hG x x]
  simp [sq]

lemma normSq_pos {x : ι → ℝ} (hx : x ≠ 0) : 0 < x ⬝ᵥ x := by
  have hnn : 0 ≤ x ⬝ᵥ x := sum_nonneg fun _ _ => mul_self_nonneg _
  exact lt_of_le_of_ne hnn fun h => hx (dotProduct_self_eq_zero.mp h.symm)

lemma coord_smul (c : ℝ) (x : ι → ℝ) (i : ι) :
    coord hG (c • x) i = c * coord hG x i := by
  simp [coord, dotProduct_smul, smul_eq_mul]

lemma coord_mulVec (x : ι → ℝ) (i : ι) :
    coord hG (G *ᵥ x) i = hG.eigenvalues i * coord hG x i := by
  have hmul : G *ᵥ eigVec hG i = hG.eigenvalues i • eigVec hG i := by
    simpa [eigVec] using hG.mulVec_eigenvectorBasis i
  have hcomm : eigVec hG i ⬝ᵥ G *ᵥ x = x ⬝ᵥ G *ᵥ eigVec hG i :=
    hG.isSymm.dotProduct_mulVec_comm
  rw [coord, hcomm, hmul, dotProduct_smul, smul_eq_mul, dotProduct_comm, ← coord]

lemma coord_pow (k : ℕ) (x : ι → ℝ) (i : ι) :
    coord hG ((G ^ k) *ᵥ x) i = hG.eigenvalues i ^ k * coord hG x i := by
  induction k generalizing x with
  | zero => simp [coord]
  | succ k ih =>
    rw [pow_succ', ← Matrix.mulVec_mulVec, coord_mulVec, ih, pow_succ', mul_assoc]

lemma eq_of_coord {x y : ι → ℝ} (h : ∀ i, coord hG x i = coord hG y i) : x = y := by
  rw [expand hG x, expand hG y]
  simp [h]

lemma normSq_abs (v : ι → ℝ) :
    (fun i => |v i|) ⬝ᵥ (fun i => |v i|) = v ⬝ᵥ v := by
  simp only [dotProduct]
  refine sum_congr rfl fun i _ => ?_
  rw [← sq, ← sq, sq_abs]

lemma quadForm_eq (x : ι → ℝ) :
    x ⬝ᵥ G *ᵥ x = ∑ i, hG.eigenvalues i * coord hG x i ^ 2 := by
  rw [dot_eq_sum_coord hG x (G *ᵥ x)]
  refine sum_congr rfl fun i _ => ?_
  rw [coord_mulVec]
  ring

/-! ### Principal eigenvector of a positive symmetric matrix -/

variable [Nonempty ι]

noncomputable def principalIndex : ι :=
  (Fintype.equivOfCardEq (Fintype.card_fin (Fintype.card ι))) ⟨0, Fintype.card_pos⟩

noncomputable def positivePrincipal : ι → ℝ :=
  fun i => |eigVec hG principalIndex i|

lemma eigenvalues_le_principal (i : ι) :
    hG.eigenvalues i ≤ hG.eigenvalues principalIndex := by
  unfold Matrix.IsHermitian.eigenvalues principalIndex
  simpa using hG.eigenvalues₀_antitone (Fin.zero_le _)

lemma eigenvalues_nonneg_of_gram (A : Matrix ι κ ℝ) (i : ι) :
    0 ≤ (gram_isHermitian A).eigenvalues i := by
  simpa [gram, conjTranspose_eq_transpose_of_trivial] using
    eigenvalues_self_mul_conjTranspose_nonneg A i

lemma dot_mulVec_abs_ge {v : ι → ℝ} (h0 : ∀ i j, 0 ≤ G i j) :
    v ⬝ᵥ G *ᵥ v ≤ (fun i => |v i|) ⬝ᵥ G *ᵥ fun i => |v i| := by
  rw [dot_mulVec_eq_sum_sum, dot_mulVec_eq_sum_sum]
  refine sum_le_sum fun j _ => sum_le_sum fun i _ => ?_
  have hmul : v i * v j ≤ |v i| * |v j| := by
    simpa [abs_mul] using le_abs_self (v i * v j)
  calc
    v i * G i j * v j = G i j * (v i * v j) := by ring
    _ ≤ G i j * (|v i| * |v j|) := mul_le_mul_of_nonneg_left hmul (h0 i j)
    _ = |v i| * G i j * |v j| := by ring

lemma rayleigh_le (x : ι → ℝ) :
    x ⬝ᵥ G *ᵥ x ≤ hG.eigenvalues principalIndex * (x ⬝ᵥ x) := by
  rw [quadForm_eq hG, normSq_eq hG, Finset.mul_sum]
  refine sum_le_sum fun i _ => ?_
  exact mul_le_mul_of_nonneg_right (eigenvalues_le_principal hG i) (sq_nonneg _)

private lemma sum_eq_of_le_of_sum_eq {s : Finset ι} {f g : ι → ℝ}
    (hle : ∀ i ∈ s, f i ≤ g i) (hsum : ∑ i ∈ s, f i = ∑ i ∈ s, g i) :
    ∀ i ∈ s, f i = g i := by
  have hdiff : ∑ i ∈ s, (g i - f i) = 0 := by rw [sum_sub_distrib, hsum, sub_self]
  have hnn : ∀ i ∈ s, 0 ≤ g i - f i := fun i hi => sub_nonneg.mpr (hle i hi)
  have hz := (sum_eq_zero_iff_of_nonneg hnn).mp hdiff
  intro i hi
  exact (sub_eq_zero.mp (hz i hi)).symm

lemma positivePrincipal_normSq : positivePrincipal hG ⬝ᵥ positivePrincipal hG = 1 := by
  unfold positivePrincipal
  rw [normSq_abs, eigVec_normSq]

lemma coord_abs_vanish_off_top (h0 : ∀ i j, 0 ≤ G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) {i : ι}
    (hi : hG.eigenvalues i ≠ hG.eigenvalues principalIndex) :
    coord hG (positivePrincipal hG) i = 0 := by
  set lamp := hG.eigenvalues principalIndex
  set u := positivePrincipal hG
  set v := eigVec hG principalIndex
  have hvG : v ⬝ᵥ G *ᵥ v = lamp := by
    rw [quadForm_eq hG v]
    rw [sum_eq_single principalIndex]
    · simp [coord_eigVec, v, lamp]
    · intro j _ hj
      have : coord hG v j = 0 := by simp [coord_eigVec, v, Ne.symm hj]
      simp [this]
    · simp
  have hge : lamp ≤ u ⬝ᵥ G *ᵥ u := by
    have hineq := dot_mulVec_abs_ge h0 (v := v)
    have huabs : (fun i => |v i|) = u := by
      funext i
      simp [u, v, positivePrincipal]
    rw [hvG, huabs] at hineq
    exact hineq
  have hle : u ⬝ᵥ G *ᵥ u ≤ lamp := by
    simpa [u, positivePrincipal_normSq hG, lamp] using rayleigh_le hG u
  have heq : u ⬝ᵥ G *ᵥ u = lamp := le_antisymm hle hge
  have hgap : ∑ j, (lamp - hG.eigenvalues j) * coord hG u j ^ 2 = 0 := by
    have hquad := quadForm_eq hG u
    have hnorm := normSq_eq hG u
    have hlam : lamp * (u ⬝ᵥ u) = ∑ j, lamp * coord hG u j ^ 2 := by rw [hnorm, Finset.mul_sum]
    have : lamp * (u ⬝ᵥ u) - (u ⬝ᵥ G *ᵥ u) =
        ∑ j, (lamp - hG.eigenvalues j) * coord hG u j ^ 2 := by
      rw [hlam, hquad, ← sum_sub_distrib]
      refine sum_congr rfl fun j _ => ?_
      ring
    simpa [heq, positivePrincipal_normSq hG, u] using this.symm
  have hnn : ∀ j ∈ univ, 0 ≤ (lamp - hG.eigenvalues j) * coord hG u j ^ 2 :=
    fun j _ => mul_nonneg (sub_nonneg.mpr (eigenvalues_le_principal hG j)) (sq_nonneg _)
  have hz := (sum_eq_zero_iff_of_nonneg hnn).mp hgap i (mem_univ _)
  have hlt : hG.eigenvalues i < lamp := lt_of_le_of_ne (eigenvalues_le_principal hG i) hi
  have hfactor : (lamp - hG.eigenvalues i) ≠ 0 := ne_of_gt (sub_pos.mpr hlt)
  have hsq : coord hG u i ^ 2 = 0 := (mul_eq_zero.mp hz).resolve_left hfactor
  exact sq_eq_zero_iff.mp hsq

lemma mulVec_positivePrincipal (h0 : ∀ i j, 0 ≤ G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) :
    G *ᵥ positivePrincipal hG =
      hG.eigenvalues principalIndex • positivePrincipal hG := by
  refine eq_of_coord hG fun i => ?_
  rw [coord_mulVec, coord_smul]
  by_cases hi : hG.eigenvalues i = hG.eigenvalues principalIndex
  · simp [hi]
  · simp [coord_abs_vanish_off_top hG h0 hpsd hi]

lemma positivePrincipal_pos (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) (i : ι) :
    0 < positivePrincipal hG i := by
  set u := positivePrincipal hG
  have huE := mulVec_positivePrincipal hG (fun a b => (hpos a b).le) hpsd
  have hu_nn : ∀ j, 0 ≤ u j := fun _ => abs_nonneg _
  have hu_ne : u ≠ 0 := by
    intro h
    have := positivePrincipal_normSq hG
    simp [u, h] at this
  by_contra hik
  have huk : u i = 0 := le_antisymm (not_lt.mp hik) (hu_nn i)
  have hsum : ∑ j, G i j * u j = 0 := by
    have hGi : (G *ᵥ u) i = 0 := by
      have huk' : positivePrincipal hG i = 0 := by simpa [u] using huk
      rw [huE, Pi.smul_apply, smul_eq_mul, huk', mul_zero]
    simpa [mulVec_apply_eq_sum] using hGi
  have hnn : ∀ j ∈ univ, 0 ≤ G i j * u j :=
    fun j _ => mul_nonneg (hpos i j).le (hu_nn j)
  have hz := (sum_eq_zero_iff_of_nonneg hnn).mp hsum
  have hall : ∀ j, u j = 0 := by
    intro j
    exact (mul_eq_zero.mp (hz j (mem_univ j))).resolve_left (ne_of_gt (hpos i j))
  exact hu_ne (funext hall)

lemma principal_eigenvalue_pos (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) :
    0 < hG.eigenvalues principalIndex := by
  have hGne : G ≠ 0 := by
    intro h
    have := hpos (Classical.arbitrary ι) (Classical.arbitrary ι)
    simp [h] at this
  have hne : hG.eigenvalues ≠ 0 := fun h => hGne ((hG.eigenvalues_eq_zero_iff).mp h)
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hne
  have hipos : 0 < hG.eigenvalues i := lt_of_le_of_ne (hpsd i) (Ne.symm hi)
  exact lt_of_lt_of_le hipos (eigenvalues_le_principal hG i)

lemma parallel_of_pos_eigenvector {u w : ι → ℝ} {lam : ℝ}
    (hpos : ∀ i j, 0 < G i j) (hu : ∀ i, 0 < u i)
    (huE : G *ᵥ u = lam • u) (hwE : G *ᵥ w = lam • w) :
    ∃ t : ℝ, w = t • u := by
  classical
  let f : ι → ℝ := fun i => w i / u i
  obtain ⟨i0, -, hmax⟩ := exists_max_image univ f univ_nonempty
  let t : ℝ := f i0
  have hle : ∀ j, w j ≤ t * u j := by
    intro j
    have hdiv : w j / u j ≤ t := hmax j (mem_univ j)
    rwa [div_le_iff₀ (hu j)] at hdiv
  have ht0 : w i0 = t * u i0 := by
    simp [t, f, div_mul_cancel₀ _ (ne_of_gt (hu i0))]
  have hGw : ∑ j, G i0 j * w j = lam * w i0 := by
    simpa [mulVec, dotProduct, Pi.smul_apply, smul_eq_mul] using congrFun hwE i0
  have hGu : ∑ j, G i0 j * u j = lam * u i0 := by
    simpa [mulVec, dotProduct, Pi.smul_apply, smul_eq_mul] using congrFun huE i0
  have hsumu : ∑ j, G i0 j * (t * u j) = lam * (t * u i0) := by
    calc
      ∑ j, G i0 j * (t * u j) = t * ∑ j, G i0 j * u j := by
        rw [show ∑ j, G i0 j * (t * u j) = ∑ j, t * (G i0 j * u j) from
          sum_congr rfl fun j _ => by ring]
        exact (Finset.mul_sum univ (fun j => G i0 j * u j) t).symm
      _ = t * (lam * u i0) := by rw [hGu]
      _ = lam * (t * u i0) := by ring
  have hsumw : ∑ j, G i0 j * w j = ∑ j, G i0 j * (t * u j) := by
    rw [hGw, ht0, hsumu]
  have hterm_le : ∀ j ∈ univ, G i0 j * w j ≤ G i0 j * (t * u j) :=
    fun j _ => mul_le_mul_of_nonneg_left (hle j) (hpos i0 j).le
  have hterm := sum_eq_of_le_of_sum_eq hterm_le hsumw
  refine ⟨t, funext fun j => ?_⟩
  exact mul_left_cancel₀ (ne_of_gt (hpos i0 j)) (hterm j (mem_univ j))

lemma positivePrincipal_parallel_basis (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) :
    ∃ ε : ℝ, ε ^ 2 = 1 ∧ eigVec hG principalIndex = ε • positivePrincipal hG := by
  obtain ⟨ε, hε0⟩ := parallel_of_pos_eigenvector hpos
    (positivePrincipal_pos hG hpos hpsd)
    (mulVec_positivePrincipal hG (fun i j => (hpos i j).le) hpsd)
    (by simpa [eigVec] using hG.mulVec_eigenvectorBasis principalIndex)
  have hε : eigVec hG principalIndex = ε • positivePrincipal hG := hε0
  refine ⟨ε, ?_, hε⟩
  have hnorm := congrArg (fun z => z ⬝ᵥ z) hε
  rw [eigVec_normSq, smul_dotProduct, smul_eq_mul, dotProduct_smul, smul_eq_mul,
    positivePrincipal_normSq, mul_one] at hnorm
  rw [sq, hnorm]

lemma principal_simple (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    {i : ι} (hi : hG.eigenvalues i = hG.eigenvalues principalIndex) :
    i = principalIndex := by
  obtain ⟨ε, hεsq, hε⟩ := positivePrincipal_parallel_basis hG hpos hpsd
  obtain ⟨t, ht0⟩ := parallel_of_pos_eigenvector hpos
    (positivePrincipal_pos hG hpos hpsd)
    (mulVec_positivePrincipal hG (fun a b => (hpos a b).le) hpsd)
    (by
      have hbasis := hG.mulVec_eigenvectorBasis i
      rw [hi] at hbasis
      simpa [eigVec] using hbasis)
  have ht : eigVec hG i = t • positivePrincipal hG := ht0
  have hdot : eigVec hG i ⬝ᵥ eigVec hG principalIndex = t * ε := by
    rw [ht, hε, smul_dotProduct, smul_eq_mul, dotProduct_smul, smul_eq_mul,
      positivePrincipal_normSq, mul_one]
  have hor := eigVec_dot_eigVec hG i principalIndex
  rw [hdot] at hor
  by_cases hidx : i = principalIndex
  · exact hidx
  · have hzero : t * ε = 0 := by simpa [hidx] using hor
    have ht0 : t ≠ 0 := by
      intro ht0
      have hdot0 : eigVec hG i ⬝ᵥ eigVec hG i = 0 := by
        rw [ht, ht0, zero_smul, dotProduct_zero]
      exact one_ne_zero ((eigVec_normSq hG i).symm.trans hdot0)
    have hε0 : ε ≠ 0 := by
      intro hε0
      have : (1 : ℝ) = 0 := by rw [← hεsq, hε0, sq, zero_mul]
      exact absurd this (one_ne_zero (α := ℝ))
    exact absurd hzero (mul_ne_zero ht0 hε0)

lemma coord_principal_sq_eq (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) (x : ι → ℝ) :
    coord hG x principalIndex ^ 2 = (positivePrincipal hG ⬝ᵥ x) ^ 2 := by
  obtain ⟨ε, hεsq, hε⟩ := positivePrincipal_parallel_basis hG hpos hpsd
  have hcoord : coord hG x principalIndex = ε * (positivePrincipal hG ⬝ᵥ x) := by
    rw [coord, hε, smul_dotProduct, smul_eq_mul]
  rw [hcoord, mul_pow, hεsq, one_mul]

lemma dot_positive_of_pos (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    0 < positivePrincipal hG ⬝ᵥ x :=
  sum_pos (fun i _ => mul_pos (positivePrincipal_pos hG hpos hpsd i) (hx i)) univ_nonempty

lemma coord_principal_ne_zero_of_pos (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    coord hG x principalIndex ≠ 0 := by
  intro h
  have hsq := coord_principal_sq_eq hG hpos hpsd x
  rw [h, zero_pow two_ne_zero] at hsq
  exact (dot_positive_of_pos hG hpos hpsd hx).ne' (sq_eq_zero_iff.mp hsq.symm)

lemma pos_of_column {x : ι → ℝ} (hx : ∀ i, 0 < x i) : x ≠ 0 := by
  intro h
  have := hx (Classical.arbitrary ι)
  simp [h] at this

/-! ### Power iteration -/

lemma pow_mulVec_ne_zero (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    (k : ℕ) {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    (G ^ k) *ᵥ x ≠ 0 := by
  intro h0
  have hc := coord_pow hG k x principalIndex
  rw [h0, coord, dotProduct_zero] at hc
  exact coord_principal_ne_zero_of_pos hG hpos hpsd hx
    ((mul_eq_zero.mp hc.symm).resolve_left
      (pow_ne_zero _ (principal_eigenvalue_pos hG hpos hpsd).ne'))

lemma normSq_pow (k : ℕ) (x : ι → ℝ) :
    ((G ^ k) *ᵥ x) ⬝ᵥ (G ^ k) *ᵥ x =
      ∑ i, (hG.eigenvalues i ^ k * coord hG x i) ^ 2 := by
  simp_rw [normSq_eq hG, coord_pow]

lemma cosineSq_principal (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    {x : ι → ℝ} (_hx : x ≠ 0) :
    cosineSq x (positivePrincipal hG) = coord hG x principalIndex ^ 2 / (x ⬝ᵥ x) := by
  unfold cosineSq
  rw [dotProduct_comm x (positivePrincipal hG), ← coord_principal_sq_eq hG hpos hpsd x,
    positivePrincipal_normSq, mul_one]

lemma cosineSq_le_one (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    {x : ι → ℝ} (hx : x ≠ 0) :
    cosineSq x (positivePrincipal hG) ≤ 1 := by
  rw [cosineSq_principal hG hpos hpsd hx]
  refine (div_le_one (normSq_pos hx)).2 ?_
  rw [normSq_eq hG]
  exact single_le_sum (fun i _ => sq_nonneg (coord hG x i)) (mem_univ _)

/-- One softmax-free attention step does not decrease the squared cosine with `v`. -/
theorem cosineSq_attention_ge (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    cosineSq x (positivePrincipal hG) ≤ cosineSq (G *ᵥ x) (positivePrincipal hG) := by
  have hx0 : x ≠ 0 := pos_of_column hx
  have hy0 : G *ᵥ x ≠ 0 := by simpa [pow_one] using pow_mulVec_ne_zero hG hpos hpsd 1 hx
  rw [cosineSq_principal hG hpos hpsd hx0, cosineSq_principal hG hpos hpsd hy0, coord_mulVec]
  set lamp := hG.eigenvalues principalIndex
  set c := coord hG x principalIndex
  have hc : c ≠ 0 := coord_principal_ne_zero_of_pos hG hpos hpsd hx
  have hnx : 0 < x ⬝ᵥ x := normSq_pos hx0
  have hny : 0 < (G *ᵥ x) ⬝ᵥ G *ᵥ x := normSq_pos hy0
  rw [div_le_div_iff₀ hnx hny]
  have hleft : c ^ 2 * ((G *ᵥ x) ⬝ᵥ G *ᵥ x) ≤ (lamp * c) ^ 2 * (x ⬝ᵥ x) := by
    have hnorm : (G *ᵥ x) ⬝ᵥ G *ᵥ x ≤ lamp ^ 2 * (x ⬝ᵥ x) := by
      have hpow := normSq_pow hG 1 x
      simp only [pow_one] at hpow
      rw [hpow, normSq_eq hG, Finset.mul_sum]
      refine sum_le_sum fun i _ => ?_
      have hlami : 0 ≤ hG.eigenvalues i := hpsd i
      have hlamp : 0 ≤ lamp := (principal_eigenvalue_pos hG hpos hpsd).le
      have hle : hG.eigenvalues i ≤ lamp := eigenvalues_le_principal hG i
      have hsq : hG.eigenvalues i ^ 2 ≤ lamp ^ 2 := pow_le_pow_left₀ hlami hle 2
      have : (hG.eigenvalues i * coord hG x i) ^ 2 ≤ lamp ^ 2 * coord hG x i ^ 2 := by
        calc
          (hG.eigenvalues i * coord hG x i) ^ 2
              = hG.eigenvalues i ^ 2 * coord hG x i ^ 2 := by ring
          _ ≤ lamp ^ 2 * coord hG x i ^ 2 :=
            mul_le_mul_of_nonneg_right hsq (sq_nonneg _)
      simpa [pow_two, mul_assoc, mul_left_comm, mul_comm] using this
    have hc2 : 0 ≤ c ^ 2 := sq_nonneg c
    calc
      c ^ 2 * ((G *ᵥ x) ⬝ᵥ G *ᵥ x) ≤ c ^ 2 * (lamp ^ 2 * (x ⬝ᵥ x)) :=
        mul_le_mul_of_nonneg_left hnorm hc2
      _ = (lamp * c) ^ 2 * (x ⬝ᵥ x) := by ring
  simpa [mul_comm, mul_left_comm, mul_assoc] using hleft

lemma mulVec_pow_positivePrincipal (h0 : ∀ i j, 0 ≤ G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) (k : ℕ) :
    (G ^ k) *ᵥ positivePrincipal hG =
      hG.eigenvalues principalIndex ^ k • positivePrincipal hG := by
  induction k with
  | zero => simp [pow_zero, one_mulVec, one_smul]
  | succ k ih =>
    rw [pow_succ', ← Matrix.mulVec_mulVec, ih, mulVec_smul,
      mulVec_positivePrincipal hG h0 hpsd, smul_smul, pow_succ, mul_comm]

lemma dot_pow_positive (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    (k : ℕ) (x : ι → ℝ) :
    positivePrincipal hG ⬝ᵥ (G ^ k) *ᵥ x =
      hG.eigenvalues principalIndex ^ k * (positivePrincipal hG ⬝ᵥ x) := by
  have hHerm : (G ^ k).IsHermitian := hG.pow k
  rw [hHerm.isSymm.dotProduct_mulVec_comm,
    mulVec_pow_positivePrincipal hG (fun i j => (hpos i j).le) hpsd,
    dotProduct_smul, smul_eq_mul, dotProduct_comm]

lemma cosineSq_pow_formula (hpos : ∀ i j, 0 < G i j) (hpsd : ∀ i, 0 ≤ hG.eigenvalues i)
    (k : ℕ) {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    cosineSq ((G ^ k) *ᵥ x) (positivePrincipal hG) =
      (hG.eigenvalues principalIndex ^ k * (positivePrincipal hG ⬝ᵥ x)) ^ 2 /
        (((G ^ k) *ᵥ x) ⬝ᵥ (G ^ k) *ᵥ x) := by
  have hne := pow_mulVec_ne_zero hG hpos hpsd k hx
  rw [cosineSq_principal hG hpos hpsd hne]
  congr 1
  rw [coord_principal_sq_eq hG hpos hpsd, dot_pow_positive hG hpos hpsd]

/-- Squared cosine with the principal eigenvector tends to 1. -/
theorem tendsto_cosineSq_principal (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    Tendsto (fun k => cosineSq ((G ^ k) *ᵥ x) (positivePrincipal hG)) atTop (nhds 1) := by
  set lamp := hG.eigenvalues principalIndex
  set cpos := positivePrincipal hG ⬝ᵥ x
  have hcpos : 0 < cpos := dot_positive_of_pos hG hpos hpsd hx
  have hlam : 0 < lamp := principal_eigenvalue_pos hG hpos hpsd
  let tail : ℕ → ℝ := fun k =>
    ∑ i ∈ univ.erase principalIndex,
      ((hG.eigenvalues i / lamp) ^ k) ^ 2 * (coord hG x i ^ 2 / cpos ^ 2)
  have hformula : ∀ k,
      cosineSq ((G ^ k) *ᵥ x) (positivePrincipal hG) = 1 / (1 + tail k) := by
    intro k
    rw [cosineSq_pow_formula hG hpos hpsd k hx]
    have hnorm := normSq_pow hG k x
    have hhead : (hG.eigenvalues principalIndex ^ k * coord hG x principalIndex) ^ 2 =
        (lamp ^ k * cpos) ^ 2 := by
      have hc : coord hG x principalIndex ^ 2 = cpos ^ 2 :=
        coord_principal_sq_eq hG hpos hpsd x
      simp only [lamp]
      rw [mul_pow, hc, ← mul_pow]
    have hsplit :
        ∑ i, (hG.eigenvalues i ^ k * coord hG x i) ^ 2 =
          (lamp ^ k * cpos) ^ 2 +
            ∑ i ∈ univ.erase principalIndex,
              (hG.eigenvalues i ^ k * coord hG x i) ^ 2 := by
      rw [← add_sum_erase univ _ (mem_univ principalIndex), hhead]
    have htail_eq :
        ∑ i ∈ univ.erase principalIndex, (hG.eigenvalues i ^ k * coord hG x i) ^ 2 =
          (lamp ^ k * cpos) ^ 2 * tail k := by
      unfold tail
      rw [Finset.mul_sum]
      refine sum_congr rfl fun i _ => ?_
      conv_rhs =>
        rw [show ((hG.eigenvalues i / lamp) ^ k) ^ 2 =
            hG.eigenvalues i ^ (2 * k) / lamp ^ (2 * k) by
          calc
            ((hG.eigenvalues i / lamp) ^ k) ^ 2
                = (hG.eigenvalues i ^ k / lamp ^ k) ^ 2 := by rw [div_pow]
            _ = (hG.eigenvalues i ^ k) ^ 2 / (lamp ^ k) ^ 2 := by rw [div_pow]
            _ = hG.eigenvalues i ^ (k * 2) / lamp ^ (k * 2) := by rw [← pow_mul, ← pow_mul]
            _ = hG.eigenvalues i ^ (2 * k) / lamp ^ (2 * k) := by rw [mul_comm k]]
      field [hlam.ne', hcpos.ne']
    rw [hnorm, hsplit, htail_eq]
    have hL : 0 < (lamp ^ k * cpos) ^ 2 := pow_pos (mul_pos (pow_pos hlam k) hcpos) 2
    have htail_nn : 0 ≤ tail k := by
      unfold tail
      exact sum_nonneg fun _ _ => mul_nonneg (sq_nonneg _)
        (div_nonneg (sq_nonneg _) (sq_nonneg _))
    exact (div_eq_div_iff (add_pos_of_pos_of_nonneg hL (mul_nonneg hL.le htail_nn)).ne'
      (add_pos_of_pos_of_nonneg one_pos htail_nn).ne').2 (by ring)
  have hterm : ∀ i ∈ univ.erase principalIndex,
      Tendsto (fun k => ((hG.eigenvalues i / lamp) ^ k) ^ 2 *
        (coord hG x i ^ 2 / cpos ^ 2)) atTop (nhds 0) := by
    intro i hi
    have hne : i ≠ principalIndex := (mem_erase.mp hi).1
    have hlt : hG.eigenvalues i < lamp :=
      lt_of_le_of_ne (eigenvalues_le_principal hG i) fun heq =>
        hne (principal_simple hG hpos hpsd heq)
    have hr0 : 0 ≤ hG.eigenvalues i / lamp := div_nonneg (hpsd i) hlam.le
    have hr1 : hG.eigenvalues i / lamp < 1 := (div_lt_one hlam).2 hlt
    have hsq : |((hG.eigenvalues i / lamp) ^ 2)| < 1 := by
      rw [abs_of_nonneg (sq_nonneg _)]
      exact pow_lt_one₀ hr0 hr1 two_ne_zero
    have hmul := (tendsto_pow_atTop_nhds_zero_of_abs_lt_one hsq).mul_const
      (coord hG x i ^ 2 / cpos ^ 2)
    simp only [zero_mul] at hmul
    refine hmul.congr fun k => ?_
    calc
      ((hG.eigenvalues i / lamp) ^ 2) ^ k * (coord hG x i ^ 2 / cpos ^ 2)
          = (hG.eigenvalues i / lamp) ^ (2 * k) * (coord hG x i ^ 2 / cpos ^ 2) := by
            rw [← pow_mul]
      _ = ((hG.eigenvalues i / lamp) ^ k) ^ 2 * (coord hG x i ^ 2 / cpos ^ 2) := by
            rw [mul_comm 2 k, pow_mul]
  have htail : Tendsto tail atTop (nhds 0) := by
    unfold tail
    have h0 := tendsto_finsetSum (univ.erase principalIndex) hterm
    simp only [Finset.sum_const_zero] at h0
    exact h0
  have hden : Tendsto (fun k => 1 + tail k) atTop (nhds 1) := by
    simpa using htail.const_add 1
  have hinv : Tendsto (fun k => (1 + tail k)⁻¹) atTop (nhds 1) := by
    simpa using hden.inv₀ one_ne_zero
  refine hinv.congr fun k => ?_
  rw [hformula k, one_div]

lemma cosine_eq_sqrt_cosineSq {x : ι → ℝ} (_hx : x ≠ 0)
    (hdot : 0 ≤ positivePrincipal hG ⬝ᵥ x) :
    cosine x (positivePrincipal hG) = Real.sqrt (cosineSq x (positivePrincipal hG)) := by
  unfold cosine cosineSq
  rw [dotProduct_comm x (positivePrincipal hG), positivePrincipal_normSq]
  simp only [Real.sqrt_one, mul_one]
  rw [Real.sqrt_div (sq_nonneg _), Real.sqrt_sq hdot]

/-- The cosine reported by the program tends to 1. The output lines up with `v`. -/
theorem tendsto_cosine_principal (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) {x : ι → ℝ} (hx : ∀ i, 0 < x i) :
    Tendsto (fun k => cosine ((G ^ k) *ᵥ x) (positivePrincipal hG)) atTop (nhds 1) := by
  have hsq := tendsto_cosineSq_principal hG hpos hpsd hx
  have hsqrt : Tendsto (fun k => Real.sqrt (cosineSq ((G ^ k) *ᵥ x) (positivePrincipal hG)))
      atTop (nhds 1) := by
    have hcomp := (Real.continuous_sqrt.tendsto 1).comp hsq
    simp only [Real.sqrt_one] at hcomp
    exact hcomp
  refine hsqrt.congr fun k => ?_
  have hdot : 0 ≤ positivePrincipal hG ⬝ᵥ (G ^ k) *ᵥ x := by
    rw [dot_pow_positive hG hpos hpsd]
    exact mul_nonneg (pow_nonneg (principal_eigenvalue_pos hG hpos hpsd).le k)
      (dot_positive_of_pos hG hpos hpsd hx).le
  exact (cosine_eq_sqrt_cosineSq hG (pow_mulVec_ne_zero hG hpos hpsd k hx) hdot).symm

/-- A non-principal eigenvector is orthogonal to the attention limit. -/
theorem tendsto_cosine_nonprincipal (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) {x : ι → ℝ} (hx : ∀ i, 0 < x i)
    {j : ι} (hj : j ≠ principalIndex) :
    Tendsto (fun k => cosine ((G ^ k) *ᵥ x) (eigVec hG j)) atTop (nhds 0) := by
  set lamp := hG.eigenvalues principalIndex
  have hlam : 0 < lamp := principal_eigenvalue_pos hG hpos hpsd
  have hc : coord hG x principalIndex ≠ 0 := coord_principal_ne_zero_of_pos hG hpos hpsd hx
  have hlt : hG.eigenvalues j < lamp :=
    lt_of_le_of_ne (eigenvalues_le_principal hG j) fun heq =>
      hj (principal_simple hG hpos hpsd heq)
  have hr0 : 0 ≤ hG.eigenvalues j / lamp := div_nonneg (hpsd j) hlam.le
  have hr1 : hG.eigenvalues j / lamp < 1 := (div_lt_one hlam).2 hlt
  have hratio : Tendsto (fun k : ℕ => (hG.eigenvalues j / lamp) ^ k) atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_abs_lt_one (by rwa [abs_of_nonneg hr0])
  have hbound : ∀ k, |cosine ((G ^ k) *ᵥ x) (eigVec hG j)| ≤
      (hG.eigenvalues j / lamp) ^ k * (|coord hG x j| / |coord hG x principalIndex|) := by
    intro k
    have hne := pow_mulVec_ne_zero hG hpos hpsd k hx
    have hdot : ((G ^ k) *ᵥ x) ⬝ᵥ eigVec hG j =
        hG.eigenvalues j ^ k * coord hG x j := by
      rw [dotProduct_comm, ← coord, coord_pow]
    have hfloor : (lamp ^ k * |coord hG x principalIndex|) ^ 2 ≤
        ((G ^ k) *ᵥ x) ⬝ᵥ (G ^ k) *ᵥ x := by
      rw [normSq_pow hG k x]
      have hterm : (lamp ^ k * |coord hG x principalIndex|) ^ 2 =
          (hG.eigenvalues principalIndex ^ k * coord hG x principalIndex) ^ 2 := by
        simp only [lamp]
        calc
          (lamp ^ k * |coord hG x principalIndex|) ^ 2
              = (lamp ^ k) ^ 2 * |coord hG x principalIndex| ^ 2 := by rw [mul_pow]
          _ = (lamp ^ k) ^ 2 * coord hG x principalIndex ^ 2 := by rw [sq_abs]
          _ = (lamp ^ k * coord hG x principalIndex) ^ 2 := by rw [mul_pow]
      rw [hterm]
      exact single_le_sum
        (fun i _ => sq_nonneg (hG.eigenvalues i ^ k * coord hG x i)) (mem_univ _)
    unfold cosine
    rw [eigVec_normSq, Real.sqrt_one, mul_one, hdot]
    have hsqrt_pos : 0 < Real.sqrt (((G ^ k) *ᵥ x) ⬝ᵥ (G ^ k) *ᵥ x) :=
      Real.sqrt_pos.2 (normSq_pos hne)
    rw [abs_div, abs_of_pos hsqrt_pos, abs_mul, abs_pow, abs_of_nonneg (hpsd j)]
    have hden : lamp ^ k * |coord hG x principalIndex| ≤
        Real.sqrt (((G ^ k) *ᵥ x) ⬝ᵥ (G ^ k) *ᵥ x) := by
      have hsq := Real.sqrt_le_sqrt hfloor
      rwa [Real.sqrt_sq (mul_nonneg (pow_nonneg hlam.le k) (abs_nonneg _))] at hsq
    have hden_pos : 0 < lamp ^ k * |coord hG x principalIndex| :=
      mul_pos (pow_pos hlam k) (abs_pos.mpr hc)
    calc
      hG.eigenvalues j ^ k * |coord hG x j| /
          Real.sqrt (((G ^ k) *ᵥ x) ⬝ᵥ (G ^ k) *ᵥ x)
          ≤ hG.eigenvalues j ^ k * |coord hG x j| /
            (lamp ^ k * |coord hG x principalIndex|) :=
            div_le_div_of_nonneg_left
              (mul_nonneg (pow_nonneg (hpsd j) k) (abs_nonneg _)) hden_pos hden
      _ = (hG.eigenvalues j / lamp) ^ k * (|coord hG x j| / |coord hG x principalIndex|) := by
            rw [div_pow, mul_div_mul_comm]
  refine squeeze_zero_norm hbound ?_
  have hlim := hratio.mul_const (|coord hG x j| / |coord hG x principalIndex|)
  simpa [zero_mul] using hlim

/-! ### Positive data, as in the README -/

/-- Every positive eigenvector is a positive multiple of the principal one. -/
theorem positive_eigenvector_parallel (hpos : ∀ i j, 0 < G i j)
    (hpsd : ∀ i, 0 ≤ hG.eigenvalues i) {w : ι → ℝ} {μ : ℝ}
    (hw : ∀ i, 0 < w i) (hwE : G *ᵥ w = μ • w) :
    ∃ t : ℝ, 0 < t ∧ w = t • positivePrincipal hG ∧
      μ = hG.eigenvalues principalIndex := by
  have hu := positivePrincipal_pos hG hpos hpsd
  have huE := mulVec_positivePrincipal hG (fun i j => (hpos i j).le) hpsd
  have hdot : 0 < positivePrincipal hG ⬝ᵥ w :=
    sum_pos (fun i _ => mul_pos (hu i) (hw i)) univ_nonempty
  have hcomm := hG.isSymm.dotProduct_mulVec_comm
    (x := positivePrincipal hG) (y := w)
  have hlamμ : μ * (positivePrincipal hG ⬝ᵥ w) =
      hG.eigenvalues principalIndex * (positivePrincipal hG ⬝ᵥ w) := by
    calc
      μ * (positivePrincipal hG ⬝ᵥ w)
          = positivePrincipal hG ⬝ᵥ G *ᵥ w := by
            rw [hwE, dotProduct_smul, smul_eq_mul]
      _ = w ⬝ᵥ G *ᵥ positivePrincipal hG := hcomm
      _ = hG.eigenvalues principalIndex * (w ⬝ᵥ positivePrincipal hG) := by
            rw [huE, dotProduct_smul, smul_eq_mul]
      _ = hG.eigenvalues principalIndex * (positivePrincipal hG ⬝ᵥ w) := by
            rw [dotProduct_comm]
  have hμ : μ = hG.eigenvalues principalIndex :=
    mul_right_cancel₀ hdot.ne' hlamμ
  rw [hμ] at hwE
  obtain ⟨t, ht⟩ := parallel_of_pos_eigenvector hpos hu huE hwE
  have htpos : 0 < t := by
    have hi := Classical.arbitrary ι
    have hwi : w hi = t * positivePrincipal hG hi := by simp [ht, Pi.smul_apply, smul_eq_mul]
    exact (mul_pos_iff_of_pos_right (hu hi)).mp (hwi ▸ hw hi)
  exact ⟨t, htpos, ht, hμ⟩

theorem attention_tendsto_cosine (A : Matrix ι κ ℝ) (hA : ∀ i k, 0 < A i k)
    [Nonempty κ] (c : κ) :
    Tendsto (fun k => cosine ((gram A ^ k) *ᵥ column A c) (positivePrincipal (gram_isHermitian A)))
      atTop (nhds 1) :=
  tendsto_cosine_principal (gram_isHermitian A) (gram_pos hA)
    (eigenvalues_nonneg_of_gram A) (column_pos hA c)

theorem attention_cosineSq_ge (A : Matrix ι κ ℝ) (hA : ∀ i k, 0 < A i k)
    [Nonempty κ] (c : κ) :
    cosineSq (column A c) (positivePrincipal (gram_isHermitian A)) ≤
      cosineSq (attention A c) (positivePrincipal (gram_isHermitian A)) := by
  simpa [attention] using cosineSq_attention_ge (gram_isHermitian A) (gram_pos hA)
    (eigenvalues_nonneg_of_gram A) (column_pos hA c)

/-- One feature: attention returns a positive multiple of the principal eigenvector. -/
theorem attention_parallel_principal_of_unique_feature (A : Matrix ι κ ℝ)
    (hA : ∀ i k, 0 < A i k) [Subsingleton κ] (c : κ) :
    ∃ t : ℝ, 0 < t ∧ attention A c = t • positivePrincipal (gram_isHermitian A) := by
  have : Nonempty κ := ⟨c⟩
  have hGpos := gram_pos (A := A) hA
  have hpsd := eigenvalues_nonneg_of_gram A
  let a : ι → ℝ := column A c
  have ha : ∀ i, 0 < a i := column_pos hA c
  have hGa : gram A *ᵥ a = (a ⬝ᵥ a) • a := by
    ext i
    simp only [mulVec_apply_eq_sum, Pi.smul_apply, smul_eq_mul, gram_apply]
    calc
      ∑ j, (∑ k, A i k * A j k) * a j
          = ∑ j, (A i c * A j c) * a j := by
            refine sum_congr rfl fun j _ => ?_
            congr 1
            refine sum_eq_single c (fun k _ hk => ?_) (fun hk => ?_)
            · exact (hk (Subsingleton.elim k c)).elim
            · exact (hk (mem_univ c)).elim
      _ = A i c * ∑ j, A j c * a j := by
            have hassoc : ∑ j, (A i c * A j c) * a j = ∑ j, A i c * (A j c * a j) := by
              refine sum_congr rfl fun j _ => by ring
            rw [hassoc]
            exact (Finset.mul_sum univ (fun j => A j c * a j) (A i c)).symm
      _ = a i * (a ⬝ᵥ a) := by
            simp only [a, column, dotProduct]
      _ = (a ⬝ᵥ a) * a i := mul_comm _ _
  have hpar := positive_eigenvector_parallel (gram_isHermitian A) hGpos hpsd ha hGa
  obtain ⟨s, hs, hsa, -⟩ := hpar
  refine ⟨(a ⬝ᵥ a) * s, mul_pos (normSq_pos (pos_of_column ha)) hs, ?_⟩
  rw [attention, hGa, hsa, smul_smul]

end Lemma
