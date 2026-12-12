module

public import PeriodicMerge
public import VerticalTransposeSort
public import VpmSort.Eval
public import VpmSort.Kernels

@[expose] public section

namespace VpmSort

open PeriodicMerge
open VerticalTransposeSort

/-- Wire endpoints of periodic gate `i` at block `k` in a period-`g` network. -/
def pGateAt (g : Nat) (net : List PGate) (i k : Nat) : Nat × Nat :=
  let gt := net.getD i { u := 0, s := 1 }
  (gt.u + g * k, gt.u + g * k + gt.s)

/-- Execution step of template `i` at block `k` under lag schedule `lags`. -/
def streamStepL (lags : List Nat) (i k : Nat) : Nat := k + lags.getD i 0

/-- Sufficient condition that `(g1, l1)` precedes `(g2, l2)` on every shared wire across all blocks. -/
def lagPairOk (g : Nat) (g1 g2 : PGate) (l1 l2 : Nat) : Bool :=
  let ok (x1 x2 : Nat) : Bool := if x1 % g == x2 % g then decide (x2 / g + l1 ≤ x1 / g + l2) else true
  ok g1.u g2.u && ok g1.u (g2.u + g2.s) && ok (g1.u + g1.s) g2.u && ok (g1.u + g1.s) (g2.u + g2.s)

def checkLagDepsList (g : Nat) : List (PGate × Nat) → Bool
  | [] => true
  | (g1, l1) :: rest => rest.all (fun p => lagPairOk g g1 p.1 l1 p.2) && checkLagDepsList g rest

private theorem checkLagDepsList_at (g : Nat) (xs : List (PGate × Nat))
    (hchk : checkLagDepsList g xs = true) (i j : Nat) (hij : i < j) (hj : j < xs.length) :
    lagPairOk g (xs[i]'(by omega)).1 (xs[j]'hj).1 (xs[i]'(by omega)).2 (xs[j]'hj).2 = true := by
  induction xs generalizing i j with
  | nil => simp at hj
  | cons p rest ih =>
    simp only [checkLagDepsList, Bool.and_eq_true] at hchk
    cases i <;> cases j
    · omega
    · exact List.all_eq_true.mp hchk.1 (rest[_]'(by simpa using hj)) (List.getElem_mem ..)
    · omega
    · exact ih hchk.2 _ _ (by omega) (by simpa using hj)

private theorem lag_step_of_eq (g x1 x2 l1 l2 k1 k2 : Nat) (hg : 0 < g)
    (heq : x1 + g * k1 = x2 + g * k2)
    (hok : (if x1 % g == x2 % g then decide (x2 / g + l1 ≤ x1 / g + l2) else true) = true) :
    k1 + l1 ≤ k2 + l2 := by
  have hmod : x1 % g = x2 % g := by
    rw [← Nat.add_mul_mod_self_left x1 g k1, heq, Nat.add_mul_mod_self_left]
  have hdiv : x1 / g + k1 = x2 / g + k2 := by
    rw [← Nat.add_mul_div_left x1 k1 hg, heq, Nat.add_mul_div_left x2 k2 hg]
  simp only [beq_iff_eq.mpr hmod, ↓reduceIte, decide_eq_true_eq] at hok; omega

/-- If `checkLagDepsList` holds, every shared wire respects lexicographic `(streamStep, index)` order. -/
theorem pipeline_deps_of_lagCheck (g : Nat) (net : List PGate) (lags : List Nat)
    (hg : 0 < g) (hlen : net.length = lags.length) (hchk : checkLagDepsList g (net.zip lags) = true)
    (i j k1 k2 : Nat) (hi : i < net.length) (hj : j < net.length) (hij : i < j)
    (hsh : sharesWire (pGateAt g net i k1) (pGateAt g net j k2) = true) :
    streamStepL lags i k1 < streamStepL lags j k2 ∨
      (streamStepL lags i k1 = streamStepL lags j k2 ∧ i < j) := by
  have hzl : (net.zip lags).length = net.length := by rw [List.length_zip]; omega
  have hok := checkLagDepsList_at g (net.zip lags) hchk i j hij (by omega)
  rw [List.getElem_zip, List.getElem_zip] at hok
  simp only [lagPairOk, Bool.and_eq_true] at hok; rcases hok with ⟨⟨⟨h11, h12⟩, h21⟩, h22⟩
  simp only [sharesWire, pGateAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem hj, Option.getD_some, Bool.or_eq_true, beq_iff_eq] at hsh
  have hle : k1 + lags[i]'(by omega) ≤ k2 + lags[j]'(by omega) := by
    rcases hsh with ((h | h) | h) | h
    · exact lag_step_of_eq g _ _ _ _ k1 k2 hg h h11
    · exact lag_step_of_eq g _ _ _ _ k1 k2 hg (by omega) h12
    · exact lag_step_of_eq g _ _ _ _ k1 k2 hg (by omega) h21
    · exact lag_step_of_eq g _ _ _ _ k1 k2 hg (by omega) h22
  simp only [streamStepL, List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem (show i < lags.length by omega),
    List.getElem?_eq_getElem (show j < lags.length by omega), Option.getD_some]; omega

/-- Number of zeros at indices `≡ t (mod 4)` in a sorted 0-1 array of length `4 * m` with `z` zeros. -/
def strideZeroCount (z t : Nat) : Nat := (z + 3 - t) / 4

/-- Depth-4, 8-gate period-4 periodic cleanup network for span at most 4. -/
def f4_4_d4 : List PGate :=
  [ { u := 2, s := 6 }, { u := 3, s := 6 }, { u := 1, s := 3 }, { u := 3, s := 3 }
  , { u := 2, s := 2 }, { u := 3, s := 2 }, { u := 1, s := 1 }, { u := 3, s := 1 } ]

theorem f4_4_d4_wf : ∀ gt ∈ f4_4_d4, gt.WellFormed 4 := wf_of_checkWf (by decide)
theorem f4_4_d4_valid : ValidPeriodic 4 4 f4_4_d4 :=
  validPeriodic_of_check 4 4 (by omega) f4_4_d4 f4_4_d4_wf (by decide +kernel)

def f4_4_lags    : List Nat := [0, 0, 0, 1, 1, 0, 1, 1]
def f4_4_d4_lags : List Nat := [0, 1, 0, 1, 0, 1, 0, 1]

theorem f4_4_pipeline_deps_preserved (i j k1 k2 : Nat) (hi : i < 8) (hj : j < 8) (hij : i < j)
    (hsh : sharesWire (pGateAt 4 f4_4 i k1) (pGateAt 4 f4_4 j k2) = true) :
    streamStepL f4_4_lags i k1 < streamStepL f4_4_lags j k2 ∨
      (streamStepL f4_4_lags i k1 = streamStepL f4_4_lags j k2 ∧ i < j) :=
  pipeline_deps_of_lagCheck 4 f4_4 f4_4_lags (by omega) (by decide) (by decide) i j k1 k2 hi hj hij hsh

theorem f4_4_d4_pipeline_deps_preserved (i j k1 k2 : Nat) (hi : i < 8) (hj : j < 8) (hij : i < j)
    (hsh : sharesWire (pGateAt 4 f4_4_d4 i k1) (pGateAt 4 f4_4_d4 j k2) = true) :
    streamStepL f4_4_d4_lags i k1 < streamStepL f4_4_d4_lags j k2 ∨
      (streamStepL f4_4_d4_lags i k1 = streamStepL f4_4_d4_lags j k2 ∧ i < j) :=
  pipeline_deps_of_lagCheck 4 f4_4_d4 f4_4_d4_lags (by omega) (by decide) (by decide) i j k1 k2 hi hj hij hsh

/-- Recursive 4-way periodic merge on `4 * (b * 4^k)` wires (`b ∈ {2, 4}`). -/
def vpmMerge4With (fin : List PGate) (b : Nat) : Nat → (Nat → Bool) → (Nat → Bool)
  | 0, v => if b = 2 then applyCEs vm4_2_net v else applyCEs vm4_4_net v
  | k + 1, v =>
    let sub (t : Nat) : Nat → Bool :=
      vpmMerge4With fin b k (fun u => v (4 * (4 * (u / 4) + t) + (u % 4)))
    applyPNet 4 (b * 4 ^ (k + 1)) fin (fun w => sub (w % 4) (w / 4))

def vpmMerge4   (b : Nat) := vpmMerge4With f4_4 b
def vpmMerge4D4 (b : Nat) := vpmMerge4With f4_4_d4 b

private theorem inst_bounds_of_wf (g R : Nat) (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed g) :
    ∀ p ∈ instantiate g R net, p.1 < g * R ∧ p.2 < g * R := by
  intro p hp
  rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hmem⟩
  rcases List.mem_filterMap.mp hmem with ⟨k, _, hsome⟩
  have := hwf gt hgt; dsimp only at hsome
  split at hsome
  · injection hsome with h; subst h; exact ⟨by omega, ‹_›⟩
  · cases hsome

/-- Correctness of recursive 4-way periodic merge for any valid `F(4, 4)` cleanup network. -/
theorem vpmMerge4With_sorts (fin : List PGate) (hwf : ∀ gt ∈ fin, gt.WellFormed 4)
    (hfin : ValidPeriodic 4 4 fin) (b : Nat) (hb : b = 2 ∨ b = 4) (k : Nat)
    (z0 z1 z2 z3 : Nat) (h0 : z0 ≤ b * 4 ^ k) (h1 : z1 ≤ b * 4 ^ k)
    (h2 : z2 ≤ b * 4 ^ k) (h3 : z3 ≤ b * 4 ^ k) :
    IsSortedWithZeros (4 * (b * 4 ^ k)) (z0 + z1 + z2 + z3)
      (vpmMerge4With fin b k (quarterInterleave z0 z1 z2 z3)) := by
  induction k generalizing z0 z1 z2 z3 with
  | zero =>
    rcases hb with rfl | rfl
    · simpa [vpmMerge4With] using vm4_2_sorts z0 z1 z2 z3 (by simpa using h0) (by simpa using h1) (by simpa using h2) (by simpa using h3)
    · simpa [vpmMerge4With] using vm4_4_sorts z0 z1 z2 z3 (by simpa using h0) (by simpa using h1) (by simpa using h2) (by simpa using h3)
  | succ k ih =>
    let m' := b * 4 ^ k
    have hR : b * 4 ^ (k + 1) = 4 * m' := by
      change b * 4 ^ (k + 1) = 4 * (b * 4 ^ k)
      rw [Nat.pow_succ, Nat.mul_comm (4 ^ k) 4, ← Nat.mul_assoc, Nat.mul_comm b 4, Nat.mul_assoc]
    let zc (t : Nat) : Nat :=
      strideZeroCount z0 t + strideZeroCount z1 t + strideZeroCount z2 t + strideZeroCount z3 t
    have hsub : ∀ t, t < 4 →
        IsSortedWithZeros (4 * m') (zc t)
          (vpmMerge4With fin b k (fun u => quarterInterleave z0 z1 z2 z3 (4 * (4 * (u / 4) + t) + u % 4))) := by
      intro t ht
      have heq : (fun u => quarterInterleave z0 z1 z2 z3 (4 * (4 * (u / 4) + t) + u % 4)) =
          quarterInterleave (strideZeroCount z0 t) (strideZeroCount z1 t)
            (strideZeroCount z2 t) (strideZeroCount z3 t) := by
        funext u; unfold quarterInterleave strideZeroCount
        rw [show (4 * (4 * (u / 4) + t) + u % 4) % 4 = u % 4 by omega,
            show (4 * (4 * (u / 4) + t) + u % 4) / 4 = 4 * (u / 4) + t by omega]
        match u % 4 with | 0 | 1 | 2 | _ + 3 => exact decide_eq_decide.mpr (by omega)
      rw [heq]; exact ih _ _ _ _ (by unfold strideZeroCount; omega) (by unfold strideZeroCount; omega)
        (by unfold strideZeroCount; omega) (by unfold strideZeroCount; omega)
    have hmono : ∀ z a b, a ≤ b → b < 4 → strideZeroCount z b ≤ strideZeroCount z a := fun z a b _ _ => by
      unfold strideZeroCount; omega
    have hskew : ∀ z, strideZeroCount z 0 ≤ strideZeroCount z 3 + 1 := fun z => by
      unfold strideZeroCount; omega
    have hsum1 : ∀ z, strideZeroCount z 0 + strideZeroCount z 1 + strideZeroCount z 2 + strideZeroCount z 3 = z := fun z => by
      unfold strideZeroCount; omega
    have hle1 : ∀ z, z ≤ b * 4 ^ (k + 1) → strideZeroCount z 0 ≤ m' := fun z _ => by
      unfold strideZeroCount; omega
    have hprof : IsMonotoneProfile 4 4 (b * 4 ^ (k + 1)) zc :=
      ⟨fun c1 c2 h12 hc2 => by
          have := hmono z0 c1 c2 h12 hc2; have := hmono z1 c1 c2 h12 hc2
          have := hmono z2 c1 c2 h12 hc2; have := hmono z3 c1 c2 h12 hc2; dsimp [zc]; omega,
       fun _ => by
          have := hle1 z0 h0; have := hle1 z1 h1; have := hle1 z2 h2; have := hle1 z3 h3; dsimp [zc]; omega,
       fun _ => by
          show zc 0 ≤ zc 3 + 4
          have := hskew z0; have := hskew z1; have := hskew z2; have := hskew z3; dsimp [zc]; omega⟩
    have hf4 := hfin (b * 4 ^ (k + 1)) zc hprof
    have hsum : sumRange zc 4 = z0 + z1 + z2 + z3 := by
      have := hsum1 z0; have := hsum1 z1; have := hsum1 z2; have := hsum1 z3
      simp only [sumRange, zc]; omega
    rw [hsum] at hf4
    refine ⟨hf4.1, fun w hw => ?_⟩
    simp only [vpmMerge4With]
    have hmerged : ∀ u, u < 4 * (b * 4 ^ (k + 1)) →
        vpmMerge4With fin b k (fun x => quarterInterleave z0 z1 z2 z3 (4 * (4 * (x / 4) + u % 4) + x % 4)) (u / 4) =
          ProfileInit 4 zc u := fun u hu => (hsub (u % 4) (Nat.mod_lt u (by omega))).2 (u / 4) (by omega)
    exact (applyCEs_congr (4 * (b * 4 ^ (k + 1))) (instantiate 4 (b * 4 ^ (k + 1)) fin) _ _
      (inst_bounds_of_wf 4 (b * 4 ^ (k + 1)) fin hwf) hmerged w hw).trans (hf4.2 w hw)

theorem vpmMerge4_sorts (b : Nat) (hb : b = 2 ∨ b = 4) (k z0 z1 z2 z3 : Nat)
    (h0 : z0 ≤ b * 4 ^ k) (h1 : z1 ≤ b * 4 ^ k) (h2 : z2 ≤ b * 4 ^ k) (h3 : z3 ≤ b * 4 ^ k) :
    IsSortedWithZeros (4 * (b * 4 ^ k)) (z0 + z1 + z2 + z3) (vpmMerge4 b k (quarterInterleave z0 z1 z2 z3)) :=
  vpmMerge4With_sorts f4_4 f4_4_wf f4_4_valid b hb k z0 z1 z2 z3 h0 h1 h2 h3

theorem vpmMerge4D4_sorts (b : Nat) (hb : b = 2 ∨ b = 4) (k z0 z1 z2 z3 : Nat)
    (h0 : z0 ≤ b * 4 ^ k) (h1 : z1 ≤ b * 4 ^ k) (h2 : z2 ≤ b * 4 ^ k) (h3 : z3 ≤ b * 4 ^ k) :
    IsSortedWithZeros (4 * (b * 4 ^ k)) (z0 + z1 + z2 + z3) (vpmMerge4D4 b k (quarterInterleave z0 z1 z2 z3)) :=
  vpmMerge4With_sorts f4_4_d4 f4_4_d4_wf f4_4_d4_valid b hb k z0 z1 z2 z3 h0 h1 h2 h3

theorem isSortedWithZeros_eq_sorted01 (N Z : Nat) (v : Nat → Bool) (hs : IsSortedWithZeros N Z v) :
    ∀ i, i < N → v i = sorted01 N (N - Z) i := fun i hi => by
  rw [hs.2 i hi]; unfold sorted01; have := hs.1; exact decide_eq_decide.mpr (by omega)

private theorem ttsort_vpmWith_sorts (fin : List PGate) (hwf : ∀ gt ∈ fin, gt.WellFormed 4)
    (hfin : ValidPeriodic 4 4 fin) (w m b k : Nat) (hb : b = 2 ∨ b = 4) (hM : 2 ^ m = 4 * (b * 4 ^ k))
    (z0 z1 z2 z3 : Nat → Nat)
    (h0 : ∀ c, c < 2 ^ w → z0 c ≤ b * 4 ^ k) (h1 : ∀ c, c < 2 ^ w → z1 c ≤ b * 4 ^ k)
    (h2 : ∀ c, c < 2 ^ w → z2 c ≤ b * 4 ^ k) (h3 : ∀ c, c < 2 ^ w → z3 c ≤ b * 4 ^ k) :
    let cols := fun c => vpmMerge4With fin b k (quarterInterleave (z0 c) (z1 c) (z2 c) (z3 c))
    let ws := fun c => 2 ^ m - (z0 c + z1 c + z2 c + z3 c)
    ∀ idx, idx < 2 ^ w * 2 ^ m → vtMergeCols m w cols idx = sorted01 (2 ^ w * 2 ^ m) (sumWeights (2 ^ w) ws) idx := by
  refine vtSort_sorts m w _ _ (fun _ _ => by omega) fun c i hc hi => ?_
  have hvm := vpmMerge4With_sorts fin hwf hfin b hb k (z0 c) (z1 c) (z2 c) (z3 c) (h0 c hc) (h1 c hc) (h2 c hc) (h3 c hc)
  rw [← hM] at hvm; exact isSortedWithZeros_eq_sorted01 (2 ^ m) _ _ hvm i hi

theorem ttsort_vpm_sorts (w m b k : Nat) (hb : b = 2 ∨ b = 4) (hM : 2 ^ m = 4 * (b * 4 ^ k))
    (z0 z1 z2 z3 : Nat → Nat)
    (h0 : ∀ c, c < 2 ^ w → z0 c ≤ b * 4 ^ k) (h1 : ∀ c, c < 2 ^ w → z1 c ≤ b * 4 ^ k)
    (h2 : ∀ c, c < 2 ^ w → z2 c ≤ b * 4 ^ k) (h3 : ∀ c, c < 2 ^ w → z3 c ≤ b * 4 ^ k) :
    let cols := fun c => vpmMerge4 b k (quarterInterleave (z0 c) (z1 c) (z2 c) (z3 c))
    let ws := fun c => 2 ^ m - (z0 c + z1 c + z2 c + z3 c)
    ∀ idx, idx < 2 ^ w * 2 ^ m → vtMergeCols m w cols idx = sorted01 (2 ^ w * 2 ^ m) (sumWeights (2 ^ w) ws) idx :=
  ttsort_vpmWith_sorts f4_4 f4_4_wf f4_4_valid w m b k hb hM z0 z1 z2 z3 h0 h1 h2 h3

theorem ttsort_vpm4d4_sorts (w m b k : Nat) (hb : b = 2 ∨ b = 4) (hM : 2 ^ m = 4 * (b * 4 ^ k))
    (z0 z1 z2 z3 : Nat → Nat)
    (h0 : ∀ c, c < 2 ^ w → z0 c ≤ b * 4 ^ k) (h1 : ∀ c, c < 2 ^ w → z1 c ≤ b * 4 ^ k)
    (h2 : ∀ c, c < 2 ^ w → z2 c ≤ b * 4 ^ k) (h3 : ∀ c, c < 2 ^ w → z3 c ≤ b * 4 ^ k) :
    let cols := fun c => vpmMerge4D4 b k (quarterInterleave (z0 c) (z1 c) (z2 c) (z3 c))
    let ws := fun c => 2 ^ m - (z0 c + z1 c + z2 c + z3 c)
    ∀ idx, idx < 2 ^ w * 2 ^ m → vtMergeCols m w cols idx = sorted01 (2 ^ w * 2 ^ m) (sumWeights (2 ^ w) ws) idx :=
  ttsort_vpmWith_sorts f4_4_d4 f4_4_d4_wf f4_4_d4_valid w m b k hb hM z0 z1 z2 z3 h0 h1 h2 h3

/-- Reversing a `K * Q` array maps chunk `j`, offset `i` to chunk `K - 1 - j`, offset `Q - 1 - i`. -/
theorem mod3_mirror_index (K Q j i : Nat) (hj : j < K) (hi : i < Q) :
    K * Q - 1 - (j * Q + i) = (K - 1 - j) * Q + (Q - 1 - i) := by
  have h : (K - 1 - j) * Q + j * Q + Q = K * Q :=
    calc (K - 1 - j) * Q + j * Q + Q = (K - 1 - j + j + 1) * Q := by rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
      _ = K * Q := by rw [show K - 1 - j + j + 1 = K by omega]
  omega

/-- Distinct residues `t1 ≠ t2 < stride` yield disjoint index sets `{t + stride * w}`. -/
theorem vf4_4_blk_lane_disjoint (stride t1 t2 w1 w2 : Nat)
    (ht1 : t1 < stride) (ht2 : t2 < stride) (hne : t1 ≠ t2) :
    t1 + stride * w1 ≠ t2 + stride * w2 := by
  intro heq
  have h1 : (t1 + stride * w1) % stride = t1 := by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht1]
  have h2 : (t2 + stride * w2) % stride = t2 := by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht2]
  exact hne (h1.symm.trans (heq ▸ h2))

end VpmSort
