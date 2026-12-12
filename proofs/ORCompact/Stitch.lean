module

public import ORCompact.Spec
public import ORCompact.Butterfly

@[expose] public section

namespace ORCompact

/-- Stitches a compacted prefix `A` (`mA` marks, `A.length < 2^p`) with a power-of-2 block `B` (`B.length = 2^p`). -/
def orcompactStitch {α : Type} (A : List α) (mA : Nat) (B : List α) (mB : Nat → Bool) (p : Nat) : List α :=
  let P := 2 ^ p; let zB := (P - A.length + mA) % P
  swapRange (A ++ orcompactPow2 p B mB zB) 0 P (fun i => decide (i ≥ mA)) A.length

theorem orcompact_stitch_correct {α : Type} (origA A B : List α) (mA_fn mB : Nat → Bool) (p : Nat)
    (hA : CyclicCompacted origA A mA_fn 0) (hB_len : B.length = 2 ^ p) (hLP : origA.length < 2 ^ p) :
    let mAB := fun j => if j < origA.length then mA_fn j else mB (j - origA.length)
    CyclicCompacted (origA ++ B) (orcompactStitch A (countBefore mA_fn origA.length) B mB p) mAB 0 := by
  intro mAB
  have hAL : A.length = origA.length := hA.1.length_eq
  have hmA_le := countBefore_le mA_fn origA.length
  let zB := (2 ^ p - origA.length + countBefore mA_fn origA.length) % 2 ^ p
  have hBc := orcompact_pow2_correct p B mB zB hB_len
  have hBc_len : (orcompactPow2 p B mB zB).length = 2 ^ p := hBc.1.length_eq.trans hB_len
  refine ⟨by unfold orcompactStitch; rw [hAL]; exact (swapRange_perm _ _ _ _ _).trans (List.Perm.append hA.1 hBc.1), fun j hj hm => ?_⟩
  have htot : (origA ++ B).length = origA.length + 2 ^ p := by simp [hB_len]
  have hcnt_lt : countBefore mAB j < origA.length + 2 ^ p := by have := countBefore_le mAB j; omega
  rw [Nat.zero_add, htot, Nat.mod_eq_of_lt hcnt_lt]
  unfold orcompactStitch; rw [hAL]
  rw [swapRange_getElem? _ 0 (2 ^ p) _ origA.length (by omega) (by rw [List.length_append, hAL, hBc_len]; omega)]
  by_cases hjL : j < origA.length
  · have hmA_j : mA_fn j = true := by simpa [mAB, hjL] using hm
    have hcnt_eq : countBefore mAB j = countBefore mA_fn j := countBefore_congr fun i hi => by simp [mAB, show i < origA.length by omega]
    have hr_lt := countBefore_lt_of_true mA_fn hjL hmA_j
    rw [hcnt_eq]; simp only [show 0 ≤ countBefore mA_fn j ∧ countBefore mA_fn j < 0 + origA.length by omega,
      ↓reduceIte, Nat.sub_zero, show ¬(countBefore mA_fn j ≥ countBefore mA_fn origA.length) by omega, decide_false, Bool.false_eq_true]
    rw [List.getElem?_append_left (by omega), List.getElem?_append_left hjL]
    have hAj := hA.2 j hjL hmA_j; rwa [Nat.zero_add, Nat.mod_eq_of_lt (by omega : countBefore mA_fn j < origA.length)] at hAj
  · have hmB_j : mB (j - origA.length) = true := by simpa [mAB, hjL] using hm
    have hcnt_eq : countBefore mAB j = countBefore mA_fn origA.length + countBefore mB (j - origA.length) := by
      have hs := countBefore_add mAB origA.length (j - origA.length); rw [Nat.add_sub_cancel' (by omega)] at hs
      have h1 : countBefore mAB origA.length = countBefore mA_fn origA.length :=
        countBefore_congr fun i hi => by simp [mAB, hi]
      have h2 : countBefore (fun x => mAB (origA.length + x)) (j - origA.length) = countBefore mB (j - origA.length) :=
        countBefore_congr fun x _ => by simp [mAB, show ¬(origA.length + x < origA.length) by omega]
      omega
    let r := countBefore mB (j - origA.length)
    have hr_lt : r < 2 ^ p := by have := countBefore_le mB (j - origA.length); omega
    have hBcj := hBc.2 (j - origA.length) (by omega) hmB_j
    rw [hB_len, show (zB + r) % 2 ^ p = (2 ^ p - origA.length + countBefore mA_fn origA.length + r) % 2 ^ p by
      dsimp [zB]; rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]] at hBcj
    rw [hcnt_eq, List.getElem?_append_right (by omega : origA.length ≤ j)]
    split
    · split
      · rw [Nat.sub_zero, List.getElem?_append_right (by omega), hAL,
          show 2 ^ p + (countBefore mA_fn origA.length + r) - origA.length =
            (2 ^ p - origA.length + countBefore mA_fn origA.length + r) % 2 ^ p by rw [Nat.mod_eq_of_lt (by omega)]; omega]
        exact hBcj
      · rename_i _ h2; simp at h2
    · have hidx : countBefore mA_fn origA.length + r - origA.length =
          (2 ^ p - origA.length + countBefore mA_fn origA.length + r) % 2 ^ p := by
        rw [show 2 ^ p - origA.length + countBefore mA_fn origA.length + r =
          2 ^ p + (countBefore mA_fn origA.length + r - origA.length) by omega, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
      split
      · split
        · rename_i _ _ hge; simp at hge; omega
        · rw [List.getElem?_append_right (by omega), hAL, hidx]; exact hBcj
      · rw [List.getElem?_append_right (by omega), hAL, hidx]; exact hBcj

/-- Binary decomposition loop over ascending power-of-2 blocks of `rest`. -/
def orcompactAnyLoop {α : Type} (b : Nat) : Nat → List α → Nat → List α → (Nat → Bool) → List α
  | 0,     acc, _,    _,    _     => acc
  | r + 1, acc, accM, rest, mRest =>
    let rem := r + 1
    if rem % 2 == 1 then
      let P := 2 ^ b
      orcompactAnyLoop (b + 1) (rem / 2)
        (orcompactStitch acc accM (rest.take P) mRest b)
        (accM + countBefore mRest P) (rest.drop P) (fun j => mRest (P + j))
    else
      orcompactAnyLoop (b + 1) (rem / 2) acc accM rest mRest
termination_by rem => rem

/-- Stable compaction for lists of arbitrary length via ascending power-of-2 stitching. -/
def orcompactAny {α : Type} (xs : List α) (m : Nat → Bool) : List α :=
  orcompactAnyLoop 0 xs.length [] 0 xs m

private theorem orcompactAnyLoop_spec {α : Type} :
    ∀ (rem b : Nat) (origP acc rest : List α) (mOrig mRest : Nat → Bool),
      rest.length = rem * 2 ^ b → origP.length < 2 ^ b → CyclicCompacted origP acc mOrig 0 →
      (∀ j, j < rest.length → mRest j = mOrig (origP.length + j)) →
      CyclicCompacted (origP ++ rest)
        (orcompactAnyLoop b rem acc (countBefore mOrig origP.length) rest mRest) mOrig 0 := by
  intro rem; refine Nat.strongRecOn rem fun rem ih b origP acc rest mOrig mRest hrest_len hP_lt hacc hm_shift => ?_
  cases rem with
  | zero =>
    have hnil : rest = [] := List.eq_nil_of_length_eq_zero (by simpa using hrest_len)
    subst hnil; simpa [orcompactAnyLoop] using hacc
  | succ r =>
    have hdiv_lt : (r + 1) / 2 < r + 1 := Nat.div_lt_self (by omega) (by omega)
    have hpow : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ]; omega
    unfold orcompactAnyLoop
    by_cases hodd : (r + 1) % 2 = 1
    · simp only [hodd, beq_self_eq_true, ↓reduceIte]
      have hP_le : 2 ^ b ≤ rest.length := hrest_len ▸ Nat.le_mul_of_pos_left _ (by omega)
      have hB_len : (rest.take (2 ^ b)).length = 2 ^ b := by simp [hP_le]
      have hrest'_len : (rest.drop (2 ^ b)).length = ((r + 1) / 2) * 2 ^ (b + 1) := by
        calc (rest.drop (2 ^ b)).length = (r + 1) * 2 ^ b - 2 ^ b := by simp [List.length_drop, hrest_len]
          _ = (2 * ((r + 1) / 2) + 1) * 2 ^ b - 2 ^ b := by congr 2; omega
          _ = ((r + 1) / 2) * 2 ^ (b + 1) := by rw [Nat.add_mul, Nat.one_mul, Nat.add_sub_cancel, hpow, Nat.mul_comm 2, Nat.mul_assoc]
      have hst := orcompact_stitch_correct origP acc (rest.take (2 ^ b)) mOrig mRest b hacc hB_len hP_lt
      have hm_eq : ∀ j, j < (origP ++ rest.take (2 ^ b)).length →
          (if j < origP.length then mOrig j else mRest (j - origP.length)) = mOrig j := fun j hj => by
        by_cases h1 : j < origP.length
        · simp [h1]
        · simp only [h1, ↓reduceIte]; rw [hm_shift (j - origP.length) (by simp [hB_len] at hj; omega), Nat.add_sub_cancel' (by omega)]
      have hst' : CyclicCompacted (origP ++ rest.take (2 ^ b))
          (orcompactStitch acc (countBefore mOrig origP.length) (rest.take (2 ^ b)) mRest b) mOrig 0 :=
        ⟨hst.1, fun j hj hm => by
          have h2 := hst.2 j hj (by dsimp only; rw [hm_eq j hj]; exact hm)
          rwa [countBefore_congr fun i hi => hm_eq i (by omega)] at h2⟩
      rw [show countBefore mOrig origP.length + countBefore mRest (2 ^ b) =
            countBefore mOrig (origP ++ rest.take (2 ^ b)).length by
          rw [List.length_append, hB_len, countBefore_add]; congr 1; exact countBefore_congr fun j hj => hm_shift j (by omega)]
      have hrec := ih ((r + 1) / 2) hdiv_lt (b + 1) (origP ++ rest.take (2 ^ b)) _ (rest.drop (2 ^ b))
        mOrig (fun j => mRest (2 ^ b + j)) hrest'_len (by simp [hB_len, hpow]; omega) hst'
        (fun j hj => by rw [hm_shift (2 ^ b + j) (by simp at hj; omega), List.length_append, hB_len, Nat.add_assoc])
      rwa [List.append_assoc, List.take_append_drop] at hrec
    · simp only [show ((r + 1) % 2 == 1) = false by simp [show (r + 1) % 2 = 0 by omega], Bool.false_eq_true, ↓reduceIte]
      have hrest'_len : rest.length = ((r + 1) / 2) * 2 ^ (b + 1) := by
        calc rest.length = (r + 1) * 2 ^ b := hrest_len
          _ = (2 * ((r + 1) / 2)) * 2 ^ b := by congr 1; omega
          _ = ((r + 1) / 2) * 2 ^ (b + 1) := by rw [hpow, Nat.mul_comm 2, Nat.mul_assoc]
      exact ih ((r + 1) / 2) hdiv_lt (b + 1) origP acc rest mOrig mRest hrest'_len (by rw [hpow]; omega) hacc hm_shift

/-- `orcompactAny xs m` permutes `xs` so every marked `xs[j]` sits at `countBefore m j`. -/
theorem orcompact_any_correct {α : Type} (xs : List α) (m : Nat → Bool) :
    (orcompactAny xs m).Perm xs ∧
    ∀ j, j < xs.length → m j = true → (orcompactAny xs m)[countBefore m j]? = xs[j]? := by
  have h := orcompactAnyLoop_spec xs.length 0 [] [] xs m m (by simp) (by simp)
    ⟨List.Perm.refl _, fun _ h => by simp at h⟩ (fun _ _ => by simp)
  simp only [List.nil_append] at h
  refine ⟨h.1, fun j hj hm => ?_⟩
  have hj_pos := h.2 j hj hm
  rwa [Nat.zero_add, Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (countBefore_le m j) hj)] at hj_pos

end ORCompact
