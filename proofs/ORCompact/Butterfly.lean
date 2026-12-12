module

public import ORCompact.Spec

@[expose] public section

namespace ORCompact

/-- Applies `cswap` to `(b0 + i, b1 + i)` for `0 ≤ i < len` under predicate `pred`. -/
def swapRange {α : Type} (xs : List α) (b0 b1 : Nat) (pred : Nat → Bool) : Nat → List α
  | 0     => xs
  | k + 1 => cswap (swapRange xs b0 b1 pred k) (b0 + k) (b1 + k) (pred k)

theorem swapRange_perm {α : Type} (xs : List α) (b0 b1 : Nat) (pred : Nat → Bool) (len : Nat) :
    (swapRange xs b0 b1 pred len).Perm xs := by
  induction len with | zero => exact List.Perm.refl _ | succ _ ih => exact (cswap_perm _ _ _ _).trans ih

theorem swapRange_length {α : Type} (xs : List α) (b0 b1 : Nat) (pred : Nat → Bool) (len : Nat) :
    (swapRange xs b0 b1 pred len).length = xs.length := by
  induction len with | zero => rfl | succ _ ih => rw [swapRange, cswap_length, ih]

theorem swapRange_getElem? {α : Type} (xs : List α) (b0 b1 : Nat) (pred : Nat → Bool)
    (len : Nat) (hdisj : b0 + len ≤ b1) (hhi : b1 + len ≤ xs.length) (k : Nat) :
    (swapRange xs b0 b1 pred len)[k]? =
      if b0 ≤ k ∧ k < b0 + len then if pred (k - b0) then xs[b1 + (k - b0)]? else xs[k]?
      else if b1 ≤ k ∧ k < b1 + len then if pred (k - b1) then xs[b0 + (k - b1)]? else xs[k]?
      else xs[k]? := by
  induction len generalizing k with
  | zero => simp [swapRange, show ¬(b0 ≤ k ∧ k < b0) by omega, show ¬(b1 ≤ k ∧ k < b1) by omega]
  | succ n ih =>
    have hlen := swapRange_length xs b0 b1 pred n
    rw [swapRange, cswap_getElem? _ (b0 + n) (b1 + n) k (pred n) (by omega) (by omega)]
    have ih' := fun x => ih (by omega) (by omega) x
    by_cases hk0 : k = b0 + n
    · subst hk0; simp only [show b0 + n ≠ b1 + n by omega, ↓reduceIte,
        show b0 ≤ b0 + n ∧ b0 + n < b0 + (n + 1) by omega, Nat.add_sub_cancel_left]
      cases pred n <;> simp [ih', show ¬(b0 + n < b0 + n) by omega, show ¬(b1 ≤ b0 + n) by omega,
        show ¬(b1 + n < b0 + n) by omega, show ¬(b1 + n < b1 + n) by omega]
    · by_cases hk1 : k = b1 + n
      · subst hk1; simp only [↓reduceIte, show ¬(b0 ≤ b1 + n ∧ b1 + n < b0 + (n + 1)) by omega,
          show b1 ≤ b1 + n ∧ b1 + n < b1 + (n + 1) by omega, Nat.add_sub_cancel_left]
        cases pred n <;> simp [ih', show ¬(b0 + n < b0 + n) by omega, show ¬(b1 ≤ b0 + n) by omega,
          show ¬(b1 + n < b0 + n) by omega, show ¬(b1 + n < b1 + n) by omega]
      · simp only [hk0, hk1, ↓reduceIte, ite_self, ih' k,
          show (b0 ≤ k ∧ k < b0 + n) ↔ (b0 ≤ k ∧ k < b0 + (n + 1)) by omega,
          show (b1 ≤ k ∧ k < b1 + n) ↔ (b1 ≤ k ∧ k < b1 + (n + 1)) by omega]

/-- Applies stage-`s` butterfly swaps to the first `numBlocks` blocks of size `2 * 2^s`. -/
def butterflyBlocks {α : Type} (s : Nat) (m : Nat → Bool) (z : Nat) : Nat → List α → List α
  | 0,     xs => xs
  | B + 1, xs =>
    let d := 2 ^ s; let base := B * (2 * d)
    swapRange (butterflyBlocks s m z B xs) base (base + d) (butterflySwap s (z + countBefore m (base + d))) d

theorem butterflyBlocks_perm {α : Type} (s : Nat) (m : Nat → Bool) (z numBlocks : Nat) (xs : List α) :
    (butterflyBlocks s m z numBlocks xs).Perm xs := by
  induction numBlocks with | zero => exact List.Perm.refl _ | succ _ ih => exact (swapRange_perm _ _ _ _ _).trans ih

theorem butterflyBlocks_length {α : Type} (s : Nat) (m : Nat → Bool) (z numBlocks : Nat) (xs : List α) :
    (butterflyBlocks s m z numBlocks xs).length = xs.length := by
  induction numBlocks with | zero => rfl | succ _ ih => rw [butterflyBlocks, swapRange_length, ih]

theorem butterflyBlocks_getElem? {α : Type} (s : Nat) (m : Nat → Bool) (z numBlocks : Nat)
    (xs : List α) (hhi : numBlocks * (2 * 2 ^ s) ≤ xs.length) (k : Nat) :
    (butterflyBlocks s m z numBlocks xs)[k]? =
      if k < numBlocks * (2 * 2 ^ s) then
        let B := k / (2 * 2 ^ s); let off := k % (2 * 2 ^ s); let base := B * (2 * 2 ^ s)
        let pM := z + countBefore m (base + 2 ^ s)
        if off < 2 ^ s then
          if butterflySwap s pM off then xs[base + 2 ^ s + off]? else xs[base + off]?
        else
          if butterflySwap s pM (off - 2 ^ s) then xs[base + (off - 2 ^ s)]? else xs[base + 2 ^ s + (off - 2 ^ s)]?
      else xs[k]? := by
  induction numBlocks generalizing k with
  | zero => simp [butterflyBlocks]
  | succ B ih =>
    have hblk_pos : 0 < 2 * 2 ^ s := by have := Nat.pow_pos (a := 2) (n := s) (by omega); omega
    have hsucc : (B + 1) * (2 * 2 ^ s) = B * (2 * 2 ^ s) + 2 * 2 ^ s := Nat.succ_mul B _
    have hlen := butterflyBlocks_length s m z B xs
    rw [butterflyBlocks, swapRange_getElem? _ (B * (2 * 2 ^ s)) (B * (2 * 2 ^ s) + 2 ^ s) _ (2 ^ s)
      (by omega) (by rw [hlen]; omega) k]
    have ih' := fun x => ih (by omega) x
    by_cases hltB : k < B * (2 * 2 ^ s)
    · simp only [show ¬(B * (2 * 2 ^ s) ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s) by omega,
        show ¬(B * (2 * 2 ^ s) + 2 ^ s ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s + 2 ^ s) by omega,
        ↓reduceIte, ih' k, hltB, show k < (B + 1) * (2 * 2 ^ s) by omega]
    · by_cases hltS : k < (B + 1) * (2 * 2 ^ s)
      · have hdiv : k / (2 * 2 ^ s) = B := by
          have := (Nat.le_div_iff_mul_le hblk_pos).mpr (by omega : B * (2 * 2 ^ s) ≤ k)
          have := (Nat.div_lt_iff_lt_mul hblk_pos).mpr (by omega : k < (B + 1) * (2 * 2 ^ s)); omega
        have hmod : k % (2 * 2 ^ s) = k - B * (2 * 2 ^ s) := by
          have := Nat.div_add_mod k (2 * 2 ^ s); rw [hdiv, Nat.mul_comm] at this; omega
        by_cases hhalf : k < B * (2 * 2 ^ s) + 2 ^ s
        · simp only [show B * (2 * 2 ^ s) ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s by omega,
            ↓reduceIte, hltS, hdiv, hmod, show k - B * (2 * 2 ^ s) < 2 ^ s by omega]
          rw [ih' (B * (2 * 2 ^ s) + 2 ^ s + (k - B * (2 * 2 ^ s))), ih' k]
          simp [show ¬(B * (2 * 2 ^ s) + 2 ^ s + (k - B * (2 * 2 ^ s)) < B * (2 * 2 ^ s)) by omega,
            hltB, show B * (2 * 2 ^ s) + (k - B * (2 * 2 ^ s)) = k by omega]
        · simp only [show ¬(B * (2 * 2 ^ s) ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s) by omega,
            show B * (2 * 2 ^ s) + 2 ^ s ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s + 2 ^ s by omega,
            ↓reduceIte, hltS, hdiv, hmod, show ¬(k - B * (2 * 2 ^ s) < 2 ^ s) by omega]
          rw [show k - B * (2 * 2 ^ s) - 2 ^ s = k - (B * (2 * 2 ^ s) + 2 ^ s) by omega,
            ih' (B * (2 * 2 ^ s) + (k - (B * (2 * 2 ^ s) + 2 ^ s))), ih' k]
          simp [show ¬(B * (2 * 2 ^ s) + (k - (B * (2 * 2 ^ s) + 2 ^ s)) < B * (2 * 2 ^ s)) by omega,
            hltB, show B * (2 * 2 ^ s) + 2 ^ s + (k - (B * (2 * 2 ^ s) + 2 ^ s)) = k by omega]
      · simp only [show ¬(B * (2 * 2 ^ s) ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s) by omega,
          show ¬(B * (2 * 2 ^ s) + 2 ^ s ≤ k ∧ k < B * (2 * 2 ^ s) + 2 ^ s + 2 ^ s) by omega,
          ↓reduceIte, hltS, ih' k, hltB]

/-- Stages `0 .. s - 1` of the power-of-2 butterfly compaction on `2^k` elements. -/
def orcompactStages {α : Type} (k : Nat) (m : Nat → Bool) (z : Nat) : Nat → List α → List α
  | 0,     xs => xs
  | s + 1, xs => butterflyBlocks s m z (2 ^ (k - 1 - s)) (orcompactStages k m z s xs)

/-- Power-of-2 butterfly compaction on `2^k` elements starting at cyclic offset `z`. -/
def orcompactPow2 {α : Type} (k : Nat) (xs : List α) (m : Nat → Bool) (z : Nat) : List α :=
  orcompactStages k m z k xs

private theorem butterfly_route {α : Type} (s : Nat) (m : Nat → Bool) (z B t : Nat) (cur : List α) (right : Bool)
    (hsw : butterflySwap s (z + countBefore m (B * (2 * 2 ^ s) + 2 ^ s)) (t % 2 ^ s) =
      (right ^^ (((t >>> s) &&& 1) == 1))) :
    (if t % (2 * 2 ^ s) < 2 ^ s then
      if butterflySwap s (z + countBefore m (B * (2 * 2 ^ s) + 2 ^ s)) (t % (2 * 2 ^ s)) = true then
        cur[B * (2 * 2 ^ s) + 2 ^ s + t % (2 * 2 ^ s)]?
      else cur[B * (2 * 2 ^ s) + t % (2 * 2 ^ s)]?
    else
      if butterflySwap s (z + countBefore m (B * (2 * 2 ^ s) + 2 ^ s)) (t % (2 * 2 ^ s) - 2 ^ s) = true then
        cur[B * (2 * 2 ^ s) + (t % (2 * 2 ^ s) - 2 ^ s)]?
      else cur[B * (2 * 2 ^ s) + 2 ^ s + (t % (2 * 2 ^ s) - 2 ^ s)]?) =
    cur[B * (2 * 2 ^ s) + (if right then 2 ^ s else 0) + t % 2 ^ s]? := by
  have hi_lt : t % 2 ^ s < 2 ^ s := Nat.mod_lt t (Nat.pow_pos (by omega))
  have hmod_dec : t % (2 * 2 ^ s) = (if ((t >>> s) &&& 1) == 1 then 2 ^ s else 0) + t % 2 ^ s := by
    rw [show 2 * 2 ^ s = 2 ^ (s + 1) by rw [Nat.pow_succ]; omega]; exact mod_two_pow_succ t s
  cases right <;> cases hb : (((t >>> s) &&& 1) == 1)
  · rw [show t % (2 * 2 ^ s) = t % 2 ^ s by rw [hmod_dec, hb]; simp, ite_eq_left hi_lt, hsw, hb]; simp
  · rw [show t % (2 * 2 ^ s) = 2 ^ s + t % 2 ^ s by rw [hmod_dec, hb]; simp,
        ite_eq_right (by omega), Nat.add_sub_cancel_left, hsw, hb]; simp
  · rw [show t % (2 * 2 ^ s) = t % 2 ^ s by rw [hmod_dec, hb]; simp, ite_eq_left hi_lt, hsw, hb]; simp
  · rw [show t % (2 * 2 ^ s) = 2 ^ s + t % 2 ^ s by rw [hmod_dec, hb]; simp,
        ite_eq_right (by omega), Nat.add_sub_cancel_left, hsw, hb]; simp

private theorem orcompactStages_spec {α : Type} (k : Nat) (xs : List α) (m : Nat → Bool) (z : Nat)
    (hlen : xs.length = 2 ^ k) (s : Nat) (hs : s ≤ k) :
    (orcompactStages k m z s xs).Perm xs ∧
    ∀ j, j < 2 ^ k → m j = true →
      (orcompactStages k m z s xs)[(j / 2 ^ s) * 2 ^ s + (z + countBefore m j) % 2 ^ s]? = xs[j]? := by
  induction s with
  | zero => exact ⟨List.Perm.refl _, fun j _ _ => by simp [orcompactStages, Nat.mod_one]⟩
  | succ s ih =>
    rcases ih (by omega) with ⟨hperm, hpos⟩
    have hprev_len : (orcompactStages k m z s xs).length = 2 ^ k := hperm.length_eq.trans hlen
    have hmul : 2 ^ (k - 1 - s) * (2 * 2 ^ s) = 2 ^ k := by
      rw [show 2 * 2 ^ s = 2 ^ (s + 1) by rw [Nat.pow_succ]; omega, ← Nat.pow_add, show k - 1 - s + (s + 1) = k by omega]
    have hpow : 2 ^ (s + 1) = 2 * 2 ^ s := by rw [Nat.pow_succ]; omega
    have hd_pos : 0 < 2 ^ s := Nat.pow_pos (by omega)
    refine ⟨(butterflyBlocks_perm s m z _ _).trans hperm, fun j hj hm => ?_⟩
    let B := j / (2 * 2 ^ s); let base := B * (2 * 2 ^ s)
    let t := z + countBefore m j; let pM := z + countBefore m (base + 2 ^ s)
    have hbase_comm : base = (2 * 2 ^ s) * B := Nat.mul_comm B (2 * 2 ^ s)
    have hdiv_mod_j : base + j % (2 * 2 ^ s) = j := hbase_comm ▸ Nat.div_add_mod j (2 * 2 ^ s)
    have hB_lt : B < 2 ^ (k - 1 - s) := Nat.lt_of_mul_lt_mul_right (by rw [hmul]; omega : B * (2 * 2 ^ s) < 2 ^ (k - 1 - s) * (2 * 2 ^ s))
    have hdst_lt : base + t % (2 * 2 ^ s) < 2 ^ k := by
      have h1 := Nat.mul_le_mul_right (2 * 2 ^ s) (show B + 1 ≤ 2 ^ (k - 1 - s) by omega)
      rw [Nat.succ_mul, hmul] at h1; have := Nat.mod_lt t (show 0 < 2 * 2 ^ s by omega); omega
    have hdst_div : (base + t % (2 * 2 ^ s)) / (2 * 2 ^ s) = B := by
      rw [hbase_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt (Nat.mod_lt t (by omega)), Nat.add_zero]
    have hdst_mod : (base + t % (2 * 2 ^ s)) % (2 * 2 ^ s) = t % (2 * 2 ^ s) := by
      rw [hbase_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (Nat.mod_lt t (by omega))]
    rw [orcompactStages, hpow]
    change (butterflyBlocks s m z (2 ^ (k - 1 - s)) (orcompactStages k m z s xs))[base + t % (2 * 2 ^ s)]? = xs[j]?
    rw [butterflyBlocks_getElem? s m z (2 ^ (k - 1 - s)) _ (by rw [hprev_len, hmul]; exact Nat.le_refl _),
        ite_eq_left (by rw [hmul]; exact hdst_lt)]
    dsimp only; rw [hdst_div, hdst_mod]
    have h2B : 2 * B * 2 ^ s = base := by dsimp [base]; rw [Nat.mul_comm 2 B, Nat.mul_assoc]
    by_cases hside : j < base + 2 ^ s
    · have hdiv_s : j / 2 ^ s = 2 * B := by
        have := (Nat.le_div_iff_mul_le hd_pos).mpr (by rw [h2B]; omega : (2 * B) * 2 ^ s ≤ j)
        have := (Nat.div_lt_iff_lt_mul hd_pos).mpr (by rw [Nat.add_mul, Nat.one_mul, h2B]; omega : j < (2 * B + 1) * 2 ^ s); omega
      have hprev := hpos j hj hm; rw [hdiv_s, h2B] at hprev
      have hsw := butterflySwap_left s pM t (by have := countBefore_sub_le m (Nat.le_of_lt hside); omega)
        (by have := countBefore_lt_of_true m hside hm; omega)
      have hroute := butterfly_route s m z B t (orcompactStages k m z s xs) false (by simpa using hsw)
      exact hroute.trans (by simpa [base] using hprev)
    · have hj_hi : j < base + 2 * 2 ^ s := by have := Nat.mod_lt j (show 0 < 2 * 2 ^ s by omega); omega
      have hdiv_s : j / 2 ^ s = 2 * B + 1 := by
        have := (Nat.le_div_iff_mul_le hd_pos).mpr (by rw [Nat.add_mul, Nat.one_mul, h2B]; omega : (2 * B + 1) * 2 ^ s ≤ j)
        have := (Nat.div_lt_iff_lt_mul hd_pos).mpr (by rw [Nat.add_mul, h2B]; omega : j < (2 * B + 2) * 2 ^ s); omega
      have hprev := hpos j hj hm; rw [hdiv_s, Nat.add_mul, Nat.one_mul, h2B] at hprev
      have hsw := butterflySwap_right s pM t (by have := countBefore_mono m (show base + 2 ^ s ≤ j by omega); omega)
        (by have := countBefore_sub_le m (show base + 2 ^ s ≤ j by omega); omega)
      have hroute := butterfly_route s m z B t (orcompactStages k m z s xs) true (by simpa using hsw)
      exact hroute.trans (by simpa [base] using hprev)

/-- `orcompactPow2` yields a cyclic stable compaction at offset `z` for any list of length `2^k`. -/
theorem orcompact_pow2_correct {α : Type} (k : Nat) (xs : List α) (m : Nat → Bool) (z : Nat)
    (hlen : xs.length = 2 ^ k) : CyclicCompacted xs (orcompactPow2 k xs m z) m z := by
  rcases orcompactStages_spec k xs m z hlen k (Nat.le_refl k) with ⟨hperm, hpos⟩
  refine ⟨hperm, fun j hj hm => ?_⟩
  have h := hpos j (by omega) hm
  rw [Nat.div_eq_of_lt (by omega : j < 2 ^ k), Nat.zero_mul, Nat.zero_add] at h
  simpa [orcompactPow2, hlen] using h

end ORCompact
