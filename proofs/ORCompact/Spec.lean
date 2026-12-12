module

@[expose] public section

namespace ORCompact

/-- Number of indices `< i` where `m` holds. -/
def countBefore (m : Nat → Bool) : Nat → Nat
  | 0     => 0
  | i + 1 => countBefore m i + if m i then 1 else 0

theorem countBefore_zero (m : Nat → Bool) : countBefore m 0 = 0 := rfl

theorem countBefore_le (m : Nat → Bool) (i : Nat) : countBefore m i ≤ i := by
  induction i with | zero => exact Nat.le_refl 0 | succ k ih => simp only [countBefore]; cases m k <;> simp <;> omega

theorem countBefore_mono (m : Nat → Bool) {i j : Nat} (hij : i ≤ j) :
    countBefore m i ≤ countBefore m j := by
  induction j with
  | zero => rw [show i = 0 by omega]; exact Nat.le_refl 0
  | succ k ih =>
    by_cases h : i ≤ k
    · have := ih h; simp only [countBefore]; cases m k <;> simp <;> omega
    · rw [show i = k + 1 by omega]; exact Nat.le_refl _

theorem countBefore_lt_of_true (m : Nat → Bool) {i j : Nat} (hij : i < j) (hm : m i = true) :
    countBefore m i < countBefore m j := by
  have h1 : countBefore m (i + 1) = countBefore m i + 1 := by simp [countBefore, hm]
  have h2 := countBefore_mono m (show i + 1 ≤ j by omega); omega

theorem countBefore_add (m : Nat → Bool) (a b : Nat) :
    countBefore m (a + b) = countBefore m a + countBefore (fun j => m (a + j)) b := by
  induction b with | zero => simp [countBefore] | succ k ih => rw [Nat.add_succ, countBefore, countBefore, ih]; omega

theorem countBefore_sub_le (m : Nat → Bool) {a b : Nat} (hab : a ≤ b) :
    countBefore m b - countBefore m a ≤ b - a := by
  have h1 := countBefore_add m a (b - a); rw [Nat.add_sub_cancel' hab] at h1
  have := countBefore_le (fun j => m (a + j)) (b - a); omega

theorem countBefore_congr {m1 m2 : Nat → Bool} {n : Nat}
    (h : ∀ j, j < n → m1 j = m2 j) : countBefore m1 n = countBefore m2 n := by
  induction n with | zero => rfl | succ k ih => simp only [countBefore, ih fun j hj => h j (by omega), h k (by omega)]

/-- `out` is a permutation of `xs` placing each marked `xs[j]` at `(z + countBefore m j) % xs.length`. -/
def CyclicCompacted {α : Type} (xs out : List α) (m : Nat → Bool) (z : Nat) : Prop :=
  out.Perm xs ∧ ∀ j, j < xs.length → m j = true → out[(z + countBefore m j) % xs.length]? = xs[j]?

/-- Butterfly stage-`s` swap predicate for midpoint prefix sum `pM` and lane offset `i < 2^s`. -/
def butterflySwap (s pM i : Nat) : Bool :=
  decide (i ≥ pM % 2 ^ s) ^^ (((pM >>> s) &&& 1) == 1)

theorem bit_at_eq_div_mod (x s : Nat) :
    (((x >>> s) &&& 1) == 1) = decide ((x / 2 ^ s) % 2 = 1) := by
  rw [Nat.shiftRight_eq_div_pow, Nat.and_one_is_mod]
  have : (x / 2 ^ s) % 2 = 0 ∨ (x / 2 ^ s) % 2 = 1 := by omega
  rcases this with h | h <;> simp [h]

theorem mod_two_pow_succ (t s : Nat) :
    t % 2 ^ (s + 1) = (if ((t >>> s) &&& 1) == 1 then 2 ^ s else 0) + t % 2 ^ s := by
  rw [bit_at_eq_div_mod]
  have hd : 0 < 2 ^ s := Nat.pow_pos (by omega)
  have hdiv := Nat.div_add_mod t (2 ^ s); have hq := Nat.div_add_mod (t / 2 ^ s) 2
  have hml := Nat.mod_lt t hd
  have hrem : 2 ^ s * ((t / 2 ^ s) % 2) + t % 2 ^ s < 2 ^ s * 2 := by
    have : (t / 2 ^ s) % 2 = 0 ∨ (t / 2 ^ s) % 2 = 1 := by omega
    rcases this with h | h <;> simp [h] <;> omega
  have ht : t = (2 ^ s * 2) * ((t / 2 ^ s) / 2) + (2 ^ s * ((t / 2 ^ s) % 2) + t % 2 ^ s) := by
    calc t = 2 ^ s * (t / 2 ^ s) + t % 2 ^ s := hdiv.symm
      _ = 2 ^ s * (2 * (t / 2 ^ s / 2) + t / 2 ^ s % 2) + t % 2 ^ s := by rw [hq]
      _ = _ := by rw [Nat.mul_add, ← Nat.mul_assoc, Nat.add_assoc]
  conv => lhs; rw [Nat.pow_succ, ht, Nat.mul_add_mod, Nat.mod_eq_of_lt hrem]
  have : (t / 2 ^ s) % 2 = 0 ∨ (t / 2 ^ s) % 2 = 1 := by omega
  rcases this with h | h <;> simp [h]

/-- For a left-half target `t ∈ [pM - 2^s, pM)`, `butterflySwap` equals bit `s` of `t`. -/
theorem butterflySwap_left (s pM t : Nat) (hlo : pM ≤ t + 2 ^ s) (hhi : t < pM) :
    butterflySwap s pM (t % 2 ^ s) = (((t >>> s) &&& 1) == 1) := by
  unfold butterflySwap; rw [bit_at_eq_div_mod pM s, bit_at_eq_div_mod t s]
  have hd : 0 < 2 ^ s := Nat.pow_pos (by omega)
  have htp := Nat.div_add_mod t (2 ^ s); have hpp := Nat.div_add_mod pM (2 ^ s)
  have htm := Nat.mod_lt t hd; have hpm := Nat.mod_lt pM hd
  have hq_lo := Nat.div_le_div_right (c := 2 ^ s) (Nat.le_of_lt hhi)
  have hq_hi : pM / 2 ^ s ≤ t / 2 ^ s + 1 := by simpa [Nat.add_div_right t hd] using Nat.div_le_div_right (c := 2 ^ s) hlo
  by_cases hcmp : t % 2 ^ s ≥ pM % 2 ^ s
  · have hq : pM / 2 ^ s = t / 2 ^ s + 1 := by
      have : pM / 2 ^ s ≠ t / 2 ^ s := fun heq => by rw [heq] at hpp; omega
      omega
    rw [decide_eq_true hcmp, hq]
    have : (t / 2 ^ s) % 2 = 0 ∨ (t / 2 ^ s) % 2 = 1 := by omega
    rcases this with h | h <;> simp [h, Nat.add_mod]
  · have hq : pM / 2 ^ s = t / 2 ^ s := by
      have : pM / 2 ^ s ≠ t / 2 ^ s + 1 := fun heq => by rw [heq, Nat.mul_add, Nat.mul_one] at hpp; omega
      omega
    rw [decide_eq_false hcmp, hq, Bool.false_xor]

/-- For a right-half target `t ∈ [pM, pM + 2^s)`, `butterflySwap` equals the complement of bit `s` of `t`. -/
theorem butterflySwap_right (s pM t : Nat) (hlo : pM ≤ t) (hhi : t < pM + 2 ^ s) :
    butterflySwap s pM (t % 2 ^ s) = !(((t >>> s) &&& 1) == 1) := by
  unfold butterflySwap; rw [bit_at_eq_div_mod pM s, bit_at_eq_div_mod t s]
  have hd : 0 < 2 ^ s := Nat.pow_pos (by omega)
  have htp := Nat.div_add_mod t (2 ^ s); have hpp := Nat.div_add_mod pM (2 ^ s)
  have htm := Nat.mod_lt t hd; have hpm := Nat.mod_lt pM hd
  have hq_lo := Nat.div_le_div_right (c := 2 ^ s) hlo
  have hq_hi : t / 2 ^ s ≤ pM / 2 ^ s + 1 := by simpa [Nat.add_div_right pM hd] using Nat.div_le_div_right (c := 2 ^ s) (Nat.le_of_lt hhi)
  by_cases hcmp : t % 2 ^ s ≥ pM % 2 ^ s
  · have hq : t / 2 ^ s = pM / 2 ^ s := by
      have : t / 2 ^ s ≠ pM / 2 ^ s + 1 := fun heq => by rw [heq, Nat.mul_add, Nat.mul_one] at htp; omega
      omega
    rw [decide_eq_true hcmp, hq, Bool.true_xor]
  · have hq : t / 2 ^ s = pM / 2 ^ s + 1 := by
      have : t / 2 ^ s ≠ pM / 2 ^ s := fun heq => by rw [heq] at htp; omega
      omega
    rw [decide_eq_false hcmp, hq, Bool.false_xor]
    have : (pM / 2 ^ s) % 2 = 0 ∨ (pM / 2 ^ s) % 2 = 1 := by omega
    rcases this with h | h <;> simp [h, Nat.add_mod]

/-- Left and right targets with the same offset modulo `2^s` have complementary bits at position `s`. -/
theorem butterflySwap_conflict_free (s pM tL tR : Nat)
    (hL1 : pM ≤ tL + 2 ^ s) (hL2 : tL < pM) (hR1 : pM ≤ tR) (hR2 : tR < pM + 2 ^ s)
    (hmod : tL % 2 ^ s = tR % 2 ^ s) :
    (((tL >>> s) &&& 1) == 1) = !(((tR >>> s) &&& 1) == 1) := by
  have h1 := butterflySwap_left s pM tL hL1 hL2; rw [hmod] at h1
  exact h1.symm.trans (butterflySwap_right s pM tR hR1 hR2)

/-- Conditional swap of positions `i` and `j` when `sw = true` and both indices are in bounds. -/
def cswap {α : Type} (xs : List α) (i j : Nat) (sw : Bool) : List α :=
  if sw then match xs[i]?, xs[j]? with | some a, some b => (xs.set i b).set j a | _, _ => xs else xs

theorem cswap_length {α : Type} (xs : List α) (i j : Nat) (sw : Bool) : (cswap xs i j sw).length = xs.length := by
  unfold cswap; split
  · cases xs[i]? <;> cases xs[j]? <;> simp
  · rfl

theorem cswap_getElem? {α : Type} (xs : List α) (i j k : Nat) (sw : Bool)
    (hi : i < xs.length) (hj : j < xs.length) :
    (cswap xs i j sw)[k]? =
      if sw then if k = j then xs[i]? else if k = i then xs[j]? else xs[k]? else xs[k]? := by
  unfold cswap; split
  · rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hj]
    by_cases hkj : k = j
    · subst hkj; simp [hj]
    · by_cases hki : k = i
      · subst hki; simp [hkj, hi, List.getElem_set_ne (Ne.symm hkj)]
      · simp [hkj, hki, List.getElem?_set_ne (Ne.symm hkj), List.getElem?_set_ne (Ne.symm hki)]
  · rfl

private theorem perm_cons_set {α : Type} (x : α) (tl : List α) (j : Nat) (hj : j < tl.length) :
    (tl[j] :: tl.set j x).Perm (x :: tl) := by
  induction tl generalizing j with
  | nil => simp at hj
  | cons y rest ih =>
    cases j with
    | zero => exact List.Perm.swap x y rest
    | succ k =>
      have hk : k < rest.length := by simpa using hj
      exact (List.Perm.swap y rest[k] (rest.set k x)).trans
        (((ih k hk).cons y).trans (List.Perm.swap x y rest))

private theorem set_swap_perm_lt {α : Type} (xs : List α) (i j : Nat) (hij : i < j) (hj : j < xs.length) :
    ((xs.set i xs[j]).set j xs[i]).Perm xs := by
  induction xs generalizing i j with
  | nil => simp at hj
  | cons x tl ih =>
    cases i <;> cases j
    · omega
    · simpa using perm_cons_set x tl _ (by simpa using hj)
    · omega
    · simpa using (ih _ _ (by omega) (by simpa using hj)).cons x

private theorem set_set_comm {α : Type} (xs : List α) (i j : Nat) (a b : α) (hne : i ≠ j) :
    (xs.set i a).set j b = (xs.set j b).set i a := by
  induction xs generalizing i j with
  | nil => rfl
  | cons x tl ih =>
    cases i <;> cases j
    · exact absurd rfl hne
    · rfl
    · rfl
    · simp only [List.set]; congr 1; exact ih _ _ (by omega)

theorem cswap_perm {α : Type} (xs : List α) (i j : Nat) (sw : Bool) : (cswap xs i j sw).Perm xs := by
  unfold cswap; split
  · cases hi : xs[i]? with
    | none => exact List.Perm.refl _
    | some a =>
      cases hj : xs[j]? with
      | none => exact List.Perm.refl _
      | some b =>
        have hi_lt : i < xs.length := Nat.lt_of_not_le fun h => by rw [List.getElem?_eq_none h] at hi; cases hi
        have hj_lt : j < xs.length := Nat.lt_of_not_le fun h => by rw [List.getElem?_eq_none h] at hj; cases hj
        have ha : xs[i] = a := Option.some.inj (by rwa [List.getElem?_eq_getElem hi_lt] at hi)
        have hb : xs[j] = b := Option.some.inj (by rwa [List.getElem?_eq_getElem hj_lt] at hj)
        subst ha; subst hb; dsimp only
        by_cases hij : i = j
        · subst hij; simp [List.set_getElem_self]
        · by_cases hlt : i < j
          · exact set_swap_perm_lt xs i j hlt hj_lt
          · rw [set_set_comm xs i j xs[j] xs[i] hij]; exact set_swap_perm_lt xs j i (by omega) hi_lt
  · exact List.Perm.refl _

end ORCompact
