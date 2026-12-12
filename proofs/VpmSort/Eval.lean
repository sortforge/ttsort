module

public import PeriodicMerge
public import VerticalTransposeSort

@[expose] public section

namespace VpmSort

open PeriodicMerge
open VerticalTransposeSort

/-- Bitmask evaluation of a single compare-exchange `(a, b)`. -/
def applyCEMask (a b : Nat) (m : Nat) : Nat :=
  if m.testBit a && !m.testBit b then (m ^^^ (1 <<< a)) ||| (1 <<< b) else m

def applyCEsMask : List (Nat × Nat) → Nat → Nat
  | [], m => m
  | (a, b) :: rest, m => applyCEsMask rest (applyCEMask a b m)

theorem testBit_one_shiftLeft (a w : Nat) : (1 <<< a).testBit w = decide (a = w) := by
  rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow]

theorem testBit_applyCEMask (a b m w : Nat) (hab : a ≠ b) :
    (applyCEMask a b m).testBit w = applyCE a b (fun i => m.testBit i) w := by
  unfold applyCEMask applyCE
  by_cases hc : (m.testBit a && !m.testBit b) = true
  · simp only [hc, ↓reduceIte, Nat.testBit_or, Nat.testBit_xor, testBit_one_shiftLeft]; grind
  · simp only [hc]; grind

theorem testBit_applyCEsMask (net : List (Nat × Nat))
    (hne : ∀ p ∈ net, p.1 ≠ p.2) (m w : Nat) :
    (applyCEsMask net m).testBit w = applyCEs net (fun i => m.testBit i) w := by
  induction net generalizing m with
  | nil => rfl
  | cons p rest ih =>
    simp only [applyCEsMask, applyCEs]
    rw [ih (fun q hq => hne q (List.mem_cons_of_mem _ hq)) (applyCEMask p.1 p.2 m)]
    have hfun : (fun i => (applyCEMask p.1 p.2 m).testBit i) = applyCE p.1 p.2 (fun i => m.testBit i) :=
      funext fun i => testBit_applyCEMask p.1 p.2 m i (hne p (List.mem_cons_self ..))
    rw [hfun]

/-- Encodes `v` on `[0, W)` into a `W`-bit natural number. -/
def encodeMask : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | n + 1, v => encodeMask n v ||| (if v n then 1 <<< n else 0)

theorem encodeMask_lt (W : Nat) (v : Nat → Bool) : encodeMask W v < 2 ^ W := by
  induction W with
  | zero => simp [encodeMask]
  | succ k ih =>
    simp only [encodeMask, Nat.shiftLeft_eq, Nat.one_mul]
    cases v k <;> simp only [↓reduceIte, Bool.false_eq_true]
    · rw [Nat.or_zero, Nat.pow_succ]; omega
    · exact Nat.or_lt_two_pow (by rw [Nat.pow_succ]; omega) (by rw [Nat.pow_succ]; omega)

theorem testBit_encodeMask (W : Nat) (v : Nat → Bool) (i : Nat) (hi : i < W) :
    (encodeMask W v).testBit i = v i := by
  induction W with
  | zero => omega
  | succ n ih =>
    simp only [encodeMask, Nat.testBit_or]
    by_cases h : i = n
    · subst h; rw [Nat.testBit_lt_two_pow (encodeMask_lt i v), Bool.false_or]; cases v i <;> simp
    · rw [ih (by omega)]; cases v n
      · simp
      · simp [Nat.testBit_shiftLeft]; intro hle; omega

theorem countZeros1D_encodeMask (W : Nat) (v : Nat → Bool) :
    countZeros1D W (fun i => (encodeMask W v).testBit i) = countZeros1D W v :=
  sumRange_congr fun i hi => by simp [testBit_encodeMask W v i hi]

/-- Bitmask `(1 <<< W) - (1 <<< Z)` representing `0^Z 1^(W - Z)` on `[0, W)`. -/
def sortedMask (W Z : Nat) : Nat := (1 <<< W) - (1 <<< Z)

theorem sortedMask_lt (W Z : Nat) : sortedMask W Z < 2 ^ W := by
  unfold sortedMask; rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.shiftLeft_eq, Nat.one_mul]
  have := Nat.one_le_pow Z 2 (by omega); have := Nat.one_le_pow W 2 (by omega); omega

theorem testBit_false_of_lt_two_pow {a k w : Nat} (ha : a < 2 ^ k) (hw : k ≤ w) :
    a.testBit w = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) hw))

theorem testBit_or_shift {a b k i : Nat} (ha : a < 2 ^ k) :
    (a ||| (b <<< k)).testBit i = if i < k then a.testBit i else b.testBit (i - k) := by
  rw [Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases h : i < k
  · simp [h, show ¬(k ≤ i) by omega]
  · simp [h, testBit_false_of_lt_two_pow ha (show k ≤ i by omega), show k ≤ i by omega]

theorem testBit_sortedMask (W Z w : Nat) (_hZW : Z ≤ W) (hw : w < W) :
    (sortedMask W Z).testBit w = decide (Z ≤ w) := by
  unfold sortedMask
  rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_eq_decide_div_mod_eq]
  have hpowW : 2 ^ W = 2 ^ w * (2 * 2 ^ (W - (w + 1))) := by
    rw [← Nat.mul_assoc, show 2 ^ w * 2 = 2 ^ (w + 1) by rw [Nat.pow_succ], ← Nat.pow_add]; congr 1; omega
  have hpos : 0 < 2 ^ w := Nat.pow_pos (by omega)
  by_cases hZw : Z ≤ w
  · have hleZ : 2 ^ Z ≤ 2 ^ w := Nat.pow_le_pow_right (by omega) hZw
    have hgeW : 1 ≤ 2 ^ (W - (w + 1)) := Nat.one_le_pow _ 2 (by omega)
    have hsplit : 2 ^ W - 2 ^ Z = (2 ^ w - 2 ^ Z) + 2 ^ w * (2 * 2 ^ (W - (w + 1)) - 1) := by
      rw [hpowW, Nat.mul_sub, Nat.mul_one]
      have := Nat.le_mul_of_pos_right (2 ^ w) (show 0 < 2 * 2 ^ (W - (w + 1)) by omega); omega
    rw [hsplit, Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt (by have := Nat.one_le_pow Z 2 (by omega); omega)]
    simp [hZw, show (2 * 2 ^ (W - (w + 1)) - 1) % 2 = 1 by omega]
  · have hpowZ : 2 ^ Z = 2 ^ w * (2 * 2 ^ (Z - (w + 1))) := by
      rw [← Nat.mul_assoc, show 2 ^ w * 2 = 2 ^ (w + 1) by rw [Nat.pow_succ], ← Nat.pow_add]; congr 1; omega
    rw [show 2 ^ W - 2 ^ Z = 2 ^ w * (2 * 2 ^ (W - (w + 1)) - 2 * 2 ^ (Z - (w + 1))) by rw [hpowW, hpowZ, Nat.mul_sub],
        Nat.mul_div_cancel_left _ hpos]
    simp [hZw, show (2 * 2 ^ (W - (w + 1)) - 2 * 2 ^ (Z - (w + 1))) % 2 = 0 by omega]

theorem testBit_and_lowMask {y k w : Nat} (hw : w < k) :
    (y &&& ((1 <<< k) - 1)).testBit w = y.testBit w := by
  have hlow : ((1 <<< k) - 1).testBit w = true := by
    simpa [sortedMask, hw] using testBit_sortedMask k 0 w (Nat.zero_le k) hw
  rw [Nat.testBit_and, hlow, Bool.and_true]

theorem testBit_ite_shiftLeft (b : Bool) (a w : Nat) :
    (if b = true then 1 <<< a else 0).testBit w = (b && decide (a = w)) := by
  cases b
  · simp
  · simp only [↓reduceIte, Bool.true_and]; exact testBit_one_shiftLeft a w

/-- Conjunction over `[0, n)`. -/
def allUpTo : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n + 1, f => allUpTo n f && f n

theorem allUpTo_sound (n : Nat) (f : Nat → Bool) (h : allUpTo n f = true) :
    ∀ k, k < n → f k = true := by
  induction n with
  | zero => intro k hk; omega
  | succ m ih =>
    simp only [allUpTo, Bool.and_eq_true] at h
    intro k hk; by_cases hkm : k < m
    · exact ih h.1 k hkm
    · rw [show k = m by omega]; exact h.2

/-- Balanced binary-tree conjunction over `[lo, lo + 2^d)`. -/
def allPow2 : Nat → Nat → (Nat → Bool) → Bool
  | 0, lo, f => f lo
  | d + 1, lo, f => allPow2 d lo f && allPow2 d (lo + 2 ^ d) f

theorem allPow2_sound (d lo : Nat) (f : Nat → Bool) (h : allPow2 d lo f = true) :
    ∀ k, lo ≤ k → k < lo + 2 ^ d → f k = true := by
  induction d generalizing lo with
  | zero => intro k h1 h2; rw [show k = lo by simp at h2; omega]; exact h
  | succ d ih =>
    simp only [allPow2, Bool.and_eq_true] at h
    intro k h1 h2
    have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
    by_cases hlt : k < lo + 2 ^ d
    · exact ih lo h.1 k h1 hlt
    · exact ih (lo + 2 ^ d) h.2 k (by omega) (by omega)

/-- Bridges bitmask verification of `net` on `inp` to `IsSortedWithZeros W Z`. -/
theorem isSorted_of_ceMask (W Z : Nat) (net : List (Nat × Nat)) (inp : Nat) (v : Nat → Bool)
    (hZ : Z ≤ W) (hb : ∀ p ∈ net, p.1 < W ∧ p.2 < W) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (hin : ∀ i, i < W → inp.testBit i = v i) (heq : applyCEsMask net inp = sortedMask W Z) :
    IsSortedWithZeros W Z (applyCEs net v) := by
  refine ⟨hZ, fun w hw => ?_⟩
  rw [← applyCEs_congr W net (fun i => inp.testBit i) v hb hin w hw,
      ← testBit_applyCEsMask net hne inp w, heq, testBit_sortedMask W Z w hZ hw]

/-- Exhaustive bitmask verification for a `W`-wire sorting network over `{0,1}^W`. -/
def checkSortMask (W : Nat) (net : List (Nat × Nat)) : Bool :=
  allPow2 W 0 fun m => applyCEsMask net m == sortedMask W (countZeros1D W (fun i => m.testBit i))

theorem sorts_of_checkSortMask (W : Nat) (net : List (Nat × Nat))
    (hb : ∀ p ∈ net, p.1 < W ∧ p.2 < W) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (hok : checkSortMask W net = true) (v : Nat → Bool) :
    IsSortedWithZeros W (countZeros1D W v) (applyCEs net v) := by
  let m := encodeMask W v
  have heq := beq_iff_eq.mp (allPow2_sound W 0 _ hok m (Nat.zero_le _) (by simpa [m] using encodeMask_lt W v))
  rw [countZeros1D_encodeMask] at heq
  exact isSorted_of_ceMask W (countZeros1D W v) net m v (countZeros1D_le W v) hb hne
    (testBit_encodeMask W v) heq

/-- Two gates share a wire iff any endpoint coincides. -/
def sharesWire (p q : Nat × Nat) : Bool :=
  p.1 == q.1 || p.1 == q.2 || p.2 == q.1 || p.2 == q.2

theorem applyCE_comm (a b c d : Nat) (hdisj : sharesWire (a, b) (c, d) = false) (v : Nat → Bool) :
    applyCE c d (applyCE a b v) = applyCE a b (applyCE c d v) := by
  unfold sharesWire at hdisj; simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hdisj
  funext w; unfold applyCE; grind

/-- Removes the first copy of `g` from `bs` provided every preceding gate is wire-disjoint from `g`. -/
def pullGate (g : Nat × Nat) : List (Nat × Nat) → Option (List (Nat × Nat))
  | [] => none
  | b :: rest =>
    if g == b then some rest
    else if sharesWire g b then none
    else (pullGate g rest).map (b :: ·)

private theorem pullGate_sound (g : Nat × Nat) (bs bs' : List (Nat × Nat))
    (hp : pullGate g bs = some bs') (v : Nat → Bool) :
    applyCEs bs v = applyCEs bs' (applyCE g.1 g.2 v) := by
  induction bs generalizing bs' v with
  | nil => simp [pullGate] at hp
  | cons b rest ih =>
    unfold pullGate at hp
    split at hp
    · have hgb : g = b := beq_iff_eq.mp ‹_›; injection hp with hrest; subst hrest; subst hgb; rfl
    · split at hp
      · cases hp
      · have hdisjF : sharesWire g b = false := Bool.eq_false_iff.mpr ‹_›
        cases hrec : pullGate g rest with
        | none => simp [hrec] at hp
        | some rest' =>
          simp only [hrec, Option.map_some, Option.some.injEq] at hp; subst hp
          simp only [applyCEs]
          rw [ih rest' hrec (applyCE b.1 b.2 v), ← applyCE_comm g.1 g.2 b.1 b.2 hdisjF v]

/-- Decides whether comparator networks `a` and `b` are equivalent up to commuting wire-disjoint gates. -/
def topoEquiv : List (Nat × Nat) → List (Nat × Nat) → Bool
  | [], [] => true
  | [], _ :: _ => false
  | a :: rest, bs => match pullGate a bs with | none => false | some bs' => topoEquiv rest bs'

theorem applyCEs_topoEquiv (a b : List (Nat × Nat)) (h : topoEquiv a b = true) (v : Nat → Bool) :
    applyCEs a v = applyCEs b v := by
  induction a generalizing b v with
  | nil => cases b with | nil => rfl | cons _ _ => simp [topoEquiv] at h
  | cons g rest ih =>
    unfold topoEquiv at h
    cases hp : pullGate g b with
    | none => rw [hp] at h; cases h
    | some bs' => rw [hp] at h; rw [pullGate_sound g b bs' hp v]; exact ih bs' h (applyCE g.1 g.2 v)

end VpmSort
