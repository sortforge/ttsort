module

@[expose] public section

namespace SelectBitSlice

/-- Number of elements of `a` strictly less than `x`. -/
def countLt : List Nat → Nat → Nat
  | [],        _ => 0
  | v :: rest, x => (if v < x then 1 else 0) + countLt rest x

def countLe (a : List Nat) (x : Nat) : Nat := countLt a (x + 1)

theorem countLt_zero (a : List Nat) : countLt a 0 = 0 := by
  induction a with | nil => rfl | cons _ _ ih => simp [countLt, ih]

theorem countLt_all_lt (a : List Nat) (B : Nat) (h : ∀ v ∈ a, v < B) : countLt a B = a.length := by
  induction a with
  | nil => rfl
  | cons v rest ih => simp [countLt, h v (List.mem_cons_self ..), ih fun u hu => h u (List.mem_cons_of_mem _ hu)]; omega

theorem countLt_perm {a b : List Nat} (hp : a.Perm b) (x : Nat) : countLt a x = countLt b x := by
  induction hp with
  | nil => rfl | cons _ _ ih => simp [countLt, ih]
  | swap _ _ _ => simp only [countLt]; omega | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem countLt_sorted_ge (s : List Nat) (hs : s.Pairwise (· ≤ ·))
    (k : Nat) (hk : k < s.length) (x : Nat) (hx : s[k] < x) : k + 1 ≤ countLt s x := by
  induction s generalizing k with
  | nil => simp at hk
  | cons v rest ih =>
    rw [List.pairwise_cons] at hs
    cases k with
    | zero => simp [countLt, show v < x from hx]
    | succ k' =>
      have hk' : k' < rest.length := by simpa using hk
      have := hs.1 rest[k'] (List.getElem_mem hk')
      have := ih hs.2 k' hk' (by simpa using hx)
      simp only [countLt, show v < x by simp only [List.getElem_cons_succ] at hx; omega, ↓reduceIte]; omega

private theorem countLt_sorted_le (s : List Nat) (hs : s.Pairwise (· ≤ ·))
    (k : Nat) (hk : k < s.length) (x : Nat) (hx : x ≤ s[k]) : countLt s x ≤ k := by
  induction s generalizing k with
  | nil => simp at hk
  | cons v rest ih =>
    rw [List.pairwise_cons] at hs
    cases k with
    | zero =>
      simp only [List.getElem_cons_zero] at hx
      have hzero : ∀ l : List Nat, (∀ u ∈ l, ¬(u < x)) → countLt l x = 0 := fun l hl => by
        induction l with | nil => rfl | cons w ws ihw => simp [countLt, hl w (List.mem_cons_self ..), ihw fun u hu => hl u (List.mem_cons_of_mem _ hu)]
      simp [countLt, show ¬(v < x) by omega, hzero rest fun u hu => by have := hs.1 u hu; omega]
    | succ k' =>
      have := ih hs.2 k' (by simpa using hk) (by simpa using hx); simp only [countLt]; split <;> omega

theorem rank_bounds_eq_sorted (a : List Nat) (k v : Nat) (hk : k < a.length)
    (hlo : countLt a v ≤ k) (hhi : k < countLe a v) :
    (a.mergeSort (fun x y => decide (x ≤ y)))[k]? = some v := by
  let s := a.mergeSort (fun x y => decide (x ≤ y))
  have hp : s.Perm a := List.mergeSort_perm a _
  have hs : s.Pairwise (· ≤ ·) :=
    (List.pairwise_mergeSort (le := fun x y => decide (x ≤ y))
      (fun _ _ _ h1 h2 => by simp at h1 h2 ⊢; omega) (fun _ _ => by simp; omega) a).imp decide_eq_true_eq.mp
  have hks : k < s.length := hp.length_eq ▸ hk
  have hlo' : countLt s v ≤ k := countLt_perm hp v ▸ hlo
  have hhi' : k < countLt s (v + 1) := countLt_perm hp (v + 1) ▸ hhi
  have hge : v ≤ s[k] := Nat.le_of_not_lt fun hlt => by have := countLt_sorted_ge s hs k hks v hlt; omega
  have hle : s[k] ≤ v := Nat.le_of_not_lt fun hlt => by have := countLt_sorted_le s hs k hks (v + 1) (by omega); omega
  rw [List.getElem?_eq_getElem hks, show s[k] = v by omega]

/-- Largest digit `d ≤ r` such that `countLt a (pref + d * step) ≤ k`. -/
def findDigit (a : List Nat) (pref step k : Nat) : Nat → Nat
  | 0     => 0
  | r + 1 => if countLt a (pref + (r + 1) * step) ≤ k then r + 1 else findDigit a pref step k r

theorem findDigit_spec (a : List Nat) (pref step k r : Nat)
    (hlo : countLt a pref ≤ k) (hhi : k < countLt a (pref + (r + 1) * step)) :
    let d := findDigit a pref step k r
    d ≤ r ∧ countLt a (pref + d * step) ≤ k ∧ k < countLt a (pref + (d + 1) * step) := by
  induction r with
  | zero => exact ⟨Nat.le_refl 0, by simpa [findDigit] using hlo, by simpa [findDigit] using hhi⟩
  | succ m ih =>
    dsimp only [findDigit]; split
    · exact ⟨Nat.le_refl _, ‹_›, hhi⟩
    · rcases ih (by omega) with ⟨h1, h2, h3⟩; exact ⟨by omega, h2, h3⟩

/-- Number of elements of `a` matching upper prefix `pref / 2^(s+b)` and `b`-bit digit `d` at shift `s`. -/
def countBucket : List Nat → Nat → Nat → Nat → Nat → Nat
  | [],        _,    _, _, _ => 0
  | v :: rest, pref, s, b, d =>
    (if v / 2 ^ (s + b) = pref / 2 ^ (s + b) ∧ (v / 2 ^ s) % 2 ^ b = d then 1 else 0) +
      countBucket rest pref s b d

/-- Adding bucket `d` advances `countLt` from `pref + d * 2^s` to `pref + (d + 1) * 2^s`. -/
theorem countLt_add_bucket (a : List Nat) (pref s b d : Nat)
    (halign : pref % 2 ^ (s + b) = 0) (hd : d < 2 ^ b) :
    countLt a (pref + (d + 1) * 2 ^ s) = countLt a (pref + d * 2 ^ s) + countBucket a pref s b d := by
  have hpow : 2 ^ (s + b) = 2 ^ b * 2 ^ s := by rw [Nat.pow_add, Nat.mul_comm]
  have hs_pos : 0 < 2 ^ s := Nat.pow_pos (by omega); have hb_pos : 0 < 2 ^ b := Nat.pow_pos (by omega)
  have hpref_eq : pref = 2 ^ (s + b) * (pref / 2 ^ (s + b)) := by have := Nat.div_add_mod pref (2 ^ (s + b)); omega
  induction a with
  | nil => rfl
  | cons v rest ih =>
    simp only [countLt, countBucket, ih]
    have hiff : (pref + d * 2 ^ s ≤ v ∧ v < pref + (d + 1) * 2 ^ s) ↔
        (v / 2 ^ (s + b) = pref / 2 ^ (s + b) ∧ (v / 2 ^ s) % 2 ^ b = d) := by
      have hdiv_v : v / 2 ^ (s + b) = (v / 2 ^ s) / 2 ^ b := by rw [Nat.pow_add, Nat.div_div_eq_div_mul]
      have h1 := Nat.div_add_mod v (2 ^ s); have h2 := Nat.mod_lt v hs_pos; have h3 := Nat.div_add_mod (v / 2 ^ s) (2 ^ b)
      have hv_exp : v = 2 ^ (s + b) * (v / 2 ^ (s + b)) + ((v / 2 ^ s) % 2 ^ b) * 2 ^ s + v % 2 ^ s := by
        calc v = 2 ^ s * (v / 2 ^ s) + v % 2 ^ s := h1.symm
          _ = 2 ^ s * (2 ^ b * (v / 2 ^ s / 2 ^ b) + (v / 2 ^ s) % 2 ^ b) + v % 2 ^ s := by rw [h3]
          _ = 2 ^ (s + b) * (v / 2 ^ (s + b)) + ((v / 2 ^ s) % 2 ^ b) * 2 ^ s + v % 2 ^ s := by
            rw [Nat.mul_add, ← Nat.mul_assoc, ← hdiv_v, ← Nat.pow_add, Nat.mul_comm (2 ^ s) ((v / 2 ^ s) % 2 ^ b)]
      constructor
      · intro ⟨hlo, hhi⟩
        have hlo' : (pref / 2 ^ (s + b) * 2 ^ b + d) * 2 ^ s ≤ v := by
          rw [Nat.add_mul, Nat.mul_assoc, ← hpow, Nat.mul_comm (pref / 2 ^ (s + b)), ← hpref_eq]; exact hlo
        have hhi' : v < (pref / 2 ^ (s + b) * 2 ^ b + d + 1) * 2 ^ s := by
          rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_assoc, ← hpow, Nat.mul_comm (pref / 2 ^ (s + b)), ← hpref_eq]
          rw [Nat.add_mul, Nat.one_mul] at hhi; omega
        have hq : v / 2 ^ s = pref / 2 ^ (s + b) * 2 ^ b + d := by
          have := (Nat.le_div_iff_mul_le hs_pos).mpr hlo'; have := (Nat.div_lt_iff_lt_mul hs_pos).mpr hhi'; omega
        rw [hdiv_v, hq, Nat.mul_comm _ (2 ^ b), Nat.mul_add_div hb_pos, Nat.div_eq_of_lt hd, Nat.add_zero,
            Nat.mul_add_mod, Nat.mod_eq_of_lt hd]; exact ⟨rfl, rfl⟩
      · intro ⟨hq, hr⟩; rw [hv_exp, hq, hr, ← hpref_eq, Nat.add_mul, Nat.one_mul]; omega
    have hstep : pref + d * 2 ^ s ≤ pref + (d + 1) * 2 ^ s := by rw [Nat.add_mul, Nat.one_mul]; omega
    by_cases h1 : v < pref + d * 2 ^ s
    · have h2 : v < pref + (d + 1) * 2 ^ s := by omega
      have hnb : ¬(v / 2 ^ (s + b) = pref / 2 ^ (s + b) ∧ (v / 2 ^ s) % 2 ^ b = d) := fun h => by have := hiff.mpr h; omega
      simp [h1, h2, hnb]; omega
    · by_cases h2 : v < pref + (d + 1) * 2 ^ s
      · have hb' := hiff.mp ⟨by omega, h2⟩; simp [h1, h2, hb']; omega
      · have hnb : ¬(v / 2 ^ (s + b) = pref / 2 ^ (s + b) ∧ (v / 2 ^ s) % 2 ^ b = d) := fun h => by have := hiff.mpr h; omega
        simp [h1, h2, hnb]

/-- `b`-bit-per-pass radix selection loop. -/
def selectRadixAux (a : List Nat) (k b : Nat) : Nat → Nat → Nat
  | 0,       pref => pref
  | rem + 1, pref => selectRadixAux a k b rem (pref + findDigit a pref (2 ^ (rem * b)) k (2 ^ b - 1) * 2 ^ (rem * b))

def selectRadix (a : List Nat) (k b passes : Nat) : Nat := selectRadixAux a k b passes 0

theorem selectRadixAux_inv (a : List Nat) (k b : Nat) (_hb : 1 ≤ b) :
    ∀ rem pref, countLt a pref ≤ k → k < countLt a (pref + 2 ^ (rem * b)) →
      let res := selectRadixAux a k b rem pref
      countLt a res ≤ k ∧ k < countLe a res := by
  intro rem; induction rem with
  | zero => intro pref hlo hhi; simpa [selectRadixAux, countLe] using And.intro hlo hhi
  | succ r ih =>
    intro pref hlo hhi
    have hstep : (2 ^ b - 1 + 1) * 2 ^ (r * b) = 2 ^ ((r + 1) * b) := by
      rw [Nat.sub_add_cancel (Nat.one_le_pow b 2 (by omega)), Nat.succ_mul, Nat.pow_add, Nat.mul_comm]
    have hfd := findDigit_spec a pref (2 ^ (r * b)) k (2 ^ b - 1) hlo (by rwa [hstep])
    have hfd3 := hfd.2.2; rw [Nat.add_mul, Nat.one_mul, ← Nat.add_assoc] at hfd3
    exact ih _ hfd.2.1 hfd3

/-- `selectRadix` returns the `k`-th order statistic whenever every element of `a` is `< 2^(passes * b)`. -/
theorem selectRadix_exact (a : List Nat) (k b passes : Nat)
    (hb : 1 ≤ b) (hk : k < a.length) (hbound : ∀ v ∈ a, v < 2 ^ (passes * b)) :
    let res := selectRadix a k b passes
    countLt a res ≤ k ∧ k < countLe a res ∧ (a.mergeSort (fun x y => decide (x ≤ y)))[k]? = some res := by
  rcases selectRadixAux_inv a k b hb passes 0 (by rw [countLt_zero]; exact Nat.zero_le k)
      (by rw [Nat.zero_add, countLt_all_lt a _ hbound]; exact hk) with ⟨h1, h2⟩
  exact ⟨h1, h2, rank_bounds_eq_sorted a k _ hk h1 h2⟩

/-- Sign-bit XOR bijection from two's-complement `BitVec w` to unsigned order. -/
def flipSign (w : Nat) (x : BitVec w) : BitVec w := x ^^^ (1#w <<< (w - 1))

theorem flipSign_involutive (w : Nat) (x : BitVec w) : flipSign w (flipSign w x) = x := by
  unfold flipSign; rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

private theorem two_pow_split (w : Nat) (hw : 1 ≤ w) : 2 ^ w = 2 ^ (w - 1) + 2 ^ (w - 1) := by
  have h : w = (w - 1) + 1 := by omega
  conv => lhs; rw [h, Nat.pow_succ]
  omega

private theorem toNat_sign_mask (w : Nat) (hw : 1 ≤ w) : (1#w <<< (w - 1)).toNat = 2 ^ (w - 1) := by
  have hpow := two_pow_split w hw; have := Nat.pow_pos (a := 2) (n := w - 1) (by omega)
  rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : 1 < 2 ^ w),
      Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_eq_of_lt (by omega : 2 ^ (w - 1) < 2 ^ w)]

private theorem testBit_two_pow_add_lt (k m i : Nat) (hi : i < k) : (2 ^ k + m).testBit i = m.testBit i := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
  have hdiv : 2 ^ k = 2 ^ i * (2 * 2 ^ (k - 1 - i)) := by
    rw [← Nat.mul_assoc, show 2 ^ i * 2 = 2 ^ (i + 1) by rw [Nat.pow_succ], ← Nat.pow_add]; congr 1; omega
  rw [hdiv, Nat.mul_add_div (Nat.pow_pos (by omega))]; simp [Nat.add_mod]

private theorem toNat_flipSign (w : Nat) (hw : 1 ≤ w) (z : BitVec w) :
    (flipSign w z).toNat = if z.msb then z.toNat - 2 ^ (w - 1) else z.toNat + 2 ^ (w - 1) := by
  have hpow := two_pow_split w hw; have hmask := toNat_sign_mask w hw
  rw [BitVec.msb_eq_decide]; apply Nat.eq_of_testBit_eq; intro i
  rw [flipSign, BitVec.toNat_xor, Nat.testBit_xor, hmask, Nat.testBit_two_pow]
  by_cases hge : 2 ^ (w - 1) ≤ z.toNat
  · have hlt : z.toNat - 2 ^ (w - 1) < 2 ^ (w - 1) := by have := z.isLt; omega
    have hsp : z.toNat = 2 ^ (w - 1) + (z.toNat - 2 ^ (w - 1)) := by omega
    simp only [hge, decide_true, ↓reduceIte]
    by_cases hi : i < w - 1
    · rw [decide_eq_false (by omega), Bool.xor_false, hsp, testBit_two_pow_add_lt _ _ _ hi, Nat.add_sub_cancel_left]
    · by_cases heq : i = w - 1
      · subst heq; rw [hsp, Nat.testBit_two_pow_add_eq, Nat.add_sub_cancel_left, Nat.testBit_lt_two_pow hlt]; simp
      · have := Nat.pow_le_pow_right (show 0 < 2 by omega) (show w ≤ i by omega); have := z.isLt
        rw [decide_eq_false (by omega), Bool.xor_false, Nat.testBit_lt_two_pow (by omega), Nat.testBit_lt_two_pow (by omega)]
  · simp only [hge, decide_false, Bool.false_eq_true, ↓reduceIte]
    by_cases hi : i < w - 1
    · rw [decide_eq_false (by omega), Bool.xor_false, Nat.add_comm, testBit_two_pow_add_lt _ _ _ hi]
    · by_cases heq : i = w - 1
      · subst heq; rw [Nat.add_comm, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (by omega)]; simp
      · have := Nat.pow_le_pow_right (show 0 < 2 by omega) (show w ≤ i by omega)
        rw [decide_eq_false (by omega), Bool.xor_false, Nat.testBit_lt_two_pow (by omega), Nat.testBit_lt_two_pow (by omega)]

theorem flipSign_preserves_lt (w : Nat) (hw : 1 ≤ w) (x y : BitVec w) :
    BitVec.slt x y = BitVec.ult (flipSign w x) (flipSign w y) := by
  have hpow := two_pow_split w hw; have hx := x.isLt; have hy := y.isLt
  have hpowI : (2 ^ w : Int) = (2 ^ (w - 1) : Nat) + (2 ^ (w - 1) : Nat) := by exact_mod_cast hpow
  rw [BitVec.slt_eq_decide, BitVec.ult_eq_decide, toNat_flipSign w hw x, toNat_flipSign w hw y,
      BitVec.toInt_eq_toNat_cond, BitVec.toInt_eq_toNat_cond, BitVec.msb_eq_decide, BitVec.msb_eq_decide]
  by_cases hx1 : 2 ^ (w - 1) ≤ x.toNat <;> by_cases hy1 : 2 ^ (w - 1) ≤ y.toNat <;>
    simp [show (2 * x.toNat < 2 ^ w) ↔ ¬(2 ^ (w - 1) ≤ x.toNat) by omega,
          show (2 * y.toNat < 2 ^ w) ↔ ¬(2 ^ (w - 1) ≤ y.toNat) by omega, hx1, hy1] <;> omega

/-- IEEE-754 total-order relation on `w`-bit sign-magnitude bit-vectors and its unsigned bijection. -/
def ieeeTotalLt {w : Nat} (x y : BitVec w) : Bool :=
  match x.msb, y.msb with
  | true, false => true | false, true => false
  | false, false => decide (x.toNat < y.toNat) | true, true => decide (y.toNat < x.toNat)
def floatToOrdered (w : Nat) (x : BitVec w) : BitVec w := x ^^^ (if x.msb then BitVec.allOnes w else 1#w <<< (w - 1))
def orderedToFloat (w : Nat) (u : BitVec w) : BitVec w := u ^^^ (if u.msb then 1#w <<< (w - 1) else BitVec.allOnes w)

theorem floatToOrdered_bijective (w : Nat) (hw : 1 ≤ w) (x : BitVec w) :
    orderedToFloat w (floatToOrdered w x) = x ∧ floatToOrdered w (orderedToFloat w x) = x := by
  have hm1 : (1#w <<< (w - 1)).msb = true := by rw [BitVec.msb_eq_decide, toNat_sign_mask w hw]; simp
  have hlt0 : 0 < w := by omega
  constructor <;> (unfold orderedToFloat floatToOrdered; cases hx : x.msb <;> simp [BitVec.msb_xor, hx, hm1, hlt0, BitVec.xor_assoc])

theorem floatToOrdered_preserves_lt (w : Nat) (hw : 1 ≤ w) (x y : BitVec w) :
    ieeeTotalLt x y = BitVec.ult (floatToOrdered w x) (floatToOrdered w y) := by
  have hpow := two_pow_split w hw; have hx := x.isLt; have hy := y.isLt
  have hpos : ∀ z : BitVec w, z.msb = false → (floatToOrdered w z).toNat = z.toNat + 2 ^ (w - 1) := fun z hz => by
    simpa [floatToOrdered, flipSign, hz] using toNat_flipSign w hw z
  have hneg : ∀ z : BitVec w, z.msb = true → (floatToOrdered w z).toNat = 2 ^ w - 1 - z.toNat := fun z hz => by
    have hnot : z ^^^ BitVec.allOnes w = ~~~z := by ext i; simp
    simp [floatToOrdered, hz, hnot, BitVec.toNat_not]
  rw [BitVec.ult_eq_decide]; unfold ieeeTotalLt
  cases hxm : x.msb <;> cases hym : y.msb
  · rw [hpos x hxm, hpos y hym]; simp
  · rw [hpos x hxm, hneg y hym]; rw [BitVec.msb_eq_decide] at hxm hym; simp at hxm hym ⊢; omega
  · rw [hneg x hxm, hpos y hym]; rw [BitVec.msb_eq_decide] at hxm hym; simp at hxm hym ⊢; omega
  · rw [hneg x hxm, hneg y hym]; simp [decide_eq_decide]; omega

theorem flipSign32_preserves_lt (x y : BitVec 32) : BitVec.slt x y = BitVec.ult (flipSign 32 x) (flipSign 32 y) := flipSign_preserves_lt 32 (by omega) x y
theorem flipSign64_preserves_lt (x y : BitVec 64) : BitVec.slt x y = BitVec.ult (flipSign 64 x) (flipSign 64 y) := flipSign_preserves_lt 64 (by omega) x y
theorem float32ToOrdered_preserves_lt (x y : BitVec 32) : ieeeTotalLt x y = BitVec.ult (floatToOrdered 32 x) (floatToOrdered 32 y) := floatToOrdered_preserves_lt 32 (by omega) x y
theorem float64ToOrdered_preserves_lt (x y : BitVec 64) : ieeeTotalLt x y = BitVec.ult (floatToOrdered 64 x) (floatToOrdered 64 y) := floatToOrdered_preserves_lt 64 (by omega) x y

end SelectBitSlice
