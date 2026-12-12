module

public import SelectBitSlice
public import TopK.Algebra

@[expose] public section

namespace Int128Sort

open SelectBitSlice TopK

def SIGN64  : BitVec 64 := 0x8000000000000000#64
def NSIGN64 : BitVec 64 := 0x7FFFFFFFFFFFFFFF#64

private theorem sign64_eq_shift : SIGN64 = 1#64 <<< 63 := by decide
private theorem nsign64_eq_not_sign64 : NSIGN64 = ~~~SIGN64 := by decide

private theorem slt_trans {a b c : BitVec 64} (h1 : a.slt b = true) (h2 : b.slt c = true) :
    a.slt c = true := by
  rw [BitVec.slt_eq_decide, decide_eq_true_eq] at h1 h2 ⊢; omega

private theorem slt_total (a b : BitVec 64) : a = b ∨ a.slt b = true ∨ b.slt a = true := by
  by_cases hab : a = b
  · exact Or.inl hab
  · right; have : a.toInt ≠ b.toInt := fun h => hab (BitVec.eq_of_toInt_eq h)
    rw [BitVec.slt_eq_decide, BitVec.slt_eq_decide, decide_eq_true_eq, decide_eq_true_eq]; omega

private theorem xor_sign64_preserves_lt (a b : BitVec 64) :
    (a ^^^ SIGN64).slt (b ^^^ SIGN64) = a.ult b := by
  have h := SelectBitSlice.flipSign64_preserves_lt (a ^^^ SIGN64) (b ^^^ SIGN64)
  unfold flipSign at h; rw [← sign64_eq_shift] at h; simpa [BitVec.xor_assoc] using h

private theorem not_slt_not64 (a b : BitVec 64) : (~~~a).slt (~~~b) = b.slt a :=
  (topk_xormask_bv_reverses 64 (by omega) a b).2

private theorem xor_nsign64_reverses_lt (a b : BitVec 64) :
    (a ^^^ NSIGN64).slt (b ^^^ NSIGN64) = b.ult a := by
  have hxn : ∀ x : BitVec 64, x ^^^ NSIGN64 = ~~~(x ^^^ SIGN64) := fun x => by
    rw [nsign64_eq_not_sign64]; ext i; simp
  rw [hxn a, hxn b, not_slt_not64, xor_sign64_preserves_lt]

private theorem beq_comm64 (a b : BitVec 64) : (a == b) = (b == a) :=
  Bool.eq_iff_iff.mpr (by simp only [beq_iff_eq]; exact eq_comm)

private theorem xor_beq_cancel (a b m : BitVec 64) : ((a ^^^ m) == (b ^^^ m)) = (a == b) :=
  Bool.eq_iff_iff.mpr (by
    simp only [beq_iff_eq]
    exact ⟨fun h => by simpa [BitVec.xor_assoc] using congrArg (· ^^^ m) h, fun h => h ▸ rfl⟩)

private theorem not_beq_cancel (a b : BitVec 64) : ((~~~a) == (~~~b)) = (a == b) :=
  Bool.eq_iff_iff.mpr (by
    simp only [beq_iff_eq]
    exact ⟨fun h => by simpa using congrArg (~~~ ·) h, fun h => h ▸ rfl⟩)

/-- Signed-signed lexicographic strict order on `(hi, lo)` 64-bit pairs. -/
def lexLtS (a b : BitVec 64 × BitVec 64) : Bool :=
  a.1.slt b.1 || (a.1 == b.1 && a.2.slt b.2)

/-- Unsigned 128-bit lexicographic strict order on `(hi, lo)` pairs. -/
def lexLtU128 (a b : BitVec 64 × BitVec 64) : Bool :=
  a.1.ult b.1 || (a.1 == b.1 && a.2.ult b.2)

/-- Signed two's-complement 128-bit lexicographic strict order on `(hi, lo)` pairs. -/
def lexLtI128 (a b : BitVec 64 × BitVec 64) : Bool :=
  a.1.slt b.1 || (a.1 == b.1 && a.2.ult b.2)

/-- SIMD 128-bit lexicographic compare-exchange on `(hi, lo)` pairs. -/
def ce128_s (a b : BitVec 64 × BitVec 64) : (BitVec 64 × BitVec 64) × (BitVec 64 × BitVec 64) :=
  if b.1.slt a.1 || (a.1 == b.1 && b.2.slt a.2) then (b, a) else (a, b)

theorem lexLtS_irrefl (a : BitVec 64 × BitVec 64) : lexLtS a a = false := by
  simp [lexLtS, BitVec.slt_eq_decide]

theorem lexLtS_trans (a b c : BitVec 64 × BitVec 64)
    (h1 : lexLtS a b = true) (h2 : lexLtS b c = true) : lexLtS a c = true := by
  simp only [lexLtS, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h1 h2 ⊢
  rcases h1 with h1 | ⟨he1, h1⟩ <;> rcases h2 with h2 | ⟨he2, h2⟩
  · exact Or.inl (slt_trans h1 h2)
  · rw [← he2]; exact Or.inl h1
  · rw [he1]; exact Or.inl h2
  · exact Or.inr ⟨he1.trans he2, slt_trans h1 h2⟩

theorem lexLtS_total (a b : BitVec 64 × BitVec 64) :
    a = b ∨ lexLtS a b = true ∨ lexLtS b a = true := by
  rcases a with ⟨a1, a2⟩; rcases b with ⟨b1, b2⟩
  rcases slt_total a1 b1 with rfl | h1 | h1
  · rcases slt_total a2 b2 with rfl | h2 | h2
    · exact Or.inl rfl
    · exact Or.inr (Or.inl (by simp [lexLtS, h2]))
    · exact Or.inr (Or.inr (by simp [lexLtS, h2]))
  · exact Or.inr (Or.inl (by simp [lexLtS, h1]))
  · exact Or.inr (Or.inr (by simp [lexLtS, h1]))

/-- `ce128_s a b` returns a permutation of `(a, b)` ordered under `lexLtS`. -/
theorem ce128_s_lex_order (a b : BitVec 64 × BitVec 64) :
    let (lo', hi') := ce128_s a b
    ((lo', hi') = (a, b) ∨ (lo', hi') = (b, a)) ∧ lexLtS hi' lo' = false := by
  have hsw : (b.1.slt a.1 || (a.1 == b.1 && b.2.slt a.2)) = lexLtS b a := by
    simp only [lexLtS, beq_comm64 a.1 b.1]
  dsimp only [ce128_s]; rw [hsw]
  cases hba : lexLtS b a
  · simp [hba]
  · have hasymm : lexLtS a b = false := by
      cases hab : lexLtS a b
      · rfl
      · have := lexLtS_trans b a b hba hab; rw [lexLtS_irrefl] at this; cases this
    simp [hasymm]

def u128_to_s128 (x : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 := (x.1 ^^^ SIGN64, x.2 ^^^ SIGN64)
def u128_down    (x : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 := (x.1 ^^^ NSIGN64, x.2 ^^^ NSIGN64)
def i128_to_s128 (x : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 := (x.1, x.2 ^^^ SIGN64)
def i128_down    (x : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 := (~~~x.1, x.2 ^^^ NSIGN64)

theorem u128_to_s128_involutive (x : BitVec 64 × BitVec 64) : u128_to_s128 (u128_to_s128 x) = x := by
  rcases x with ⟨_, _⟩; simp [u128_to_s128, BitVec.xor_assoc]

theorem u128_to_s128_preserves_lt (a b : BitVec 64 × BitVec 64) :
    lexLtS (u128_to_s128 a) (u128_to_s128 b) = lexLtU128 a b := by
  simp only [lexLtS, lexLtU128, u128_to_s128, xor_sign64_preserves_lt, xor_beq_cancel]

theorem u128_down_involutive (x : BitVec 64 × BitVec 64) : u128_down (u128_down x) = x := by
  rcases x with ⟨_, _⟩; simp [u128_down, BitVec.xor_assoc]

theorem u128_down_reverses_lt (a b : BitVec 64 × BitVec 64) :
    lexLtS (u128_down a) (u128_down b) = lexLtU128 b a := by
  simp only [lexLtS, lexLtU128, u128_down, xor_nsign64_reverses_lt, xor_beq_cancel, beq_comm64 a.1 b.1]

theorem i128_to_s128_involutive (x : BitVec 64 × BitVec 64) : i128_to_s128 (i128_to_s128 x) = x := by
  rcases x with ⟨_, _⟩; simp [i128_to_s128, BitVec.xor_assoc]

theorem i128_to_s128_preserves_lt (a b : BitVec 64 × BitVec 64) :
    lexLtS (i128_to_s128 a) (i128_to_s128 b) = lexLtI128 a b := by
  simp only [lexLtS, lexLtI128, i128_to_s128, xor_sign64_preserves_lt]

theorem i128_down_involutive (x : BitVec 64 × BitVec 64) : i128_down (i128_down x) = x := by
  rcases x with ⟨_, _⟩; simp [i128_down, BitVec.xor_assoc]

theorem i128_down_reverses_lt (a b : BitVec 64 × BitVec 64) :
    lexLtS (i128_down a) (i128_down b) = lexLtI128 b a := by
  simp only [lexLtS, lexLtI128, i128_down, not_slt_not64, xor_nsign64_reverses_lt, not_beq_cancel, beq_comm64 a.1 b.1]

end Int128Sort