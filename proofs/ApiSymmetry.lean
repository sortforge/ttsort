module

public import SelectBitSlice
public import TopK.Algebra

@[expose] public section

namespace ApiSymmetry

open SelectBitSlice TopK

private theorem not_slt_not {w : Nat} (hw : 0 < w) (a b : BitVec w) : (~~~a).slt (~~~b) = b.slt a :=
  (topk_xormask_bv_reverses w hw a b).2

private theorem xor_not_eq {w : Nat} (a b : BitVec w) : a ^^^ (~~~b) = ~~~(a ^^^ b) := by
  ext i; simp

private theorem sign32_eq  : (0x80000000#32 : BitVec 32) = 1#32 <<< 31 := by decide
private theorem nsign32_eq : (0x7FFFFFFF#32 : BitVec 32) = ~~~0x80000000#32 := by decide
private theorem sign64_eq  : (0x8000000000000000#64 : BitVec 64) = 1#64 <<< 63 := by decide
private theorem nsign64_eq : (0x7FFFFFFFFFFFFFFF#64 : BitVec 64) = ~~~0x8000000000000000#64 := by decide

theorem u32_topk_xormask_asc (a b : BitVec 32) :
    (a ^^^ 0x80000000#32).slt (b ^^^ 0x80000000#32) = a.ult b := by
  have h := SelectBitSlice.flipSign32_preserves_lt (a ^^^ 0x80000000#32) (b ^^^ 0x80000000#32)
  unfold flipSign at h; rw [← sign32_eq] at h; simpa [BitVec.xor_assoc] using h

theorem u32_topk_xormask_desc (a b : BitVec 32) :
    (a ^^^ 0x7FFFFFFF#32).slt (b ^^^ 0x7FFFFFFF#32) = b.ult a := by
  rw [nsign32_eq, xor_not_eq, xor_not_eq, not_slt_not (by omega), u32_topk_xormask_asc]

theorem u64_topk_xormask_asc (a b : BitVec 64) :
    (a ^^^ 0x8000000000000000#64).slt (b ^^^ 0x8000000000000000#64) = a.ult b := by
  have h := SelectBitSlice.flipSign64_preserves_lt (a ^^^ 0x8000000000000000#64) (b ^^^ 0x8000000000000000#64)
  unfold flipSign at h; rw [← sign64_eq] at h; simpa [BitVec.xor_assoc] using h

theorem u64_topk_xormask_desc (a b : BitVec 64) :
    (a ^^^ 0x7FFFFFFFFFFFFFFF#64).slt (b ^^^ 0x7FFFFFFFFFFFFFFF#64) = b.ult a := by
  rw [nsign64_eq, xor_not_eq, xor_not_eq, not_slt_not (by omega), u64_topk_xormask_asc]

/-- Branchless IEEE-754 `f32`/`f64` sign-magnitude to signed-int order maps. -/
def floatFlip32   (u : BitVec 32) : BitVec 32 := u ^^^ (if u.msb then 0x7FFFFFFF#32 else 0#32)
def floatFlip64   (u : BitVec 64) : BitVec 64 := u ^^^ (if u.msb then 0x7FFFFFFFFFFFFFFF#64 else 0#64)
def floatTopkFwd32 (u mask : BitVec 32) : BitVec 32 := floatFlip32 u ^^^ mask
def floatTopkInv32 (s mask : BitVec 32) : BitVec 32 := floatFlip32 (s ^^^ mask)
def floatTopkFwd64 (u mask : BitVec 64) : BitVec 64 := floatFlip64 u ^^^ mask
def floatTopkInv64 (s mask : BitVec 64) : BitVec 64 := floatFlip64 (s ^^^ mask)

theorem floatFlip32_involutive (u : BitVec 32) : floatFlip32 (floatFlip32 u) = u := by
  have hm : (0x7FFFFFFF#32 : BitVec 32).msb = false := by decide
  unfold floatFlip32; cases hu : u.msb <;> simp [BitVec.msb_xor, hu, hm, BitVec.xor_assoc]

theorem floatFlip64_involutive (u : BitVec 64) : floatFlip64 (floatFlip64 u) = u := by
  have hm : (0x7FFFFFFFFFFFFFFF#64 : BitVec 64).msb = false := by decide
  unfold floatFlip64; cases hu : u.msb <;> simp [BitVec.msb_xor, hu, hm, BitVec.xor_assoc]

theorem f32_topk_xform_inv (u mask : BitVec 32) : floatTopkInv32 (floatTopkFwd32 u mask) mask = u := by
  simp [floatTopkInv32, floatTopkFwd32, BitVec.xor_assoc, floatFlip32_involutive]

theorem f32_topk_sentinel_pad (mask : BitVec 32) :
    floatTopkFwd32 (floatTopkInv32 0x7FFFFFFF#32 mask) mask = 0x7FFFFFFF#32 := by
  unfold floatTopkFwd32 floatTopkInv32; rw [floatFlip32_involutive]; simp [BitVec.xor_assoc]

theorem f32_topk_xform_asc (a b : BitVec 32) :
    (floatTopkFwd32 a 0#32).slt (floatTopkFwd32 b 0#32) = ieeeTotalLt a b := by
  have hfl : ∀ u : BitVec 32, floatFlip32 u = flipSign 32 (floatToOrdered 32 u) := fun u => by
    unfold floatFlip32 floatToOrdered flipSign; cases u.msb <;> simp [BitVec.xor_assoc]
  unfold floatTopkFwd32
  rw [BitVec.xor_zero, BitVec.xor_zero, hfl, hfl, SelectBitSlice.flipSign32_preserves_lt,
      flipSign_involutive, flipSign_involutive, SelectBitSlice.float32ToOrdered_preserves_lt]

theorem f32_topk_xform_desc (a b : BitVec 32) :
    (floatTopkFwd32 a (~~~0#32)).slt (floatTopkFwd32 b (~~~0#32)) = ieeeTotalLt b a := by
  unfold floatTopkFwd32
  rw [xor_not_eq, xor_not_eq, BitVec.xor_zero, BitVec.xor_zero, not_slt_not (by omega)]
  simpa [floatTopkFwd32] using f32_topk_xform_asc b a

theorem f64_topk_xform_inv (u mask : BitVec 64) : floatTopkInv64 (floatTopkFwd64 u mask) mask = u := by
  simp [floatTopkInv64, floatTopkFwd64, BitVec.xor_assoc, floatFlip64_involutive]

theorem f64_topk_sentinel_pad (mask : BitVec 64) :
    floatTopkFwd64 (floatTopkInv64 0x7FFFFFFFFFFFFFFF#64 mask) mask = 0x7FFFFFFFFFFFFFFF#64 := by
  unfold floatTopkFwd64 floatTopkInv64; rw [floatFlip64_involutive]; simp [BitVec.xor_assoc]

theorem f64_topk_xform_asc (a b : BitVec 64) :
    (floatTopkFwd64 a 0#64).slt (floatTopkFwd64 b 0#64) = ieeeTotalLt a b := by
  have hfl : ∀ u : BitVec 64, floatFlip64 u = flipSign 64 (floatToOrdered 64 u) := fun u => by
    unfold floatFlip64 floatToOrdered flipSign; cases u.msb <;> simp [BitVec.xor_assoc]
  unfold floatTopkFwd64
  rw [BitVec.xor_zero, BitVec.xor_zero, hfl, hfl, SelectBitSlice.flipSign64_preserves_lt,
      flipSign_involutive, flipSign_involutive, SelectBitSlice.float64ToOrdered_preserves_lt]

theorem f64_topk_xform_desc (a b : BitVec 64) :
    (floatTopkFwd64 a (~~~0#64)).slt (floatTopkFwd64 b (~~~0#64)) = ieeeTotalLt b a := by
  unfold floatTopkFwd64
  rw [xor_not_eq, xor_not_eq, BitVec.xor_zero, BitVec.xor_zero, not_slt_not (by omega)]
  simpa [floatTopkFwd64] using f64_topk_xform_asc b a

/-- Mapping keys through order-reversing `f`/`g`, sorting ascending, and inverting sorts descending. -/
theorem kv_down_inversion_sorts_desc {α β γ : Type}
    (leA : α → α → Prop) (leB : β → β → Prop) (f : α → β) (g : β → α)
    (hinv : ∀ x, g (f x) = x) (hrev : ∀ a b, leB (f a) (f b) ↔ leA b a)
    (xs : List (α × γ)) (ys : List (β × γ))
    (hperm : ys.Perm (xs.map fun p => (f p.1, p.2)))
    (hsorted : ys.Pairwise fun p q => leB p.1 q.1) :
    let out := ys.map fun p => (g p.1, p.2)
    out.Perm xs ∧ out.Pairwise fun p q => leA q.1 p.1 := by
  dsimp only
  have hmem : ∀ p ∈ ys, ∃ a, p.1 = f a := fun p hp => by
    rcases List.mem_map.mp (hperm.subset hp) with ⟨q, _, rfl⟩; exact ⟨q.1, rfl⟩
  refine ⟨?_, ?_⟩
  · have hmap := hperm.map fun p : β × γ => (g p.1, p.2)
    rw [List.map_map] at hmap
    have hid : ((fun p : β × γ => (g p.1, p.2)) ∘ (fun p : α × γ => (f p.1, p.2))) = id :=
      funext fun ⟨_, _⟩ => by simp [hinv]
    simpa [hid] using hmap
  · rw [List.pairwise_map]
    exact List.Pairwise.imp_of_mem (fun {p q} hp hq hpq => by
      rcases hmem p hp with ⟨a, ha⟩; rcases hmem q hq with ⟨b, hb⟩
      rw [ha, hb] at hpq ⊢; rw [hinv, hinv]; exact (hrev a b).mp hpq) hsorted

/-- Non-strict IEEE-754 total order (`a ≤ b` iff `¬(b < a)`). -/
def ieeeTotalLe {w : Nat} (a b : BitVec w) : Prop := ieeeTotalLt b a = false

private theorem sle_iff_not_slt {w : Nat} (a b : BitVec w) : a.sle b = true ↔ b.slt a = false := by
  rw [BitVec.sle_eq_decide, BitVec.slt_eq_decide]; simp only [decide_eq_true_eq, decide_eq_false_iff_not]; omega

private theorem ule_iff_not_ult {w : Nat} (a b : BitVec w) : a.ule b = true ↔ b.ult a = false := by
  rw [BitVec.ule_eq_decide, BitVec.ult_eq_decide]; simp only [decide_eq_true_eq, decide_eq_false_iff_not]; omega

theorem kv_down_i32_sorts_desc {γ : Type} (xs ys : List (BitVec 32 × γ))
    (hp : ys.Perm (xs.map fun p => (~~~p.1, p.2))) (hs : ys.Pairwise fun p q => p.1.sle q.1 = true) :
    (ys.map fun p => (~~~p.1, p.2)).Perm xs ∧ (ys.map fun p => (~~~p.1, p.2)).Pairwise fun p q => q.1.sle p.1 = true :=
  kv_down_inversion_sorts_desc (·.sle · = true) (·.sle · = true) (~~~ ·) (~~~ ·) (fun _ => BitVec.not_not)
    (fun _ _ => by rw [sle_iff_not_slt, sle_iff_not_slt, not_slt_not (by omega)]) xs ys hp hs

theorem kv_down_u32_sorts_desc {γ : Type} (xs ys : List (BitVec 32 × γ))
    (hp : ys.Perm (xs.map fun p => (p.1 ^^^ 0x7FFFFFFF#32, p.2))) (hs : ys.Pairwise fun p q => p.1.sle q.1 = true) :
    (ys.map fun p => (p.1 ^^^ 0x7FFFFFFF#32, p.2)).Perm xs ∧
      (ys.map fun p => (p.1 ^^^ 0x7FFFFFFF#32, p.2)).Pairwise fun p q => q.1.ule p.1 = true :=
  kv_down_inversion_sorts_desc (·.ule · = true) (·.sle · = true) (· ^^^ 0x7FFFFFFF#32) (· ^^^ 0x7FFFFFFF#32)
    (fun _ => by simp [BitVec.xor_assoc]) (fun _ _ => by rw [sle_iff_not_slt, ule_iff_not_ult, u32_topk_xormask_desc]) xs ys hp hs

theorem kv_down_f32_sorts_desc {γ : Type} (xs ys : List (BitVec 32 × γ))
    (hp : ys.Perm (xs.map fun p => (floatTopkFwd32 p.1 (~~~0#32), p.2))) (hs : ys.Pairwise fun p q => p.1.sle q.1 = true) :
    (ys.map fun p => (floatTopkInv32 p.1 (~~~0#32), p.2)).Perm xs ∧
      (ys.map fun p => (floatTopkInv32 p.1 (~~~0#32), p.2)).Pairwise fun p q => ieeeTotalLe q.1 p.1 :=
  kv_down_inversion_sorts_desc ieeeTotalLe (·.sle · = true) (floatTopkFwd32 · (~~~0#32)) (floatTopkInv32 · (~~~0#32))
    (fun x => f32_topk_xform_inv x (~~~0#32)) (fun _ _ => by rw [sle_iff_not_slt, f32_topk_xform_desc]; rfl) xs ys hp hs

theorem kv_down_i64_sorts_desc {γ : Type} (xs ys : List (BitVec 64 × γ))
    (hp : ys.Perm (xs.map fun p => (~~~p.1, p.2))) (hs : ys.Pairwise fun p q => p.1.sle q.1 = true) :
    (ys.map fun p => (~~~p.1, p.2)).Perm xs ∧ (ys.map fun p => (~~~p.1, p.2)).Pairwise fun p q => q.1.sle p.1 = true :=
  kv_down_inversion_sorts_desc (·.sle · = true) (·.sle · = true) (~~~ ·) (~~~ ·) (fun _ => BitVec.not_not)
    (fun _ _ => by rw [sle_iff_not_slt, sle_iff_not_slt, not_slt_not (by omega)]) xs ys hp hs

theorem kv_down_u64_sorts_desc {γ : Type} (xs ys : List (BitVec 64 × γ))
    (hp : ys.Perm (xs.map fun p => (p.1 ^^^ 0x7FFFFFFFFFFFFFFF#64, p.2))) (hs : ys.Pairwise fun p q => p.1.sle q.1 = true) :
    (ys.map fun p => (p.1 ^^^ 0x7FFFFFFFFFFFFFFF#64, p.2)).Perm xs ∧
      (ys.map fun p => (p.1 ^^^ 0x7FFFFFFFFFFFFFFF#64, p.2)).Pairwise fun p q => q.1.ule p.1 = true :=
  kv_down_inversion_sorts_desc (·.ule · = true) (·.sle · = true) (· ^^^ 0x7FFFFFFFFFFFFFFF#64) (· ^^^ 0x7FFFFFFFFFFFFFFF#64)
    (fun _ => by simp [BitVec.xor_assoc]) (fun _ _ => by rw [sle_iff_not_slt, ule_iff_not_ult, u64_topk_xormask_desc]) xs ys hp hs

theorem kv_down_f64_sorts_desc {γ : Type} (xs ys : List (BitVec 64 × γ))
    (hp : ys.Perm (xs.map fun p => (floatTopkFwd64 p.1 (~~~0#64), p.2))) (hs : ys.Pairwise fun p q => p.1.sle q.1 = true) :
    (ys.map fun p => (floatTopkInv64 p.1 (~~~0#64), p.2)).Perm xs ∧
      (ys.map fun p => (floatTopkInv64 p.1 (~~~0#64), p.2)).Pairwise fun p q => ieeeTotalLe q.1 p.1 :=
  kv_down_inversion_sorts_desc ieeeTotalLe (·.sle · = true) (floatTopkFwd64 · (~~~0#64)) (floatTopkInv64 · (~~~0#64))
    (fun x => f64_topk_xform_inv x (~~~0#64)) (fun _ _ => by rw [sle_iff_not_slt, f64_topk_xform_desc]; rfl) xs ys hp hs

/-- Streams blocks while synthesizing contiguous indices starting at `off`. -/
def synthBlocks {α : Type} : List (List α) → Nat → List (α × Nat)
  | [],        _   => []
  | b :: rest, off => b.zip ((List.range b.length).map (off + ·)) ++ synthBlocks rest (off + b.length)

private theorem range_map_add_append (a b off : Nat) :
    (List.range (a + b)).map (off + ·) =
      (List.range a).map (off + ·) ++ (List.range b).map (off + a + ·) := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [← Nat.add_assoc, List.range_succ, List.map_append, ih, List.range_succ, List.map_append, List.append_assoc]
    simp [Nat.add_assoc]

/-- Block-wise index synthesis equals zipping the flattened keys with `[off, off + n)`. -/
theorem argtopk_synth_equiv {α : Type} (blocks : List (List α)) (off : Nat) :
    synthBlocks blocks off = blocks.flatten.zip ((List.range blocks.flatten.length).map (off + ·)) := by
  induction blocks generalizing off with
  | nil => simp [synthBlocks]
  | cons b rest ih =>
    simp only [synthBlocks, List.flatten_cons, List.length_append]
    rw [ih (off + b.length), range_map_add_append b.length rest.flatten.length off, List.zip_append (by simp)]

/-- Packs `(ku, idx) : BitVec 32 × BitVec 32` into `BitVec 64` with XOR order mask. -/
def packKeyIdx32 (ku idx : BitVec 32) (xormask : BitVec 64) : BitVec 64 :=
  ((ku.zeroExtend 64 <<< 32) ||| idx.zeroExtend 64) ^^^ xormask

def unpackKey32 (p xormask : BitVec 64) : BitVec 32 := ((p ^^^ xormask) >>> 32).truncate 32
def unpackIdx32 (p xormask : BitVec 64) : BitVec 32 := (p ^^^ xormask).truncate 32

private theorem or_shift_eq_add (k a b : Nat) (hb : b < 2 ^ k) : (a * 2 ^ k ||| b) = a * 2 ^ k + b := by
  apply Nat.eq_of_testBit_eq; intro i; rw [Nat.testBit_or]
  by_cases hi : i < k
  · have h0 : (a * 2 ^ k).testBit i = false := by
      rw [← Nat.shiftLeft_eq, Nat.testBit_shiftLeft]; simp [show ¬(k ≤ i) by omega]
    have hk : 2 ^ k = 2 ^ i * (2 * 2 ^ (k - 1 - i)) := by
      rw [← Nat.mul_assoc, show 2 ^ i * 2 = 2 ^ (i + 1) by rw [Nat.pow_succ], ← Nat.pow_add]; congr 1; omega
    have hdiv : a * 2 ^ k = 2 ^ i * (2 * (a * 2 ^ (k - 1 - i))) := by rw [hk]; simp only [Nat.mul_left_comm]
    rw [h0, Bool.false_or, Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
        hdiv, Nat.mul_add_div (Nat.pow_pos (by omega)), Nat.mul_add_mod]
  · have h1 : b.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by omega) (by omega)))
    have hk : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by rw [← Nat.pow_add]; congr 1; omega
    rw [h1, Bool.or_false, Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq, hk,
        ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, Nat.mul_comm a,
        Nat.mul_add_div (Nat.pow_pos (by omega)), Nat.div_eq_of_lt hb, Nat.add_zero,
        Nat.mul_div_right _ (Nat.pow_pos (by omega))]

private theorem pack_toNat_raw (ku idx : BitVec 32) :
    ((ku.zeroExtend 64 <<< 32) ||| idx.zeroExtend 64).toNat = ku.toNat * 2 ^ 32 + idx.toNat := by
  have hku := ku.isLt; have hidx := idx.isLt
  have hhi : (ku.zeroExtend 64 <<< 32).toNat = ku.toNat * 2 ^ 32 := by
    rw [BitVec.toNat_shiftLeft, BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth, Nat.shiftLeft_eq,
        Nat.mod_eq_of_lt (by omega : ku.toNat < 2 ^ 64), Nat.mod_eq_of_lt (by omega : ku.toNat * 2 ^ 32 < 2 ^ 64)]
  have hlo : (idx.zeroExtend 64).toNat = idx.toNat := by
    rw [BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth, Nat.mod_eq_of_lt (by omega : idx.toNat < 2 ^ 64)]
  rw [BitVec.toNat_or, hhi, hlo]; exact or_shift_eq_add 32 ku.toNat idx.toNat hidx

/-- Packing `(ku, idx)` into `BitVec 64` unpacks losslessly and preserves strict ascending/descending key order. -/
theorem argtopk_packed32_order (ku_a ku_b idx_a idx_b : BitVec 32) (m : BitVec 64) :
    (unpackKey32 (packKeyIdx32 ku_a idx_a m) m = ku_a ∧ unpackIdx32 (packKeyIdx32 ku_a idx_a m) m = idx_a) ∧
    (ku_a.ult ku_b = true →
      (packKeyIdx32 ku_a idx_a 0x8000000000000000#64).slt (packKeyIdx32 ku_b idx_b 0x8000000000000000#64) = true) ∧
    (ku_b.ult ku_a = true →
      (packKeyIdx32 ku_a idx_a 0x7FFFFFFFFFFFFFFF#64).slt (packKeyIdx32 ku_b idx_b 0x7FFFFFFFFFFFFFFF#64) = true) := by
  have hraw_a := pack_toNat_raw ku_a idx_a; have hraw_b := pack_toNat_raw ku_b idx_b
  have hidx_a := idx_a.isLt; have hidx_b := idx_b.isLt
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · apply BitVec.eq_of_toNat_eq; unfold unpackKey32 packKeyIdx32
    rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, BitVec.truncate_eq_setWidth,
        BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, hraw_a, Nat.shiftRight_eq_div_pow,
        Nat.mul_comm ku_a.toNat, Nat.mul_add_div (Nat.pow_pos (by omega)), Nat.div_eq_of_lt hidx_a,
        Nat.add_zero, Nat.mod_eq_of_lt ku_a.isLt]
  · apply BitVec.eq_of_toNat_eq; unfold unpackIdx32 packKeyIdx32
    rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, BitVec.truncate_eq_setWidth,
        BitVec.toNat_setWidth, hraw_a, Nat.mul_comm ku_a.toNat, Nat.mul_add_mod, Nat.mod_eq_of_lt hidx_a]
  · intro hlt; unfold packKeyIdx32
    rw [u64_topk_xormask_asc, BitVec.ult_eq_decide, decide_eq_true_eq, hraw_a, hraw_b]
    rw [BitVec.ult_eq_decide, decide_eq_true_eq] at hlt; omega
  · intro hlt; unfold packKeyIdx32
    rw [u64_topk_xormask_desc, BitVec.ult_eq_decide, decide_eq_true_eq, hraw_a, hraw_b]
    rw [BitVec.ult_eq_decide, decide_eq_true_eq] at hlt; omega

end ApiSymmetry