module

public import VpmSort

@[expose] public section

namespace TopK

open PeriodicMerge
open VerticalTransposeSort
open VpmSort

/-- Full compare-exchange (`full a b`) or min-only gate (`half a b`: `a := min(a, b)`). -/
inductive TGate where
  | full (a b : Nat)
  | half (a b : Nat)
  deriving DecidableEq, Repr

def TGate.wires : TGate → Nat × Nat
  | .full a b => (a, b)
  | .half a b => (a, b)

def applyTGate : TGate → (Nat → Bool) → (Nat → Bool)
  | .full a b, v => applyCE a b v
  | .half a b, v => fun w => if w = a then (v a && v b) else v w

def applyTGates : List TGate → (Nat → Bool) → (Nat → Bool)
  | [], v => v
  | g :: rest, v => applyTGates rest (applyTGate g v)

def applyTGateMask : TGate → Nat → Nat
  | .full a b, m => applyCEMask a b m
  | .half a b, m => if m.testBit a && !m.testBit b then m ^^^ (1 <<< a) else m

def applyTGatesMask : List TGate → Nat → Nat
  | [], m => m
  | g :: rest, m => applyTGatesMask rest (applyTGateMask g m)

private theorem testBit_applyTGateMask (g : TGate) (hne : g.wires.1 ≠ g.wires.2) (m w : Nat) :
    (applyTGateMask g m).testBit w = applyTGate g (fun i => m.testBit i) w := by
  cases g with
  | full a b => exact testBit_applyCEMask a b m w hne
  | half a b =>
    unfold applyTGateMask applyTGate
    by_cases hc : (m.testBit a && !m.testBit b) = true
    · simp only [hc, ↓reduceIte, Nat.testBit_xor, testBit_one_shiftLeft]; grind
    · simp only [hc]; grind

theorem testBit_applyTGatesMask (net : List TGate)
    (hne : ∀ g ∈ net, g.wires.1 ≠ g.wires.2) (m w : Nat) :
    (applyTGatesMask net m).testBit w = applyTGates net (fun i => m.testBit i) w := by
  induction net generalizing m with
  | nil => rfl
  | cons g rest ih =>
    simp only [applyTGatesMask, applyTGates]
    rw [ih (fun q hq => hne q (List.mem_cons_of_mem _ hq)) (applyTGateMask g m)]
    have hfun : (fun i => (applyTGateMask g m).testBit i) = applyTGate g (fun i => m.testBit i) :=
      funext fun i => testBit_applyTGateMask g (hne g (List.mem_cons_self ..)) m i
    rw [hfun]

theorem applyTGates_congr (W : Nat) (net : List TGate) (u1 u2 : Nat → Bool)
    (hb : ∀ g ∈ net, g.wires.1 < W ∧ g.wires.2 < W) (heq : ∀ w, w < W → u1 w = u2 w) :
    ∀ w, w < W → applyTGates net u1 w = applyTGates net u2 w := by
  induction net generalizing u1 u2 with
  | nil => exact heq
  | cons g rest ih =>
    have hg := hb g (List.mem_cons_self ..)
    refine ih _ _ (fun q hq => hb q (List.mem_cons_of_mem _ hq)) fun w hw => ?_
    cases g <;> simp only [applyTGate, applyCE] <;> dsimp only [TGate.wires] at hg <;>
      rw [heq _ hg.1, heq _ hg.2, heq w hw]

theorem applyTGates_append (xs ys : List TGate) (v : Nat → Bool) :
    applyTGates (xs ++ ys) v = applyTGates ys (applyTGates xs v) := by
  induction xs generalizing v with | nil => rfl | cons x xs ih => exact ih (applyTGate x v)

/-- Bridges bitmask verification of the low `K` output wires of `net` to `IsSortedWithZeros K Z`. -/
theorem isSorted_of_tgateMask (W K Z : Nat) (net : List TGate) (inp : Nat) (v : Nat → Bool)
    (hKW : K ≤ W) (hZ : Z ≤ K)
    (hb : ∀ g ∈ net, g.wires.1 < W ∧ g.wires.2 < W) (hne : ∀ g ∈ net, g.wires.1 ≠ g.wires.2)
    (hin : ∀ i, i < W → inp.testBit i = v i)
    (heq : (applyTGatesMask net inp &&& ((1 <<< K) - 1)) = sortedMask K Z) :
    IsSortedWithZeros K Z (applyTGates net v) := by
  refine ⟨hZ, fun w hw => ?_⟩
  rw [← applyTGates_congr W net (fun i => inp.testBit i) v hb hin w (by omega),
      ← testBit_applyTGatesMask net hne inp w, ← testBit_and_lowMask hw, heq, testBit_sortedMask K Z w hZ hw]

private theorem applyTGate_comm (g1 g2 : TGate) (hdisj : sharesWire g1.wires g2.wires = false) (v : Nat → Bool) :
    applyTGate g2 (applyTGate g1 v) = applyTGate g1 (applyTGate g2 v) := by
  unfold sharesWire at hdisj; simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hdisj
  funext w; cases g1 <;> cases g2 <;> simp only [TGate.wires] at hdisj <;> unfold applyTGate applyCE <;> grind

def pullTGate (g : TGate) : List TGate → Option (List TGate)
  | [] => none
  | b :: rest =>
    if g == b then some rest
    else if sharesWire g.wires b.wires then none
    else (pullTGate g rest).map (b :: ·)

private theorem pullTGate_sound (g : TGate) (bs bs' : List TGate)
    (hp : pullTGate g bs = some bs') (v : Nat → Bool) :
    applyTGates bs v = applyTGates bs' (applyTGate g v) := by
  induction bs generalizing bs' v with
  | nil => simp [pullTGate] at hp
  | cons b rest ih =>
    unfold pullTGate at hp
    split at hp
    · have hgb : g = b := beq_iff_eq.mp ‹_›; injection hp with hrest; subst hrest; subst hgb; rfl
    · split at hp
      · cases hp
      · have hdisjF : sharesWire g.wires b.wires = false := Bool.eq_false_iff.mpr ‹_›
        cases hrec : pullTGate g rest with
        | none => simp [hrec] at hp
        | some rest' =>
          simp only [hrec, Option.map_some, Option.some.injEq] at hp; subst hp
          rw [applyTGates, ih rest' hrec (applyTGate b v), ← applyTGate_comm g b hdisjF v]; rfl

def topoEquivT : List TGate → List TGate → Bool
  | [], [] => true
  | [], _ :: _ => false
  | a :: rest, bs => match pullTGate a bs with | none => false | some bs' => topoEquivT rest bs'

theorem applyTGates_topoEquivT (a b : List TGate) (h : topoEquivT a b = true) (v : Nat → Bool) :
    applyTGates a v = applyTGates b v := by
  induction a generalizing b v with
  | nil => cases b with | nil => rfl | cons _ _ => simp [topoEquivT] at h
  | cons g rest ih =>
    unfold topoEquivT at h
    cases hp : pullTGate g b with
    | none => rw [hp] at h; cases h
    | some bs' => rw [hp] at h; rw [pullTGate_sound g b bs' hp v]; exact ih bs' h (applyTGate g v)

/-- Retaining `min (z c) k` zeros per lane preserves the global smallest `k` elements across `W` lanes. -/
theorem vertical_topk_sound (W k : Nat) (z : Nat → Nat) :
    let Ztot := sumRange z W
    let Zsurv := sumRange (fun c => min (z c) k) W
    min Ztot k ≤ Zsurv ∧ Zsurv ≤ Ztot ∧
      ∀ i, i < k → decide (Zsurv ≤ i) = decide (Ztot ≤ i) := by
  have hbounds : min (sumRange z W) k ≤ sumRange (fun c => min (z c) k) W ∧
      sumRange (fun c => min (z c) k) W ≤ sumRange z W := by
    induction W with | zero => simp [sumRange] | succ m ih => simp only [sumRange]; omega
  exact ⟨hbounds.1, hbounds.2, fun i hi => decide_eq_decide.mpr (by omega)⟩

private theorem toInt_not_eq (w : Nat) (hw : 0 < w) (x : BitVec w) : (~~~x).toInt = -x.toInt - 1 := by
  have hx := x.isLt
  have heven : 2 ^ w = 2 * 2 ^ (w - 1) := by
    have h : w = (w - 1) + 1 := by omega
    conv => lhs; rw [h, Nat.pow_succ]
    omega
  have hnx : (~~~x).toNat = 2 ^ w - 1 - x.toNat := BitVec.toNat_not
  have hsum : ((~~~x).toNat : Int) + (x.toNat : Int) + 1 = (2 ^ w : Nat) := by exact_mod_cast (by omega : (~~~x).toNat + x.toNat + 1 = 2 ^ w)
  have h2pow : ((2 ^ w : Nat) : Int) = (2 ^ w : Int) := by exact_mod_cast rfl
  rw [BitVec.toInt_eq_toNat_cond, BitVec.toInt_eq_toNat_cond]
  by_cases h1 : 2 * x.toNat < 2 ^ w
  · have h2 : ¬(2 * (~~~x).toNat < 2 ^ w) := by omega
    simp only [h1, h2, ↓reduceIte]; omega
  · have h2 : 2 * (~~~x).toNat < 2 ^ w := by omega
    simp only [h1, h2, ↓reduceIte]; omega

/-- Bitwise complement is an order-reversing involution on signed `w`-bit integers. -/
theorem topk_xormask_bv_reverses (w : Nat) (hw : 0 < w) (a b : BitVec w) :
    ~~~(~~~a) = a ∧ (BitVec.slt (~~~a) (~~~b) = BitVec.slt b a) := by
  refine ⟨BitVec.not_not, ?_⟩
  simp only [BitVec.slt_eq_decide, toInt_not_eq w hw a, toInt_not_eq w hw b]
  exact decide_eq_decide.mpr (by omega)

theorem tk_k1_min_sound (a b : Bool) :
    (if (a && b) = false then 1 else 0) =
      min ((if a = false then 1 else 0) + (if b = false then 1 else 0)) 1 := by
  cases a <;> cases b <;> decide

end TopK
