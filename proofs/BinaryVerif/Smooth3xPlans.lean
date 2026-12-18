module

public import BinaryVerif.Smooth3x
public import BinaryVerif.Smooth3xCert

/-!
Compiled smooth `3 * 2^k` VPM-Sort circuits and integer soundness theorems:
- `circuit_i32_768` (`W = 8`, `M = 96 = 3 * 32`, `r_st6` + `bitonicClean 4`)
- `circuit_i32_761` (`padInf 761 768` wrapper around `circuit_i32_768`)
-/

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

/-! ### `vtMerge3x`: 2^w-column vertical-transpose merger for `3 * 2^(k0 + r)` rows -/

def Builder.vtMerge3x (k0 r : Nat) : Nat → Array (Array Nat) → Builder → Array Nat × Builder
  | 0,     cols, st => (cols.getD 0 #[], st)
  | w + 1, cols, st =>
    let half := 2 ^ w; let len := 3 * 2 ^ (w + k0 + r)
    let leftCols  := (Array.range half).map fun c => cols.getD c #[]
    let rightCols := (Array.range half).map fun c => cols.getD (half + c) #[]
    let (L, st1) := Builder.vtMerge3x k0 r w leftCols st
    let (R, st2) := Builder.vtMerge3x k0 r w rightCols st1
    let (lo0, hi0, st3) := vtPairRevLoop len L R len #[] #[] st2
    let (lo1, st4) := Builder.bitonic3x (w + k0) r lo0 st3
    let (hi1, st5) := Builder.bitonic3x (w + k0) r hi0 st4
    (lo1 ++ hi1, st5)

private theorem vtMergeCols3x_congr_p (k0 r w : Nat) (f g : Nat → Nat → Bool)
    (heq : ∀ c i, c < 2 ^ w → i < 3 * 2 ^ (k0 + r) → f c i = g c i) :
    ∀ idx, idx < 2 ^ w * (3 * 2 ^ (k0 + r)) →
      vtMergeCols3x k0 r w f idx = vtMergeCols3x k0 r w g idx := by
  induction w generalizing f g with
  | zero => intro idx hidx; exact heq 0 idx (by omega) (by simpa using hidx)
  | succ w ih =>
    intro idx hidx; simp only [vtMergeCols3x]
    have hL := ih f g fun c i hc hi => heq c i (by rw [Nat.pow_succ]; omega) hi
    have hR := ih (fun c => f (2 ^ w + c)) (fun c => g (2 ^ w + c)) fun c i hc hi => heq (2 ^ w + c) i (by rw [Nat.pow_succ]; omega) hi
    have hlen : 2 ^ w * (3 * 2 ^ (k0 + r)) = 3 * 2 ^ (w + k0 + r) := by
      rw [show w + k0 + r = w + (k0 + r) by omega, Nat.pow_add 2 w (k0 + r), Nat.mul_left_comm]
    have htot : 2 ^ (w + 1) * (3 * 2 ^ (k0 + r)) = 2 * (3 * 2 ^ (w + k0 + r)) := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc, hlen]
    by_cases hs : idx < 3 * 2 ^ (w + k0 + r)
    · simp only [hs, ↓reduceIte]; exact bitonicClean3x_congr (w + k0) r _ _
        (fun j hj => by unfold revPairLo; rw [hL j (by omega), hR (3 * 2 ^ (w + k0 + r) - 1 - j) (by omega)]) idx hs
    · simp only [hs, ↓reduceIte]; exact bitonicClean3x_congr (w + k0) r _ _
        (fun j hj => by unfold revPairHi; rw [hL j (by omega), hR (3 * 2 ^ (w + k0 + r) - 1 - j) (by omega)]) (idx - 3 * 2 ^ (w + k0 + r)) (by omega)

private theorem vtPairRevLoop_spec_p (len : Nat) (L R : Array Nat) (st : Builder) (hwf : st.wf)
    (hltL : ∀ i, i < len → L.getD i 0 < st.size) (hltR : ∀ i, i < len → R.getD i 0 < st.size) :
    let (lo0, hi0, st1) := vtPairRevLoop len L R len #[] #[] st
    st1.wf ∧ st.Extends st1 ∧ lo0.size = len ∧ hi0.size = len ∧
    (∀ i, i < len → lo0.getD i 0 < st1.size ∧ hi0.getD i 0 < st1.size) ∧
    (∀ v i, i < len →
      st1.evalW v (lo0.getD i 0) = (st.evalW v (L.getD i 0) && st.evalW v (R.getD (len - 1 - i) 0)) ∧
      st1.evalW v (hi0.getD i 0) = (st.evalW v (L.getD i 0) || st.evalW v (R.getD (len - 1 - i) 0))) := by
  have go : ∀ k, k ≤ len →
      let (lo0, hi0, st1) := vtPairRevLoop len L R k #[] #[] st
      st1.wf ∧ st.Extends st1 ∧ lo0.size = k ∧ hi0.size = k ∧
      (∀ i, i < k → lo0.getD i 0 < st1.size ∧ hi0.getD i 0 < st1.size) ∧
      (∀ v i, i < k →
        st1.evalW v (lo0.getD i 0) = (st.evalW v (L.getD i 0) && st.evalW v (R.getD (len - 1 - i) 0)) ∧
        st1.evalW v (hi0.getD i 0) = (st.evalW v (L.getD i 0) || st.evalW v (R.getD (len - 1 - i) 0))) := by
    intro k hk; induction k with
    | zero => exact ⟨hwf, .refl st, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
    | succ k ih =>
      have hp := ih (by omega); simp only [vtPairRevLoop]
      generalize vtPairRevLoop len L R k #[] #[] st = rp at hp ⊢
      rcases rp with ⟨loA, hiA, sA⟩; dsimp only at hp ⊢; rcases hp with ⟨hwfA, hextA, hszLA, hszHA, hltA, hevA⟩
      have hce := Builder.ce_spec sA hwfA (L.getD k 0) (R.getD (len - 1 - k) 0)
        (Nat.lt_of_lt_of_le (hltL k (by omega)) hextA.2.1) (Nat.lt_of_lt_of_le (hltR (len - 1 - k) (by omega)) hextA.2.1)
      generalize sA.ce (L.getD k 0) (R.getD (len - 1 - k) 0) = rc at hce ⊢
      rcases rc with ⟨⟨lo, hi⟩, sB⟩; dsimp only at hce ⊢; rcases hce with ⟨hwfB, hextB, hlo, hhi, hevB⟩
      refine ⟨hwfB, hextA.trans hextB, by simp [hszLA], by simp [hszHA], fun i hi_k => ?_, fun v i hi_k => ?_⟩
      · by_cases c : i < k
        · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
          exact ⟨Nat.lt_of_lt_of_le (hltA i c).1 hextB.2.1, Nat.lt_of_lt_of_le (hltA i c).2 hextB.2.1⟩
        · have heq : i = k := by omega
          subst heq; exact ⟨by rw [← hszLA, getD_push_eq]; exact hlo, by rw [← hszHA, getD_push_eq]; exact hhi⟩
      · by_cases c : i < k
        · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
              hextB.2.2 v _ (hltA i c).1, hextB.2.2 v _ (hltA i c).2]; exact hevA v i c
        · have heq : i = k := by omega
          subst heq; have hb := hevB v
          rw [hextA.2.2 v _ (hltL i (by omega)), hextA.2.2 v _ (hltR (len - 1 - i) (by omega))] at hb
          exact ⟨by rw [← hszLA, getD_push_eq, hszLA]; exact hb.1, by rw [← hszHA, getD_push_eq, hszHA]; exact hb.2⟩
  exact go len (Nat.le_refl len)

theorem Builder.vtMerge3x_spec (k0 r w : Nat) (cols : Array (Array Nat))
    (hcols_sz : cols.size = 2 ^ w) (hcol_sz : ∀ c, c < 2 ^ w → (cols.getD c #[]).size = 3 * 2 ^ (k0 + r))
    (st : Builder) (hwf : st.wf)
    (hcol_lt : ∀ c i, c < 2 ^ w → i < 3 * 2 ^ (k0 + r) → (cols.getD c #[]).getD i 0 < st.size) :
    let res := Builder.vtMerge3x k0 r w cols st
    res.2.wf ∧ st.Extends res.2 ∧ res.1.size = 2 ^ w * (3 * 2 ^ (k0 + r)) ∧
    (∀ i, i < 2 ^ w * (3 * 2 ^ (k0 + r)) → res.1.getD i 0 < res.2.size) ∧
    (∀ v i, i < 2 ^ w * (3 * 2 ^ (k0 + r)) → res.2.evalW v (res.1.getD i 0) =
      vtMergeCols3x k0 r w (fun c j => st.evalW v ((cols.getD c #[]).getD j 0)) i) := by
  induction w generalizing cols st with
  | zero =>
    simp only [Builder.vtMerge3x, Nat.pow_zero, Nat.one_mul]
    exact ⟨hwf, .refl st, hcol_sz 0 (by omega), fun i hi => hcol_lt 0 i (by omega) hi, fun _ _ _ => rfl⟩
  | succ w ih =>
    let half := 2 ^ w; let M := 3 * 2 ^ (k0 + r); let len := 3 * 2 ^ (w + k0 + r)
    have hpow : 2 ^ (w + 1) = 2 * half := by dsimp [half]; rw [Nat.pow_succ]; omega
    have hlen : half * M = len := by dsimp [half, M, len]; rw [show w + k0 + r = w + (k0 + r) by omega, Nat.pow_add 2 w (k0 + r), Nat.mul_left_comm]
    have htot : 2 ^ (w + 1) * M = 2 * len := by rw [hpow, Nat.mul_assoc, hlen]
    simp only [Builder.vtMerge3x]
    let leftCols  := (Array.range half).map fun c => cols.getD c #[]
    let rightCols := (Array.range half).map fun c => cols.getD (half + c) #[]
    have h1 := ih leftCols (by simp [leftCols, half]) (fun c hc => by rw [getD_map_range half _ #[] c hc]; exact hcol_sz c (by omega))
      st hwf (fun c i hc hi => by rw [getD_map_range half _ #[] c hc]; exact hcol_lt c i (by omega) hi)
    generalize Builder.vtMerge3x k0 r w leftCols st = r1 at h1 ⊢
    rcases r1 with ⟨L, st1⟩; dsimp only at h1 ⊢; rcases h1 with ⟨hwf1, hext1, hszL, hltL, hevL⟩
    have h2 := ih rightCols (by simp [rightCols, half]) (fun c hc => by rw [getD_map_range half _ #[] c hc]; exact hcol_sz (half + c) (by omega))
      st1 hwf1 (fun c i hc hi => by rw [getD_map_range half _ #[] c hc]; exact Nat.lt_of_lt_of_le (hcol_lt (half + c) i (by omega) hi) hext1.2.1)
    generalize Builder.vtMerge3x k0 r w rightCols st1 = r2 at h2 ⊢
    rcases r2 with ⟨R, st2⟩; dsimp only at h2 ⊢; rcases h2 with ⟨hwf2, hext2, hszR, hltR, hevR⟩
    have hp := vtPairRevLoop_spec_p len L R st2 hwf2
      (fun i hi => Nat.lt_of_lt_of_le (hltL i (by rw [hlen]; exact hi)) hext2.2.1)
      (fun i hi => hltR i (by rw [hlen]; exact hi))
    generalize vtPairRevLoop len L R len #[] #[] st2 = rp at hp ⊢
    rcases rp with ⟨lo0, hi0, st3⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf3, hext3, hszLo0, hszHi0, hlt3, hev3⟩
    have hbL := Builder.bitonic3x_spec (w + k0) r lo0 hszLo0 st3 hwf3 fun i hi => (hlt3 i hi).1
    generalize Builder.bitonic3x (w + k0) r lo0 st3 = rL at hbL ⊢
    rcases rL with ⟨lo1, st4⟩; dsimp only at hbL ⊢; rcases hbL with ⟨hwf4, hext4, hszLo1, hltLo1, hevLo1⟩
    have hbH := Builder.bitonic3x_spec (w + k0) r hi0 hszHi0 st4 hwf4 fun i hi => Nat.lt_of_lt_of_le (hlt3 i hi).2 hext4.2.1
    generalize Builder.bitonic3x (w + k0) r hi0 st4 = rH at hbH ⊢
    rcases rH with ⟨hi1, st5⟩; dsimp only at hbH ⊢; rcases hbH with ⟨hwf5, hext5, hszHi1, hltHi1, hevHi1⟩
    refine ⟨hwf5, (((hext1.trans hext2).trans hext3).trans hext4).trans hext5, by rw [Array.size_append, hszLo1, hszHi1, htot]; omega, fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases c : i < len
      · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltLo1 i c) hext5.2.1
      · rw [getD_append_ge _ _ i (by omega) (by rw [htot] at hi; omega), hszLo1]; exact hltHi1 (i - len) (by rw [htot] at hi; omega)
    · have hL_ev : ∀ j, j < len → st2.evalW v (L.getD j 0) =
          vtMergeCols3x k0 r w (fun c t => st.evalW v ((cols.getD c #[]).getD t 0)) j := fun j hj => by
        rw [hext2.2.2 v _ (hltL j (by rw [hlen]; exact hj)), hevL v j (by rw [hlen]; exact hj)]
        exact vtMergeCols3x_congr_p k0 r w _ _ (fun c t hc _ => by rw [getD_map_range half _ #[] c hc]) j (by rw [hlen]; exact hj)
      have hR_ev : ∀ j, j < len → st2.evalW v (R.getD j 0) =
          vtMergeCols3x k0 r w (fun c t => st.evalW v ((cols.getD (half + c) #[]).getD t 0)) j := fun j hj => by
        rw [hevR v j (by rw [hlen]; exact hj)]
        exact vtMergeCols3x_congr_p k0 r w _ _ (fun c t hc ht => by
          rw [getD_map_range half _ #[] c hc, hext1.2.2 v _ (hcol_lt (half + c) t (by omega) ht)]) j (by rw [hlen]; exact hj)
      simp only [vtMergeCols3x]
      by_cases c : i < 3 * 2 ^ (w + k0 + r)
      · simp only [c, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), hext5.2.2 v _ (hltLo1 i c), hevLo1 v i c]
        exact bitonicClean3x_congr (w + k0) r _ _ (fun j hj => by rw [(hev3 v j hj).1, hL_ev j hj, hR_ev (len - 1 - j) (by omega)]; rfl) i c
      · simp only [c, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by rw [htot] at hi; omega), hszLo1, hevHi1 v (i - len) (by rw [htot] at hi; omega)]
        exact bitonicClean3x_congr (w + k0) r _ _ (fun j hj => by
          rw [hext4.2.2 v _ (hlt3 j hj).2, (hev3 v j hj).2, hL_ev j hj, hR_ev (len - 1 - j) (by omega)]; rfl) (i - len) (by rw [htot] at hi; omega)

/-! ### `vpm48` (`4 × vs12` + `vm4_3(4)` + `f4_4_d4`) and `vpm96` (`2 × vpm48` + `vm2_6(8)` + `f2_8_d2`) -/

def applyStridedNet (net : List (Nat × Nat)) (stride len : Nat) (ws : Array Nat) :
    Nat → Array (Array Nat) → Builder → Array (Array Nat) × Builder
  | 0,     acc, s => (acc, s)
  | t + 1, acc, s =>
    let (acc1, s1) := applyStridedNet net stride len ws t acc s
    let sub := (Array.range len).map fun j => ws.getD (t + stride * j) 0
    let (subS, s2) := Builder.applyNet net sub s1
    (acc1.push subS, s2)

def Builder.vpm48 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (q0, st1) := Builder.applyNet vs12_net (ws.extract 0 12) st
  let (q1, st2) := Builder.applyNet vs12_net (ws.extract 12 24) st1
  let (q2, st3) := Builder.applyNet vs12_net (ws.extract 24 36) st2
  let (q3, st4) := Builder.applyNet vs12_net (ws.extract 36 48) st3
  let qall := q0 ++ q1 ++ q2 ++ q3
  let interT (t : Nat) : Array Nat := (Array.range 12).map fun idx => qall.getD (t + 4 * ((idx % 4) * 3 + idx / 4)) 0
  let (s0, st5) := Builder.applyNet vm4_3_net (interT 0) st4
  let (s1, st6) := Builder.applyNet vm4_3_net (interT 1) st5
  let (s2, st7) := Builder.applyNet vm4_3_net (interT 2) st6
  let (s3, st8) := Builder.applyNet vm4_3_net (interT 3) st7
  let merged := (Array.range 48).map fun i =>
    if i % 4 = 0 then s0.getD (i / 4) 0 else if i % 4 = 1 then s1.getD (i / 4) 0
    else if i % 4 = 2 then s2.getD (i / 4) 0 else s3.getD (i / 4) 0
  Builder.applyNet (instantiate 4 12 f4_4_d4) merged st8

def Builder.vpm96 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (h0, st1) := Builder.vpm48 (ws.extract 0 48) st
  let (h1, st2) := Builder.vpm48 (ws.extract 48 96) st1
  let hall := h0 ++ h1
  let (lanes, st3) := applyStridedNet vm2_6_net 8 12 hall 8 #[] st2
  let merged := (Array.range 96).map fun i => (lanes.getD (i % 8) #[]).getD (i / 8) 0
  Builder.applyNet (instantiate 8 12 f2_8_d2) merged st3

def col96 (ws : Array Nat) (c : Nat) : Array Nat :=
  (Array.range 96).map fun r => ws.getD (r * 8 + c) 0

def buildCols96 (ws : Array Nat) : Nat → Array (Array Nat) → Builder → Array (Array Nat) × Builder
  | 0,     acc, s => (acc, s)
  | c + 1, acc, s =>
    let r1 := buildCols96 ws c acc s
    let r2 := Builder.vpm96 (col96 ws c) r1.2
    (r1.1.push r2.1, r2.2)

def Builder.build768 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let r1 := buildCols96 ws 8 #[] st
  Builder.vtMerge3x 1 4 3 r1.1 r1.2

def init768 : Builder := { numInputs := 768, gates := #[] }
def init761 : Builder := { numInputs := 761, gates := #[] }
def inp761  : Array Nat := Array.range 761 ++ (Array.range 7).map fun _ => 761

def circuit_i32_768 : Circuit :=
  let rb := Builder.build768 (Array.range 768) init768
  { numInputs := 768, gates := rb.2.gates, outputs := rb.1 }

def circuit_i32_761 : Circuit :=
  let rb := Builder.build768 inp761 init761
  { numInputs := 761, gates := rb.2.gates, outputs := rb.1.extract 0 761 }

end BinaryVerif
