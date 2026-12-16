module

public import BinaryVerif.Smooth3Clean

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

def Builder.vtMergeCols3 (m : Nat) (revHi : Bool := false) : Nat → Array (Array Nat) → Builder → Array Nat × Builder
  | 0,     cols, st => (cols.getD 0 #[], st)
  | w + 1, cols, st =>
    let half := 2 ^ w; let len := half * (3 * 2 ^ m)
    let leftCols  := (Array.range half).map fun c => cols.getD c #[]
    let rightCols := (Array.range half).map fun c => cols.getD (half + c) #[]
    let (L, st1) := Builder.vtMergeCols3 m revHi w leftCols st
    let (R, st2) := Builder.vtMergeCols3 m revHi w rightCols st1
    let (lo0, hi0, st3) := vtPairRevLoop len L R len #[] #[] st2
    let (lo1, st4) := Builder.bitonicClean3 m w lo0 st3
    let (hi1, st5) := Builder.bitonicClean3 m w (if revHi then hi0.reverse else hi0) st4
    (lo1 ++ hi1, st5)

private theorem vtMergeCols3_congr (m w : Nat) (revHi : Bool) (f g : Nat → Nat → Bool)
    (heq : ∀ c r, c < 2 ^ w → r < 3 * 2 ^ m → f c r = g c r) :
    ∀ idx, idx < 2 ^ w * (3 * 2 ^ m) →
      VpmSort.vtMergeCols3 m revHi w f idx = VpmSort.vtMergeCols3 m revHi w g idx := by
  induction w generalizing f g with
  | zero => intro idx hidx; exact heq 0 idx (by omega) (by simpa using hidx)
  | succ w ih =>
    intro idx hidx; unfold VpmSort.vtMergeCols3
    have hL := ih f g fun c r hc hr => heq c r (by rw [Nat.pow_succ]; omega) hr
    have hR := ih (fun c => f (2 ^ w + c)) (fun c => g (2 ^ w + c)) fun c r hc hr => heq (2 ^ w + c) r (by rw [Nat.pow_succ]; omega) hr
    have htot : 2 ^ (w + 1) * (3 * 2 ^ m) = 2 * (2 ^ w * (3 * 2 ^ m)) := by rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc]
    by_cases hs : idx < 2 ^ w * (3 * 2 ^ m)
    · simp only [hs, ↓reduceIte]; exact bitonicClean3_congr m w _ _
        (fun j hj => by unfold revPairLo; rw [hL j hj, hR (2 ^ w * (3 * 2 ^ m) - 1 - j) (by omega)]) idx hs
    · simp only [hs, ↓reduceIte]; cases revHi
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact bitonicClean3_congr m w _ _
          (fun j hj => by unfold revPairHi; rw [hL j hj, hR (2 ^ w * (3 * 2 ^ m) - 1 - j) (by omega)]) (idx - 2 ^ w * (3 * 2 ^ m)) (by omega)
      · simp only [↓reduceIte]; exact bitonicClean3_congr m w _ _
          (fun j hj => by unfold revPairHi; rw [hR j hj, hL (2 ^ w * (3 * 2 ^ m) - 1 - j) (by omega)]) (idx - 2 ^ w * (3 * 2 ^ m)) (by omega)

private theorem vtPairRevLoop_spec (len : Nat) (L R : Array Nat) (st : Builder) (hwf : st.wf)
    (hL : ∀ i, i < len → L.getD i 0 < st.size) (hR : ∀ i, i < len → R.getD i 0 < st.size) :
    ∀ k, k ≤ len →
      let (lo0, hi0, st') := vtPairRevLoop len L R k #[] #[] st
      st'.wf ∧ st.Extends st' ∧ lo0.size = k ∧ hi0.size = k ∧
      (∀ i, i < k → lo0.getD i 0 < st'.size ∧ hi0.getD i 0 < st'.size) ∧
      (∀ v i, i < k →
        st'.evalW v (lo0.getD i 0) = (st.evalW v (L.getD i 0) && st.evalW v (R.getD (len - 1 - i) 0)) ∧
        st'.evalW v (hi0.getD i 0) = (st.evalW v (L.getD i 0) || st.evalW v (R.getD (len - 1 - i) 0))) := by
  intro k hk; induction k with
  | zero => exact ⟨hwf, .refl st, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
  | succ k ih =>
    have hp := ih (by omega); simp only [vtPairRevLoop]
    generalize vtPairRevLoop len L R k #[] #[] st = rp at hp ⊢
    rcases rp with ⟨loA, hiA, stA⟩; dsimp only at hp ⊢; rcases hp with ⟨hwfA, hextA, hszLA, hszHA, hltA, hevA⟩
    have hc := Builder.ce_spec stA hwfA (L.getD k 0) (R.getD (len - 1 - k) 0)
      (Nat.lt_of_lt_of_le (hL k (by omega)) hextA.2.1) (Nat.lt_of_lt_of_le (hR (len - 1 - k) (by omega)) hextA.2.1)
    generalize stA.ce (L.getD k 0) (R.getD (len - 1 - k) 0) = rc at hc ⊢
    rcases rc with ⟨⟨lo, hi⟩, stB⟩; dsimp only at hc ⊢; rcases hc with ⟨hwfB, hextB, hloB, hhiB, hevB⟩
    refine ⟨hwfB, hextA.trans hextB, by simp [hszLA], by simp [hszHA], fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases hlt : i < k
      · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega)]
        exact ⟨Nat.lt_of_lt_of_le (hltA i hlt).1 hextB.2.1, Nat.lt_of_lt_of_le (hltA i hlt).2 hextB.2.1⟩
      · have heq : i = k := by omega
        subst heq; exact ⟨by rw [← hszLA, getD_push_eq]; exact hloB, by rw [← hszHA, getD_push_eq]; exact hhiB⟩
    · by_cases hlt : i < k
      · rw [getD_push_lt _ _ _ i (by omega), getD_push_lt _ _ _ i (by omega),
            hextB.2.2 v _ (hltA i hlt).1, hextB.2.2 v _ (hltA i hlt).2]; exact hevA v i hlt
      · have heq : i = k := by omega
        subst heq; have h := hevB v
        rw [hextA.2.2 v _ (hL i (by omega)), hextA.2.2 v _ (hR (len - 1 - i) (by omega))] at h
        exact ⟨by rw [← hszLA, getD_push_eq, hszLA]; exact h.1, by rw [← hszHA, getD_push_eq, hszHA]; exact h.2⟩

theorem Builder.vtMergeCols3_spec (m w : Nat) (revHi : Bool) (cols : Array (Array Nat))
    (hcols_sz : cols.size = 2 ^ w) (hcol_sz : ∀ c, c < 2 ^ w → (cols.getD c #[]).size = 3 * 2 ^ m)
    (st : Builder) (hwf : st.wf)
    (hcol_lt : ∀ c i, c < 2 ^ w → i < 3 * 2 ^ m → (cols.getD c #[]).getD i 0 < st.size) :
    let (out, st') := Builder.vtMergeCols3 m revHi w cols st
    st'.wf ∧ st.Extends st' ∧ out.size = 2 ^ w * (3 * 2 ^ m) ∧ (∀ i, i < 2 ^ w * (3 * 2 ^ m) → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 2 ^ w * (3 * 2 ^ m) → st'.evalW v (out.getD i 0) =
      VpmSort.vtMergeCols3 m revHi w (fun c r => st.evalW v ((cols.getD c #[]).getD r 0)) i) := by
  induction w generalizing cols st with
  | zero =>
    simp only [Builder.vtMergeCols3, Nat.pow_zero, Nat.one_mul]
    exact ⟨hwf, .refl st, hcol_sz 0 (by omega), fun i hi => hcol_lt 0 i (by omega) hi, fun _ _ _ => rfl⟩
  | succ w ih =>
    let half := 2 ^ w; let len := half * (3 * 2 ^ m)
    have hpow : 2 ^ (w + 1) = 2 * half := by dsimp [half]; rw [Nat.pow_succ]; omega
    have htot : 2 ^ (w + 1) * (3 * 2 ^ m) = 2 * len := by rw [hpow, Nat.mul_assoc]
    unfold Builder.vtMergeCols3; dsimp only
    let leftCols  := (Array.range half).map fun c => cols.getD c #[]
    let rightCols := (Array.range half).map fun c => cols.getD (half + c) #[]
    have h1 := ih leftCols (by simp [leftCols, half]) (fun c hc => by rw [getD_map_range half _ #[] c hc]; exact hcol_sz c (by omega))
      st hwf (fun c i hc hi => by rw [getD_map_range half _ #[] c hc]; exact hcol_lt c i (by omega) hi)
    generalize Builder.vtMergeCols3 m revHi w leftCols st = r1 at h1 ⊢
    rcases r1 with ⟨L, st1⟩; dsimp only at h1 ⊢; rcases h1 with ⟨hwf1, hext1, hszL, hltL, hevL⟩
    have h2 := ih rightCols (by simp [rightCols, half]) (fun c hc => by rw [getD_map_range half _ #[] c hc]; exact hcol_sz (half + c) (by omega))
      st1 hwf1 (fun c i hc hi => by rw [getD_map_range half _ #[] c hc]; exact Nat.lt_of_lt_of_le (hcol_lt (half + c) i (by omega) hi) hext1.2.1)
    generalize Builder.vtMergeCols3 m revHi w rightCols st1 = r2 at h2 ⊢
    rcases r2 with ⟨R, st2⟩; dsimp only at h2 ⊢; rcases h2 with ⟨hwf2, hext2, hszR, hltR, hevR⟩
    have hp := vtPairRevLoop_spec len L R st2 hwf2 (fun i hi => Nat.lt_of_lt_of_le (hltL i hi) hext2.2.1) hltR len (Nat.le_refl len)
    generalize vtPairRevLoop len L R len #[] #[] st2 = rp at hp ⊢
    rcases rp with ⟨lo0, hi0, st3⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf3, hext3, hszLo0, hszHi0, hlt3, hev3⟩
    have hbcL := Builder.bitonicClean3_spec m w lo0 hszLo0 st3 hwf3 fun i hi => (hlt3 i hi).1
    generalize Builder.bitonicClean3 m w lo0 st3 = rL at hbcL ⊢
    rcases rL with ⟨lo1, st4⟩; dsimp only at hbcL ⊢; rcases hbcL with ⟨hwf4, hext4, hszLo1, hltLo1, hevLo1⟩
    let hiIn := if revHi then hi0.reverse else hi0
    have hhi_sz : hiIn.size = 2 ^ w * (3 * 2 ^ m) := by cases revHi <;> simp [hiIn, hszHi0, len, half]
    have hhi_lt : ∀ i, i < 2 ^ w * (3 * 2 ^ m) → hiIn.getD i 0 < st4.size := fun i hi => by
      cases revHi
      · exact Nat.lt_of_lt_of_le (hlt3 i hi).2 hext4.2.1
      · simp only [hiIn, ↓reduceIte]; rw [getD_reverse hi0 i (by dsimp [len, half] at *; omega), hszHi0]
        exact Nat.lt_of_lt_of_le (hlt3 (len - 1 - i) (by dsimp [len, half] at *; omega)).2 hext4.2.1
    have hbcH := Builder.bitonicClean3_spec m w hiIn hhi_sz st4 hwf4 hhi_lt
    generalize Builder.bitonicClean3 m w hiIn st4 = rH at hbcH ⊢
    rcases rH with ⟨hi1, st5⟩; dsimp only at hbcH ⊢; rcases hbcH with ⟨hwf5, hext5, hszHi1, hltHi1, hevHi1⟩
    change lo1.size = len at hszLo1; change hi1.size = len at hszHi1
    refine ⟨hwf5, (((hext1.trans hext2).trans hext3).trans hext4).trans hext5, by simp [hszLo1, hszHi1, htot]; omega, fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases h1 : i < len
      · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltLo1 i h1) hext5.2.1
      · rw [getD_append_ge _ _ i (by omega) (by rw [hszLo1, hszHi1]; omega), hszLo1]; exact hltHi1 (i - len) (by dsimp [len, half] at *; omega)
    · have hL_ev : ∀ j, j < len → st2.evalW v (L.getD j 0) =
          VpmSort.vtMergeCols3 m revHi w (fun c r => st.evalW v ((cols.getD c #[]).getD r 0)) j := fun j hj => by
        rw [hext2.2.2 v _ (hltL j hj), hevL v j hj]; exact vtMergeCols3_congr m w revHi _ _ (fun c r hc _ => by rw [getD_map_range half _ #[] c hc]) j hj
      have hR_ev : ∀ j, j < len → st2.evalW v (R.getD j 0) =
          VpmSort.vtMergeCols3 m revHi w (fun c r => st.evalW v ((cols.getD (half + c) #[]).getD r 0)) j := fun j hj => by
        rw [hevR v j hj]; exact vtMergeCols3_congr m w revHi _ _ (fun c r hc hr => by
          rw [getD_map_range half _ #[] c hc, hext1.2.2 v _ (hcol_lt (half + c) r (by omega) hr)]) j hj
      unfold VpmSort.vtMergeCols3
      by_cases h1 : i < len
      · simp only [show i < 2 ^ w * (3 * 2 ^ m) from h1, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), hext5.2.2 v _ (hltLo1 i h1), hevLo1 v i h1]
        exact bitonicClean3_congr m w _ _ (fun j hj => by rw [(hev3 v j hj).1, hL_ev j hj, hR_ev (len - 1 - j) (by omega)]; rfl) i h1
      · simp only [show ¬(i < 2 ^ w * (3 * 2 ^ m)) from h1, ↓reduceIte]
        have hil : i - len < 2 ^ w * (3 * 2 ^ m) := by dsimp [len, half] at *; omega
        rw [getD_append_ge _ _ i (by omega) (by rw [hszLo1, hszHi1]; omega), hszLo1, hevHi1 v (i - len) hil]
        cases revHi
        · simp only [hiIn, Bool.false_eq_true, ↓reduceIte]
          exact bitonicClean3_congr m w _ _ (fun j hj => by
            rw [hext4.2.2 v _ (hlt3 j hj).2, (hev3 v j hj).2, hL_ev j hj, hR_ev (len - 1 - j) (by omega)]; rfl) (i - len) hil
        · simp only [hiIn, ↓reduceIte]
          exact bitonicClean3_congr m w _ _ (fun j hj => by
            have hj' : j < len := hj
            rw [getD_reverse hi0 j (by omega), hszHi0, hext4.2.2 v _ (hlt3 (len - 1 - j) (by omega)).2,
                (hev3 v (len - 1 - j) (by omega)).2, show len - 1 - (len - 1 - j) = j by omega,
                hL_ev (len - 1 - j) (by omega), hR_ev j hj', Bool.or_comm]; rfl) (i - len) hil

attribute [irreducible] Builder.vtMergeCols3

def Builder.applyVm4_3 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (out, st') := Builder.applyNet vm4_3_net ws st
  ((Array.range 12).map fun i => out.getD (vm4_3_perm.getD i i) 0, st')

theorem Builder.applyVm4_3_spec (ws : Array Nat) (hws_sz : ws.size = 12) (st : Builder) (hwf : st.wf)
    (hws_lt : ∀ i, i < 12 → ws.getD i 0 < st.size) :
    let (out, st') := Builder.applyVm4_3 ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 12 ∧ (∀ i, i < 12 → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 12 → st'.evalW v (out.getD i 0) = VpmSort.applyVm4_3 (fun j => st.evalW v (ws.getD j 0)) i) := by
  have hap := Builder.applyNet_spec vm4_3_net 12 vm4_3_net_bounds vm4_3_net_ne ws hws_sz st hwf hws_lt
  unfold Builder.applyVm4_3; generalize Builder.applyNet vm4_3_net ws st = rap at hap ⊢
  rcases rap with ⟨out, st'⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf', hext', hsz', hlt', hev'⟩
  refine ⟨hwf', hext', by simp, fun i hi => ?_, fun v i hi => ?_⟩
  · rw [getD_map_range 12 _ 0 i hi]; exact hlt' _ (vm4_3_perm_lt i hi)
  · rw [getD_map_range 12 _ 0 i hi, hev' v _ (vm4_3_perm_lt i hi)]; rfl

def vsort48Stage1 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (q0, st1) := Builder.applyNet vs12_net (ws.extract 0 12) st
  let (q1, st2) := Builder.applyNet vs12_net (ws.extract 12 24) st1
  let (q2, st3) := Builder.applyNet vs12_net (ws.extract 24 36) st2
  let (q3, st4) := Builder.applyNet vs12_net (ws.extract 36 48) st3
  (q0 ++ q1 ++ q2 ++ q3, st4)

private theorem vsort48Stage1_spec (ws : Array Nat) (hws_sz : ws.size = 48) (st : Builder) (hwf : st.wf)
    (hws_lt : ∀ i, i < 48 → ws.getD i 0 < st.size) :
    let (qAll, st4) := vsort48Stage1 ws st
    st4.wf ∧ st.Extends st4 ∧ qAll.size = 48 ∧ (∀ u, u < 48 → qAll.getD u 0 < st4.size) ∧
    (∀ v k t, k < 12 → t < 4 →
      st4.evalW v (qAll.getD (4 * k + t) 0) = applyCEs vs12_net (fun i => st.evalW v (ws.getD (12 * (k / 3) + i) 0)) (4 * (k % 3) + t)) := by
  unfold vsort48Stage1
  have hq0 := Builder.applyNet_spec vs12_net 12 vs12_net_bounds vs12_net_ne (ws.extract 0 12) (by simp [Array.size_extract, hws_sz]) st hwf
    (fun i hi => by rw [getD_extract ws 0 12 i (by omega) (by omega), Nat.zero_add]; exact hws_lt i (by omega))
  generalize Builder.applyNet vs12_net (ws.extract 0 12) st = r0 at hq0 ⊢
  rcases r0 with ⟨q0, st1⟩; dsimp only at hq0 ⊢; rcases hq0 with ⟨hwf1, hext1, hsz0, hlt0, hev0⟩
  have hq1 := Builder.applyNet_spec vs12_net 12 vs12_net_bounds vs12_net_ne (ws.extract 12 24) (by simp [Array.size_extract, hws_sz]) st1 hwf1
    (fun i hi => by rw [getD_extract ws 12 24 i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hws_lt (12 + i) (by omega)) hext1.2.1)
  generalize Builder.applyNet vs12_net (ws.extract 12 24) st1 = r1 at hq1 ⊢
  rcases r1 with ⟨q1, st2⟩; dsimp only at hq1 ⊢; rcases hq1 with ⟨hwf2, hext2, hsz1, hlt1, hev1⟩
  have hq2 := Builder.applyNet_spec vs12_net 12 vs12_net_bounds vs12_net_ne (ws.extract 24 36) (by simp [Array.size_extract, hws_sz]) st2 hwf2
    (fun i hi => by rw [getD_extract ws 24 36 i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hws_lt (24 + i) (by omega)) (hext1.trans hext2).2.1)
  generalize Builder.applyNet vs12_net (ws.extract 24 36) st2 = r2 at hq2 ⊢
  rcases r2 with ⟨q2, st3⟩; dsimp only at hq2 ⊢; rcases hq2 with ⟨hwf3, hext3, hsz2, hlt2, hev2⟩
  have hq3 := Builder.applyNet_spec vs12_net 12 vs12_net_bounds vs12_net_ne (ws.extract 36 48) (by simp [Array.size_extract, hws_sz]) st3 hwf3
    (fun i hi => by rw [getD_extract ws 36 48 i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hws_lt (36 + i) (by omega)) ((hext1.trans hext2).trans hext3).2.1)
  generalize Builder.applyNet vs12_net (ws.extract 36 48) st3 = r3 at hq3 ⊢
  rcases r3 with ⟨q3, st4⟩; dsimp only at hq3 ⊢; rcases hq3 with ⟨hwf4, hext4, hsz3, hlt3, hev3⟩
  refine ⟨hwf4, ((hext1.trans hext2).trans hext3).trans hext4, by simp [hsz0, hsz1, hsz2, hsz3], fun u hu => ?_, fun v k t hk ht => ?_⟩
  · by_cases h1 : u < 12
    · rw [getD_append_lt _ _ u (by simp [hsz0, hsz1, hsz2]; omega), getD_append_lt _ _ u (by simp [hsz0, hsz1]; omega), getD_append_lt _ _ u (by omega)]
      exact Nat.lt_of_lt_of_le (hlt0 u h1) ((hext2.trans hext3).trans hext4).2.1
    · by_cases h2 : u < 24
      · rw [getD_append_lt _ _ u (by simp [hsz0, hsz1, hsz2]; omega), getD_append_lt _ _ u (by simp [hsz0, hsz1]; omega), getD_append_ge _ _ u (by omega) (by omega), hsz0]
        exact Nat.lt_of_lt_of_le (hlt1 (u - 12) (by omega)) (hext3.trans hext4).2.1
      · by_cases h3 : u < 36
        · rw [getD_append_lt _ _ u (by simp [hsz0, hsz1, hsz2]; omega), getD_append_ge _ _ u (by simp [hsz0, hsz1]; omega) (by simp [hsz0, hsz1, hsz2]; omega)]
          simp only [Array.size_append, hsz0, hsz1]; exact Nat.lt_of_lt_of_le (hlt2 (u - 24) (by omega)) hext4.2.1
        · rw [getD_append_ge _ _ u (by simp [hsz0, hsz1, hsz2]; omega) (by simp [hsz0, hsz1, hsz2, hsz3]; omega)]
          simp only [Array.size_append, hsz0, hsz1, hsz2]; exact hlt3 (u - 36) (by omega)
  · have hdiv : k / 3 = 0 ∨ k / 3 = 1 ∨ k / 3 = 2 ∨ k / 3 = 3 := by omega
    rcases hdiv with hd | hd | hd | hd
    · rw [getD_append_lt _ _ _ (by simp [hsz0, hsz1, hsz2]; omega), getD_append_lt _ _ _ (by simp [hsz0, hsz1]; omega),
          getD_append_lt _ _ _ (by omega), ((hext2.trans hext3).trans hext4).2.2 v _ (hlt0 _ (by omega)),
          show 4 * k + t = 4 * (k % 3) + t by omega, hev0 v _ (by omega)]
      refine applyCEs_congr 12 vs12_net _ _ vs12_net_bounds (fun j hj => by rw [getD_extract ws 0 12 j hj (by omega), hd, Nat.mul_zero, Nat.zero_add]) _ (by omega)
    · rw [getD_append_lt _ _ _ (by simp [hsz0, hsz1, hsz2]; omega), getD_append_lt _ _ _ (by simp [hsz0, hsz1]; omega),
          getD_append_ge _ _ _ (by omega) (by omega), hsz0, (hext3.trans hext4).2.2 v _ (hlt1 _ (by omega)),
          show 4 * k + t - 12 = 4 * (k % 3) + t by omega, hev1 v _ (by omega)]
      refine applyCEs_congr 12 vs12_net _ _ vs12_net_bounds (fun j hj => by rw [getD_extract ws 12 24 j hj (by omega), hd, hext1.2.2 v _ (hws_lt (12 + j) (by omega))]) _ (by omega)
    · rw [getD_append_lt _ _ _ (by simp [hsz0, hsz1, hsz2]; omega), getD_append_ge _ _ _ (by simp [hsz0, hsz1]; omega) (by simp [hsz0, hsz1, hsz2]; omega)]
      simp only [Array.size_append, hsz0, hsz1]
      rw [hext4.2.2 v _ (hlt2 _ (by omega)), show 4 * k + t - 24 = 4 * (k % 3) + t by omega, hev2 v _ (by omega)]
      refine applyCEs_congr 12 vs12_net _ _ vs12_net_bounds (fun j hj => by rw [getD_extract ws 24 36 j hj (by omega), hd, (hext1.trans hext2).2.2 v _ (hws_lt (24 + j) (by omega))]) _ (by omega)
    · rw [getD_append_ge _ _ _ (by simp [hsz0, hsz1, hsz2]; omega) (by simp [hsz0, hsz1, hsz2, hsz3]; omega)]
      simp only [Array.size_append, hsz0, hsz1, hsz2]
      rw [show 4 * k + t - 36 = 4 * (k % 3) + t by omega, hev3 v _ (by omega)]
      refine applyCEs_congr 12 vs12_net _ _ vs12_net_bounds (fun j hj => by rw [getD_extract ws 36 48 j hj (by omega), hd, ((hext1.trans hext2).trans hext3).2.2 v _ (hws_lt (36 + j) (by omega))]) _ (by omega)

def Builder.vsort48 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (qAll, st4) := vsort48Stage1 ws st
  let gather (t : Nat) : Array Nat := (Array.range 12).map fun k => qAll.getD (4 * k + t) 0
  let (m0, st5) := Builder.applyVm4_3 (gather 0) st4; let (m1, st6) := Builder.applyVm4_3 (gather 1) st5
  let (m2, st7) := Builder.applyVm4_3 (gather 2) st6; let (m3, st8) := Builder.applyVm4_3 (gather 3) st7
  let merged := (Array.range 48).map fun w =>
    match w % 4 with | 0 => m0.getD (w / 4) 0 | 1 => m1.getD (w / 4) 0 | 2 => m2.getD (w / 4) 0 | _ => m3.getD (w / 4) 0
  Builder.applyNet (instantiate 4 12 f4_4_d4) merged st8

theorem Builder.vsort48_spec (ws : Array Nat) (hws_sz : ws.size = 48) (st : Builder) (hwf : st.wf)
    (hws_lt : ∀ i, i < 48 → ws.getD i 0 < st.size) :
    let (out, st') := Builder.vsort48 ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 48 ∧ (∀ i, i < 48 → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 48 → st'.evalW v (out.getD i 0) = VpmSort.vsort48 (fun j => st.evalW v (ws.getD j 0)) i) := by
  unfold Builder.vsort48
  have hs1 := vsort48Stage1_spec ws hws_sz st hwf hws_lt
  generalize vsort48Stage1 ws st = rs1 at hs1 ⊢
  rcases rs1 with ⟨qAll, st4⟩; dsimp only at hs1 ⊢; rcases hs1 with ⟨hwf4, hext4, _, hqAll_lt, hqAll_ev⟩
  let gather (t : Nat) : Array Nat := (Array.range 12).map fun k => qAll.getD (4 * k + t) 0
  have hm0 := Builder.applyVm4_3_spec (gather 0) (by simp [gather]) st4 hwf4 (fun k hk => by rw [getD_map_range 12 _ 0 k hk]; exact hqAll_lt _ (by omega))
  generalize Builder.applyVm4_3 (gather 0) st4 = rm0 at hm0 ⊢
  rcases rm0 with ⟨m0, st5⟩; dsimp only at hm0 ⊢; rcases hm0 with ⟨hwf5, hext5, hszm0, hltm0, hevm0⟩
  have hm1 := Builder.applyVm4_3_spec (gather 1) (by simp [gather]) st5 hwf5 (fun k hk => by rw [getD_map_range 12 _ 0 k hk]; exact Nat.lt_of_lt_of_le (hqAll_lt _ (by omega)) hext5.2.1)
  generalize Builder.applyVm4_3 (gather 1) st5 = rm1 at hm1 ⊢
  rcases rm1 with ⟨m1, st6⟩; dsimp only at hm1 ⊢; rcases hm1 with ⟨hwf6, hext6, hszm1, hltm1, hevm1⟩
  have hm2 := Builder.applyVm4_3_spec (gather 2) (by simp [gather]) st6 hwf6 (fun k hk => by rw [getD_map_range 12 _ 0 k hk]; exact Nat.lt_of_lt_of_le (hqAll_lt _ (by omega)) (hext5.trans hext6).2.1)
  generalize Builder.applyVm4_3 (gather 2) st6 = rm2 at hm2 ⊢
  rcases rm2 with ⟨m2, st7⟩; dsimp only at hm2 ⊢; rcases hm2 with ⟨hwf7, hext7, hszm2, hltm2, hevm2⟩
  have hm3 := Builder.applyVm4_3_spec (gather 3) (by simp [gather]) st7 hwf7 (fun k hk => by rw [getD_map_range 12 _ 0 k hk]; exact Nat.lt_of_lt_of_le (hqAll_lt _ (by omega)) ((hext5.trans hext6).trans hext7).2.1)
  generalize Builder.applyVm4_3 (gather 3) st7 = rm3 at hm3 ⊢
  rcases rm3 with ⟨m3, st8⟩; dsimp only at hm3 ⊢; rcases hm3 with ⟨hwf8, hext8, hszm3, hltm3, hevm3⟩
  let merged := (Array.range 48).map fun w =>
    match w % 4 with | 0 => m0.getD (w / 4) 0 | 1 => m1.getD (w / 4) 0 | 2 => m2.getD (w / 4) 0 | _ => m3.getD (w / 4) 0
  have hfin_b : ∀ p ∈ instantiate 4 12 f4_4_d4, p.1 < 48 ∧ p.2 < 48 := by decide
  have hfin_ne : ∀ p ∈ instantiate 4 12 f4_4_d4, p.1 ≠ p.2 := by decide
  have hfin := Builder.applyNet_spec (instantiate 4 12 f4_4_d4) 48 hfin_b hfin_ne merged (by simp [merged]) st8 hwf8 fun w hw => by
    rw [getD_map_range 48 _ 0 w hw]
    have hrm : w % 4 = 0 ∨ w % 4 = 1 ∨ w % 4 = 2 ∨ w % 4 = 3 := by omega
    rcases hrm with h | h | h | h <;> simp only [h]
    · exact Nat.lt_of_lt_of_le (hltm0 _ (by omega)) ((hext6.trans hext7).trans hext8).2.1
    · exact Nat.lt_of_lt_of_le (hltm1 _ (by omega)) (hext7.trans hext8).2.1
    · exact Nat.lt_of_lt_of_le (hltm2 _ (by omega)) hext8.2.1
    · exact hltm3 _ (by omega)
  generalize Builder.applyNet (instantiate 4 12 f4_4_d4) merged st8 = rfin at hfin ⊢
  rcases rfin with ⟨out, st9⟩; dsimp only at hfin ⊢; rcases hfin with ⟨hwf9, hext9, hsz9, hlt9, hev9⟩
  refine ⟨hwf9, (hext4.trans (((hext5.trans hext6).trans hext7).trans hext8)).trans hext9, hsz9, hlt9, fun v i hi => ?_⟩
  rw [hev9 v i hi]; unfold VpmSort.vsort48 applyPNet
  refine applyCEs_congr 48 (instantiate 4 12 f4_4_d4) _ _ hfin_b (fun u hu => ?_) i hi
  rw [getD_map_range 48 _ 0 u hu]
  have hrm : u % 4 = 0 ∨ u % 4 = 1 ∨ u % 4 = 2 ∨ u % 4 = 3 := by omega
  rcases hrm with h | h | h | h <;> simp only [h]
  · rw [((hext6.trans hext7).trans hext8).2.2 v _ (hltm0 _ (by omega)), hevm0 v _ (by omega)]
    unfold VpmSort.applyVm4_3; refine applyCEs_congr 12 vm4_3_net _ _ vm4_3_net_bounds (fun k hk => by
      rw [getD_map_range 12 _ 0 k hk, hqAll_ev v k 0 hk (by omega)]) _ (vm4_3_perm_lt _ (by omega))
  · rw [(hext7.trans hext8).2.2 v _ (hltm1 _ (by omega)), hevm1 v _ (by omega)]
    unfold VpmSort.applyVm4_3; refine applyCEs_congr 12 vm4_3_net _ _ vm4_3_net_bounds (fun k hk => by
      rw [getD_map_range 12 _ 0 k hk, hext5.2.2 v _ (hqAll_lt _ (by omega)), hqAll_ev v k 1 hk (by omega)]) _ (vm4_3_perm_lt _ (by omega))
  · rw [hext8.2.2 v _ (hltm2 _ (by omega)), hevm2 v _ (by omega)]
    unfold VpmSort.applyVm4_3; refine applyCEs_congr 12 vm4_3_net _ _ vm4_3_net_bounds (fun k hk => by
      rw [getD_map_range 12 _ 0 k hk, (hext5.trans hext6).2.2 v _ (hqAll_lt _ (by omega)), hqAll_ev v k 2 hk (by omega)]) _ (vm4_3_perm_lt _ (by omega))
  · rw [hevm3 v _ (by omega)]
    unfold VpmSort.applyVm4_3; refine applyCEs_congr 12 vm4_3_net _ _ vm4_3_net_bounds (fun k hk => by
      rw [getD_map_range 12 _ 0 k hk, ((hext5.trans hext6).trans hext7).2.2 v _ (hqAll_lt _ (by omega)), hqAll_ev v k 3 hk (by omega)]) _ (vm4_3_perm_lt _ (by omega))

def Builder.vsort96 (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  let (L, st1) := Builder.vsort48 (ws.extract 0 48) st
  let (R, st2) := Builder.vsort48 (ws.extract 48 96) st1
  Builder.clean3xPow2 5 (L.reverse ++ R) st2

theorem Builder.vsort96_spec (ws : Array Nat) (hws_sz : ws.size = 96) (st : Builder) (hwf : st.wf)
    (hws_lt : ∀ i, i < 96 → ws.getD i 0 < st.size) :
    let (out, st') := Builder.vsort96 ws st
    st'.wf ∧ st.Extends st' ∧ out.size = 96 ∧ (∀ i, i < 96 → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 96 → st'.evalW v (out.getD i 0) = sorted01 96 (countOnes 96 (fun j => st.evalW v (ws.getD j 0))) i) := by
  unfold Builder.vsort96
  have hL := Builder.vsort48_spec (ws.extract 0 48) (by simp [Array.size_extract, hws_sz]) st hwf
    (fun i hi => by rw [getD_extract ws 0 48 i (by omega) (by omega), Nat.zero_add]; exact hws_lt i (by omega))
  generalize Builder.vsort48 (ws.extract 0 48) st = rL at hL ⊢
  rcases rL with ⟨L, st1⟩; dsimp only at hL ⊢; rcases hL with ⟨hwf1, hext1, hszL, hltL, hevL⟩
  have hR := Builder.vsort48_spec (ws.extract 48 96) (by simp [Array.size_extract, hws_sz]) st1 hwf1
    (fun i hi => by rw [getD_extract ws 48 96 i (by omega) (by omega)]; exact Nat.lt_of_lt_of_le (hws_lt (48 + i) (by omega)) hext1.2.1)
  generalize Builder.vsort48 (ws.extract 48 96) st1 = rR at hR ⊢
  rcases rR with ⟨R, st2⟩; dsimp only at hR ⊢; rcases hR with ⟨hwf2, hext2, hszR, hltR, hevR⟩
  have hcl := Builder.clean3xPow2_spec 5 (L.reverse ++ R) (by simp [hszL, hszR]) st2 hwf2 fun i hi => by
    by_cases h1 : i < 48
    · rw [getD_append_lt _ _ i (by simp [hszL]; omega), getD_reverse L i (by omega)]
      exact Nat.lt_of_lt_of_le (hltL _ (by omega)) hext2.2.1
    · rw [getD_append_ge _ _ i (by simp [hszL]; omega) (by simp [hszL, hszR]; omega), Array.size_reverse, hszL]
      exact hltR (i - 48) (by omega)
  generalize Builder.clean3xPow2 5 (L.reverse ++ R) st2 = rcl at hcl ⊢
  rcases rcl with ⟨out, st3⟩; dsimp only at hcl ⊢; rcases hcl with ⟨hwf3, hext3, hsz3, hlt3, hev3⟩
  refine ⟨hwf3, (hext1.trans hext2).trans hext3, hsz3, hlt3, fun v i hi => ?_⟩
  rw [hev3 v i hi]
  have h96 := (vsort96_sorts (fun j => st.evalW v (ws.getD j 0))).2 i hi
  have hcz := countOnes_plus_countZeros 96 (fun j => st.evalW v (ws.getD j 0))
  have hs01 : sorted01 96 (countOnes 96 (fun j => st.evalW v (ws.getD j 0))) i =
      decide (countZeros1D 96 (fun j => st.evalW v (ws.getD j 0)) ≤ i) := by
    unfold sorted01; exact decide_eq_decide.mpr (by omega)
  rw [hs01, ← h96]; unfold VpmSort.vsort96
  refine clean3xPow2_congr 5 _ _ (fun j hj => ?_) i hi
  by_cases h1 : j < 48
  · simp only [h1, ↓reduceIte]
    rw [getD_append_lt _ _ j (by simp [hszL]; omega), getD_reverse L j (by omega), hszL,
        hext2.2.2 v _ (hltL (47 - j) (by omega)), hevL v (47 - j) (by omega)]
    have h1' := (vsort48_sorts (fun k => st.evalW v ((ws.extract 0 48).getD k 0))).2 (47 - j) (by omega)
    have h2' := (vsort48_sorts (fun k => st.evalW v (ws.getD k 0))).2 (47 - j) (by omega)
    have hcz' : countZeros1D 48 (fun k => st.evalW v ((ws.extract 0 48).getD k 0)) = countZeros1D 48 (fun k => st.evalW v (ws.getD k 0)) :=
      sumRange_congr fun k hk => by simp only [getD_extract ws 0 48 k hk (by omega), Nat.zero_add]
    rw [h1', h2', hcz']
  · simp only [h1, ↓reduceIte]
    rw [getD_append_ge _ _ j (by simp [hszL]; omega) (by simp [hszL, hszR]; omega), Array.size_reverse, hszL,
        hevR v (j - 48) (by omega)]
    have h1' := (vsort48_sorts (fun k => st1.evalW v ((ws.extract 48 96).getD k 0))).2 (j - 48) (by omega)
    have h2' := (vsort48_sorts (fun k => st.evalW v (ws.getD (48 + k) 0))).2 (j - 48) (by omega)
    have hcz' : countZeros1D 48 (fun k => st1.evalW v ((ws.extract 48 96).getD k 0)) = countZeros1D 48 (fun k => st.evalW v (ws.getD (48 + k) 0)) :=
      sumRange_congr fun k hk => by simp only [getD_extract ws 48 96 k hk (by omega), hext1.2.2 v _ (hws_lt (48 + k) (by omega))]
    rw [h1', h2', hcz']

attribute [irreducible] Builder.applyVm4_3 Builder.vsort48 Builder.vsort96

end BinaryVerif
