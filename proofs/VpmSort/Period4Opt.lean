module

public import PeriodicMerge
public import VpmSort.Merge
public import VpmSort.Period4OptCert
public import VpmSort.Period4Prof
public import VpmSort.Period4Sym

@[expose] public section

namespace VpmSort

open PeriodicMerge
open Period4OptCert

/-! ## Theorem 1: Eight Forward Period-4 Templates Are Optimal -/

private theorem checkChildren_at (idx rem pmask t0 : Nat) (ch : List Nat)
    (hok : checkChildren idx rem pmask t0 ch = true) (k : Nat) (hk : k < ch.length) :
    let e := ch[k]; let cid := Nat.shiftRight e 1; let isD := Nat.beq (Nat.land e 1) 1
    let (cr, cc, cdc) := BT.get (0, [], []) 10 metaBT cid
    cid < idx ∧ rem ≤ cr + 1 ∧ checkCover (BT.get BT.e 6 preBT (t0 + k)) pmask (if isD then cdc else cc) = true := by
  induction ch generalizing t0 k with
  | nil => simp at hk
  | cons e rest ih =>
    simp only [checkChildren, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at hok
    cases k with
    | zero => simp only [List.getElem_cons_zero, Nat.add_zero]; exact ⟨hok.1.1.1, hok.1.1.2, hok.1.2⟩
    | succ k' => simpa [show t0 + 1 + k' = t0 + (k' + 1) by omega] using ih (t0 + 1) hok.2 k' (by simpa using hk)

private theorem checkChunk_at (start : Nat) (xs : List (Nat × Option (List Nat)))
    (hok : checkChunk start xs = true) (j : Nat) (hj : j < xs.length) :
    let (rem, core, dcore) := BT.get (0, [], []) 10 metaBT (start + j)
    core ≠ [] ∧ (∀ p ∈ core, p < numProfs) ∧ dcore = core.map (BT.get 0 8 dualBT) ∧
      ((rem = 1 ∧ checkLeaf core = true) ∨
       (2 ≤ rem ∧ ∃ ch, ch.length = 42 ∧ checkChildren (start + j) rem (listToMask core) 0 ch = true)) := by
  induction xs generalizing start j with
  | nil => simp at hj
  | cons entry rest ih =>
    rcases entry with ⟨pmask, optCh⟩; simp only [checkChunk, Bool.and_eq_true] at hok
    cases j with
    | zero =>
      simp only [Nat.add_zero]
      rcases hmeta : BT.get (0, [], []) 10 metaBT start with ⟨rem, core, dcore⟩
      rw [hmeta] at hok
      have hne : core ≠ [] := by intro h; simp [h] at hok
      have hdl := checkDualList_sound core dcore hok.1.1.2
      refine ⟨hne, hdl.1, hdl.2, ?_⟩
      cases optCh with
      | none => simp only [Bool.and_eq_true, Nat.beq_eq] at hok; exact Or.inl hok.1.2
      | some ch => simp only [Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at hok
                   exact Or.inr ⟨hok.1.2.1.1.1, ch, hok.1.2.1.1.2, hok.1.2.1.2 ▸ hok.1.2.2⟩
    | succ j' => simpa [show start + 1 + j' = start + (j' + 1) by omega] using ih (start + 1) hok.2 j' (by simpa using hj)

private theorem node_valid (idx : Nat) (hidx : idx < numNodes) :
    let (rem, core, dcore) := BT.get (0, [], []) 10 metaBT idx
    core ≠ [] ∧ (∀ p ∈ core, p < numProfs) ∧ dcore = core.map (BT.get 0 8 dualBT) ∧
      ((rem = 1 ∧ checkLeaf core = true) ∨
       (2 ≤ rem ∧ ∃ ch, ch.length = 42 ∧ checkChildren idx rem (listToMask core) 0 ch = true)) := by
  unfold numNodes at hidx
  by_cases h0 : idx < 80; · simpa using checkChunk_at 0 chunk_0 chunk_0_ok idx (by rw [chunk_0_len]; omega)
  by_cases h1 : idx < 160; · simpa [show 80 + (idx - 80) = idx by omega] using checkChunk_at 80 chunk_1 chunk_1_ok (idx - 80) (by rw [chunk_1_len]; omega)
  by_cases h2 : idx < 240; · simpa [show 160 + (idx - 160) = idx by omega] using checkChunk_at 160 chunk_2 chunk_2_ok (idx - 160) (by rw [chunk_2_len]; omega)
  by_cases h3 : idx < 320; · simpa [show 240 + (idx - 240) = idx by omega] using checkChunk_at 240 chunk_3 chunk_3_ok (idx - 240) (by rw [chunk_3_len]; omega)
  by_cases h4 : idx < 400; · simpa [show 320 + (idx - 320) = idx by omega] using checkChunk_at 320 chunk_4 chunk_4_ok (idx - 320) (by rw [chunk_4_len]; omega)
  by_cases h5 : idx < 480; · simpa [show 400 + (idx - 400) = idx by omega] using checkChunk_at 400 chunk_5 chunk_5_ok (idx - 400) (by rw [chunk_5_len]; omega)
  by_cases h6 : idx < 560; · simpa [show 480 + (idx - 480) = idx by omega] using checkChunk_at 480 chunk_6 chunk_6_ok (idx - 480) (by rw [chunk_6_len]; omega)
  by_cases h7 : idx < 640; · simpa [show 560 + (idx - 560) = idx by omega] using checkChunk_at 560 chunk_7 chunk_7_ok (idx - 560) (by rw [chunk_7_len]; omega)
  simpa [show 640 + (idx - 640) = idx by omega] using checkChunk_at 640 chunk_8 chunk_8_ok (idx - 640) (by rw [chunk_8_len]; omega)

private theorem anyUnsortedAfter_sound (u s : Nat) (core : List Nat) (h : anyUnsortedAfter u s core = true) :
    ∃ p ∈ core, isSorted4 (stepNorm4 u s (BT.get (0, 0, 0, 0) 8 profBT p)) = false := by
  induction core with
  | nil => simp [anyUnsortedAfter] at h
  | cons p ps ih =>
    simp only [anyUnsortedAfter, Bool.or_eq_true, Bool.not_eq_true'] at h
    rcases h with hp | hps; · exact ⟨p, List.mem_cons_self .., hp⟩
    rcases ih hps with ⟨q, hq, hqs⟩; exact ⟨q, List.mem_cons_of_mem _ hq, hqs⟩

private theorem child_unsortable (cid cr : Nat) (cc cdc : List Nat) (isD : Bool)
    (hcidBound : cid < numNodes) (hcmeta : BT.get (0, [], []) 10 metaBT cid = (cr, cc, cdc))
    (hih : Unsortable cr (cc.map (BT.get (0, 0, 0, 0) 8 profBT))) :
    (∀ q ∈ (if isD then cdc else cc), q < numProfs) ∧
      Unsortable cr ((if isD then cdc else cc).map (BT.get (0, 0, 0, 0) 8 profBT)) := by
  have hcval := node_valid cid hcidBound; rw [hcmeta] at hcval
  cases isD
  · exact ⟨hcval.2.1, hih⟩
  · refine ⟨fun q hq => ?_, ?_⟩
    · rw [hcval.2.2.1] at hq; rcases List.mem_map.mp hq with ⟨p, hp, rfl⟩
      exact (dualBT_spec p (hcval.2.1 p hp)).1
    · have hd := unsortable_dual (fun x hx => by
        rcases List.mem_map.mp hx with ⟨p, hp, rfl⟩; exact (prof_props p (hcval.2.1 p hp)).1) hih
      have hmap : cdc.map (BT.get (0, 0, 0, 0) 8 profBT) =
          (cc.map (BT.get (0, 0, 0, 0) 8 profBT)).map dualNorm4 := by
        rw [hcval.2.2.1, List.map_map, List.map_map]
        exact List.map_congr_left fun p hp => (dualBT_spec p (hcval.2.1 p hp)).2
      simpa [hmap] using hd

private theorem cert_node_unsortable (idx : Nat) (hidx : idx < numNodes) :
    let (rem, core, _) := BT.get (0, [], []) 10 metaBT idx
    Unsortable rem (core.map (BT.get (0, 0, 0, 0) 8 profBT)) := by
  induction idx using Nat.strongRecOn with
  | ind idx ih =>
    have hval := node_valid idx hidx
    rcases hmeta : BT.get (0, [], []) 10 metaBT idx with ⟨rem, core, dcore⟩
    rw [hmeta] at hval; rcases hval with ⟨hne, hcoreLt, hdcore, hkind⟩
    intro net hwf hlen
    induction net with
    | nil =>
      rcases List.exists_mem_of_ne_nil core hne with ⟨p, hp⟩
      exact ⟨BT.get (0, 0, 0, 0) 8 profBT p, List.mem_map.mpr ⟨p, hp, rfl⟩,
        by simp only [applyNetNorm, isSorted4_normShift4]; exact (prof_props p (hcoreLt p hp)).2⟩
    | cons gt rest ihNet =>
      have hgt := hwf gt (List.mem_cons_self ..); have hrestWf := fun g hg => hwf g (List.mem_cons_of_mem _ hg)
      by_cases hid : gt.u = (gt.u + gt.s) % 4 ∨ 16 ≤ gt.u + gt.s
      · rcases ihNet hrestWf (by simp at hlen; omega) with ⟨h, hm, hs⟩
        have hst : stepNorm4 gt.u gt.s h = normShift4 h := by
          unfold stepNorm4 stepRaw4; dsimp only
          rcases hid with heq | hge
          · simp [Nat.beq_eq.mpr heq]
          · simp [Nat.ble_eq.mpr (show 4 ≤ (gt.u + gt.s) / 4 by omega)]
        exact ⟨h, hm, by simp only [applyNetNorm, hst, applyNetNorm_shift rest hrestWf]; exact hs⟩
      · rcases active_template_index gt hgt (fun h => hid (Or.inl h)) (by omega) with ⟨t, ht, htpl⟩
        rcases hkind with ⟨rfl, hleaf⟩ | ⟨_, ch, hchLen, hchOk⟩
        · have hrest0 : rest = [] := by cases rest with | nil => rfl | cons _ _ => simp at hlen
          subst hrest0; have hlt := allNatUpTo_sound 42 _ hleaf t ht; rw [htpl] at hlt
          rcases anyUnsortedAfter_sound gt.u gt.s core hlt with ⟨p, hp, hps⟩
          exact ⟨BT.get (0, 0, 0, 0) 8 profBT p, List.mem_map.mpr ⟨p, hp, rfl⟩,
            by simp only [applyNetNorm, isSorted4_normShift4]; exact hps⟩
        · have hce := checkChildren_at idx rem (listToMask core) 0 ch hchOk t (by omega)
          simp only [Nat.zero_add] at hce
          let e := ch[t]'(by omega); let cid := Nat.shiftRight e 1; let isD := Nat.beq (Nat.land e 1) 1
          rcases hcmeta : BT.get (0, [], []) 10 metaBT cid with ⟨cr, cc, cdc⟩
          rw [hcmeta] at hce; rcases hce with ⟨hcidLt, hremLe, hcov⟩
          have hcidB : cid < numNodes := Nat.lt_trans hcidLt hidx
          have hih := ih cid hcidLt hcidB; rw [hcmeta] at hih
          have ⟨hneedLt, hneedUns⟩ := child_unsortable cid cr cc cdc isD hcidB hcmeta hih
          have hcovS := checkCover_sound t ht core (if isD then cdc else cc) hcoreLt hneedLt hcov
          rw [htpl] at hcovS
          rcases hneedUns rest hrestWf (by simp at hlen; omega) with ⟨hqProf, hqMem, hqUns⟩
          rcases List.mem_map.mp hqMem with ⟨q, hqIn, rfl⟩
          rcases hcovS q hqIn with ⟨p, hpIn, hpStep⟩
          exact ⟨BT.get (0, 0, 0, 0) 8 profBT p, List.mem_map.mpr ⟨p, hpIn, rfl⟩,
            by simp only [applyNetNorm]; rw [hpStep]; exact hqUns⟩

/-- Upper bound on profiles: the 8-template `f4_4_d4` sequence sorts all 35 reachable profiles. -/
theorem f4_4_d4_sorts_all_profiles :
    ∀ h ∈ reachableProfiles, isSorted4 (applyNetRaw f4_4_d4 h) = true :=
  List.all_eq_true.mp (by decide : reachableProfiles.all (fun h => isSorted4 (applyNetRaw f4_4_d4 h)) = true)

/-- **Theorem 1 (Lower Bound):** No sequence of `≤ 7` forward period-4 templates sorts all 35 reachable profiles. -/
theorem period4_cleanup_lower_bound (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed 4) (hlen : net.length ≤ 7) :
    ∃ h ∈ reachableProfiles, isSorted4 (applyNetRaw net h) = false := by
  have hroot := checkRoot_ok; unfold checkRoot at hroot
  have huns := cert_node_unsortable 688 (by decide)
  rcases hmeta : BT.get (0, [], []) 10 metaBT 688 with ⟨r, core, dcore⟩
  rw [hmeta] at hroot huns
  simp only [Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at hroot
  rcases hroot with ⟨⟨rfl, _⟩, hall⟩
  rcases huns net hwf hlen with ⟨h, hm, hs⟩
  rcases List.mem_map.mp hm with ⟨p, hp, rfl⟩
  have hreach := (hall p hp).2
  unfold isReachable4 at hreach; simp only [Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at hreach
  have hmem : BT.get (0, 0, 0, 0) 8 profBT p ∈ reachableProfiles :=
    (mem_reachableProfiles_iff _).mpr ⟨hreach.1.1.1, hreach.1.1.2, hreach.1.2, hreach.2⟩
  rw [applyNetNorm_eq_normShift_applyNetRaw net hwf _, isSorted4_normShift4] at hs
  exact ⟨_, hmem, hs⟩

/-- Corollary: no `ValidPeriodic 4 4` network has length `≤ 7`. -/
theorem period4_cleanup_not_valid_of_le_seven (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed 4) (hlen : net.length ≤ 7) : ¬ ValidPeriodic 4 4 net := by
  intro hvalid
  rcases period4_cleanup_lower_bound net hwf hlen with ⟨h, hmem, huns⟩
  have hr := (mem_reachableProfiles_iff h).mp hmem
  have hhb : Bounded4 h := ⟨hr.1, by omega, by omega, by omega⟩
  have hmono : IsMonotoneProfile 4 4 4 (getCol4 h) := by
    refine ⟨fun c1 c2 h12 hc2 => ?_, fun _ => by simp only [getCol4]; exact hr.1,
            fun _ => by simp only [getCol4]; omega⟩
    have hc1 : c1 = 0 ∨ c1 = 1 ∨ c1 = 2 ∨ c1 = 3 := by omega
    have hc2' : c2 = 0 ∨ c2 = 1 ∨ c2 = 2 ∨ c2 = 3 := by omega
    rcases hc1 with rfl | rfl | rfl | rfl <;> rcases hc2' with rfl | rfl | rfl | rfl <;>
      first | omega | (simp only [getCol4]; omega)
  have hv := hvalid 4 (getCol4 h) hmono
  have hsum : sumRange (getCol4 h) 4 = sum4 (applyNetRaw net h) := by
    rw [applyNetRaw_sum net hwf]; rcases h with ⟨a, b, c, d⟩; simp only [sumRange, getCol4, sum4]; omega
  rw [hsum] at hv
  have hsorted : IsSortedWithZeros 16 (sum4 (applyNetRaw net h)) (ProfileInit 4 (getCol4 (applyNetRaw net h))) :=
    ⟨hv.1, fun w hw => by rw [← applyPNet_eq_applyNetRaw net hwf h hhb w hw]; exact hv.2 w hw⟩
  have ht := (isSorted4_iff_isSortedWithZeros _ (applyNetRaw_bounded net hwf h hhb)).mpr hsorted
  rw [ht] at huns; cases huns

/-- **Theorem 1 (Optimality):** `f4_4_d4` has length 8, is a valid period-4 cleanup, and no shorter one exists. -/
theorem period4_cleanup_optimal :
    f4_4_d4.length = 8 ∧ ValidPeriodic 4 4 f4_4_d4 ∧
      (∀ net : List PGate, (∀ gt ∈ net, gt.WellFormed 4) → ValidPeriodic 4 4 net → 8 ≤ net.length) :=
  ⟨rfl, f4_4_d4_valid, fun net hwf hv => Classical.byContradiction fun hlt =>
    period4_cleanup_not_valid_of_le_seven net hwf (by omega) hv⟩

/-! ## Theorem 2: Retiming Optimality for `f4_4_d4` -/

private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by
  rcases r with ⟨v, h⟩
  match v with | 0 => exact Or.inl rfl | 1 => exact Or.inr (Or.inl rfl) | 2 => exact Or.inr (Or.inr (Or.inl rfl)) | 3 => exact Or.inr (Or.inr (Or.inr rfl))

private theorem fin8_cases (i : Fin 8) : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by
  rcases i with ⟨v, h⟩
  match v with
  | 0 => exact Or.inl rfl | 1 => exact Or.inr (Or.inl rfl) | 2 => exact Or.inr (Or.inr (Or.inl rfl))
  | 3 => exact Or.inr (Or.inr (Or.inr (Or.inl rfl))) | 4 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
  | 5 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))
  | 6 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
  | 7 => exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))

/-- Lower and upper wire offsets of template `i` in `f4_4_d4`. -/
def f4_4_d4_lo (i : Fin 8) : Int := (f4_4_d4[i.val]'(by have := i.isLt; exact this)).u
def f4_4_d4_hi (i : Fin 8) : Int := (f4_4_d4[i.val]'(by have := i.isLt; exact this)).u + (f4_4_d4[i.val]'(by have := i.isLt; exact this)).s

/-- Instance `k : Int` of template `i` touches wire `w : Int`. -/
def touchesWire (i : Fin 8) (k w : Int) : Prop := w = 4 * k + f4_4_d4_lo i ∨ w = 4 * k + f4_4_d4_hi i

/-- A retiming `l : Fin 8 → Int` is legal iff every shared wire preserves template execution order. -/
def IsLegalRetiming (l : Fin 8 → Int) : Prop :=
  ∀ i j : Fin 8, i.val < j.val → ∀ k1 k2 w : Int, touchesWire i k1 w → touchesWire j k2 w → k1 + l i ≤ k2 + l j

/-- Nonincreasing predicate on an integer list. -/
def Nonincreasing : List Int → Prop
  | [] | [_] => True
  | a :: b :: rest => b ≤ a ∧ Nonincreasing (b :: rest)

/-- Residue-grouped offset lists `x - 4 * l i` in template order for `f4_4_d4`. -/
def residueOffsets (l : Fin 8 → Int) (r : Fin 4) : List Int :=
  match r.val with
  | 0 => [8 - 4 * l 0, 4 - 4 * l 2, 4 - 4 * l 4, 4 - 4 * l 7]
  | 1 => [9 - 4 * l 1, 1 - 4 * l 2, 5 - 4 * l 5, 1 - 4 * l 6]
  | 2 => [2 - 4 * l 0, 6 - 4 * l 3, 2 - 4 * l 4, 2 - 4 * l 6]
  | _ => [3 - 4 * l 1, 3 - 4 * l 3, 3 - 4 * l 5, 3 - 4 * l 7]

private theorem f4_4_d4_lo_val (i : Fin 8) : f4_4_d4_lo i = match i.val with | 0 | 4 => 2 | 2 | 6 => 1 | _ => 3 := by
  rcases fin8_cases i with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

private theorem f4_4_d4_hi_val (i : Fin 8) : f4_4_d4_hi i = match i.val with | 0 => 8 | 1 => 9 | 3 => 6 | 5 => 5 | 6 => 2 | _ => 4 := by
  rcases fin8_cases i with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

/-- Legality is equivalent to every residue offset list being nonincreasing. -/
theorem isLegalRetiming_iff_nonincreasing (l : Fin 8 → Int) :
    IsLegalRetiming l ↔ ∀ r : Fin 4, Nonincreasing (residueOffsets l r) := by
  constructor
  · intro hl r
    rcases fin4_cases r with rfl | rfl | rfl | rfl
    · have a := hl 0 2 (by decide) 0 1 8 (Or.inr rfl) (Or.inr rfl)
      have b := hl 2 4 (by decide) 0 0 4 (Or.inr rfl) (Or.inr rfl)
      have c := hl 4 7 (by decide) 0 0 4 (Or.inr rfl) (Or.inr rfl)
      simp [residueOffsets, Nonincreasing]; omega
    · have a := hl 1 2 (by decide) 0 2 9 (Or.inr rfl) (Or.inl rfl)
      have b := hl 2 5 (by decide) 1 0 5 (Or.inl rfl) (Or.inr rfl)
      have c := hl 5 6 (by decide) 0 1 5 (Or.inr rfl) (Or.inl rfl)
      simp [residueOffsets, Nonincreasing]; omega
    · have a := hl 0 3 (by decide) 1 0 6 (Or.inl rfl) (Or.inr rfl)
      have b := hl 3 4 (by decide) 0 1 6 (Or.inr rfl) (Or.inl rfl)
      have c := hl 4 6 (by decide) 0 0 2 (Or.inl rfl) (Or.inr rfl)
      simp [residueOffsets, Nonincreasing]; omega
    · have a := hl 1 3 (by decide) 0 0 3 (Or.inl rfl) (Or.inl rfl)
      have b := hl 3 5 (by decide) 0 0 3 (Or.inl rfl) (Or.inl rfl)
      have c := hl 5 7 (by decide) 0 0 3 (Or.inl rfl) (Or.inl rfl)
      simp [residueOffsets, Nonincreasing]; omega
  · intro hn i j hij k1 k2 w h1 h2
    have h0 := hn 0; have h1' := hn 1; have h2' := hn 2; have h3 := hn 3
    simp [residueOffsets, Nonincreasing] at h0 h1' h2' h3
    simp only [touchesWire, f4_4_d4_lo_val, f4_4_d4_hi_val] at h1 h2
    have hfv : (3 : Fin 8).val = 3 ∧ (4 : Fin 8).val = 4 ∧ (5 : Fin 8).val = 5 ∧ (6 : Fin 8).val = 6 ∧ (7 : Fin 8).val = 7 :=
      ⟨rfl, rfl, rfl, rfl, rfl⟩
    rcases fin8_cases i with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      rcases fin8_cases j with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      first | (exfalso; revert hij; decide) | (simp [hfv] at h1 h2; rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2 <;> omega)

/-- Number of inter-iteration boundaries straddled by each wire of residue `r`. -/
def residueCarry (l : Fin 8 → Int) (r : Fin 4) : Int :=
  match r.val with
  | 0 => ((8 - 4 * l 0) - (4 - 4 * l 7)) / 4
  | 1 => ((9 - 4 * l 1) - (1 - 4 * l 6)) / 4
  | 2 => ((2 - 4 * l 0) - (2 - 4 * l 6)) / 4
  | _ => ((3 - 4 * l 1) - (3 - 4 * l 7)) / 4

/-- Steady-state carried-vector count across all four residues. -/
def carryCount (l : Fin 8 → Int) : Int :=
  residueCarry l 0 + residueCarry l 1 + residueCarry l 2 + residueCarry l 3

/-- Exact closed form: `C(l) = 3 + 2(l_6 - l_0) + 2(l_7 - l_1)`. -/
theorem carryCount_formula (l : Fin 8 → Int) :
    carryCount l = 3 + 2 * (l 6 - l 0) + 2 * (l 7 - l 1) := by
  simp [carryCount, residueCarry]; omega

/-- **Theorem 2 (Lower Bound):** Every legal retiming carries at least 3 vectors across iterations. -/
theorem carryCount_ge_three (l : Fin 8 → Int) (hl : IsLegalRetiming l) : 3 ≤ carryCount l := by
  have hn := (isLegalRetiming_iff_nonincreasing l).mp hl
  have h2 := hn 2; have h3 := hn 3
  simp [residueOffsets, Nonincreasing] at h2 h3
  rw [carryCount_formula]; omega

/-- The two canonical optimal retimings `(0, 1, 0, 1, 0, 1, 0, 1)` and `(0, 1, -1, 1, 0, 1, 0, 1)`. -/
def optLag0 (i : Fin 8) : Int := if i.val % 2 = 0 then 0 else 1
def optLagNeg1 (i : Fin 8) : Int := if i.val = 2 then -1 else if i.val % 2 = 0 then 0 else 1

/-- **Theorem 2 (Exact Equality Characterization):** `C(l) = 3` iff `l` is a translation of `optLag0` or `optLagNeg1`. -/
theorem carryCount_eq_three_iff (l : Fin 8 → Int) (hl : IsLegalRetiming l) :
    carryCount l = 3 ↔ ∃ c : Int, (∀ i : Fin 8, l i = c + optLag0 i) ∨ (∀ i : Fin 8, l i = c + optLagNeg1 i) := by
  constructor
  · intro heq
    have hn := (isLegalRetiming_iff_nonincreasing l).mp hl
    have h0 := hn 0; have h1 := hn 1; have h2 := hn 2; have h3 := hn 3
    simp [residueOffsets, Nonincreasing] at h0 h1 h2 h3
    rw [carryCount_formula] at heq; refine ⟨l 0, ?_⟩
    by_cases h2e : l 2 = l 0
    · left; intro i; rcases fin8_cases i with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (simp [optLag0]; try omega)
    · right; intro i; rcases fin8_cases i with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (simp [optLagNeg1]; try omega)
  · rintro ⟨c, h | h⟩
    · rw [carryCount_formula, h 0, h 1, h 6, h 7]; simp [optLag0]; omega
    · rw [carryCount_formula, h 0, h 1, h 6, h 7]; simp [optLagNeg1]; omega

/-- Connection to `ttsort`'s implemented lag schedule `f4_4_d4_lags = [0, 1, 0, 1, 0, 1, 0, 1]`. -/
def f4_4_d4_lagsInt (i : Fin 8) : Int := (f4_4_d4_lags[i.val]'(by have := i.isLt; exact this) : Int)

theorem f4_4_d4_lagsInt_eq_optLag0 (i : Fin 8) : f4_4_d4_lagsInt i = optLag0 i := by
  rcases fin8_cases i with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

theorem f4_4_d4_lagsInt_legal : IsLegalRetiming f4_4_d4_lagsInt := by
  rw [isLegalRetiming_iff_nonincreasing]; intro r
  rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    (simp [residueOffsets, Nonincreasing, f4_4_d4_lagsInt_eq_optLag0, optLag0]; decide)

theorem f4_4_d4_lagsInt_carry : carryCount f4_4_d4_lagsInt = 3 := by
  rw [carryCount_formula]; decide

/-- Among all legal `{0, 1}` retimings, `f4_4_d4_lags` is the unique carry-optimal schedule. -/
theorem f4_4_d4_lags_unique_binary_optimum (l : Fin 8 → Int) (hl : IsLegalRetiming l)
    (hbin : ∀ i : Fin 8, l i = 0 ∨ l i = 1) :
    carryCount l = 3 ↔ ∀ i : Fin 8, l i = f4_4_d4_lagsInt i := by
  rw [carryCount_eq_three_iff l hl]
  constructor
  · rintro ⟨c, h | h⟩
    · have hc : c = 0 := by
        have h0 := h 0; have h1 := h 1; simp [optLag0] at h0 h1
        have := hbin 0; have := hbin 1; omega
      intro i; rw [h i, hc, Int.zero_add, f4_4_d4_lagsInt_eq_optLag0]
    · exfalso; have h0 := h 0; have h1 := h 1; have h2 := h 2; simp [optLagNeg1] at h0 h1 h2
      have := hbin 0; have := hbin 1; have := hbin 2; omega
  · intro heq; refine ⟨0, Or.inl fun i => ?_⟩
    rw [heq i, Int.zero_add, f4_4_d4_lagsInt_eq_optLag0]

end VpmSort
