module

public import PeriodicMerge
public import VpmSort.Eval
public import VpmSort.Period4OptCert
public import VpmSort.Period4Prof

@[expose] public section

namespace VpmSort

open PeriodicMerge
open Period4OptCert

/-! ## Shift Invariance and 0-1 Reversal Duality -/

def minCol4 (h : Prof4) : Nat := min (min h.1 h.2.1) (min h.2.2.1 h.2.2.2)

theorem normShift4_eq (h : Prof4) :
    normShift4 h = (h.1 - minCol4 h, h.2.1 - minCol4 h, h.2.2.1 - minCol4 h, h.2.2.2 - minCol4 h) := by
  rcases h with ⟨a, b, c, d⟩; unfold normShift4 minCol4; simp only [minNat_eq_min]

theorem getCol4_normShift4 (h : Prof4) (c : Nat) (hc : c < 4) :
    getCol4 (normShift4 h) c = getCol4 h c - minCol4 h := by
  rw [normShift4_eq]; rcases h with ⟨a, b, c', d⟩
  have hc4 : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
  rcases hc4 with rfl | rfl | rfl | rfl <;> rfl

theorem minCol4_le (h : Prof4) (c : Nat) (hc : c < 4) : minCol4 h ≤ getCol4 h c := by
  rcases h with ⟨a, b, c', d⟩; unfold minCol4; dsimp only
  have hc4 : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
  rcases hc4 with rfl | rfl | rfl | rfl <;> (simp only [getCol4]; omega)

theorem normShift4_sub_const (h : Prof4) (k : Nat) (hk : ∀ c, c < 4 → k ≤ getCol4 h c) :
    normShift4 (h.1 - k, h.2.1 - k, h.2.2.1 - k, h.2.2.2 - k) = normShift4 h := by
  rcases h with ⟨a, b, c, d⟩
  have h0 := hk 0 (by omega); have h1 := hk 1 (by omega)
  have h2 := hk 2 (by omega); have h3 := hk 3 (by omega)
  simp only [getCol4] at h0 h1 h2 h3
  rw [normShift4_eq, normShift4_eq]; unfold minCol4; dsimp only; simp only [Prod.mk.injEq]; omega

theorem normShift4_bounded (h : Prof4) (hb : Bounded4 h) : Bounded4 (normShift4 h) := by
  rw [normShift4_eq]; rcases h with ⟨a, b, c, d⟩; unfold Bounded4 at hb ⊢; unfold minCol4; dsimp only at hb ⊢; omega

theorem isSorted4_normShift4 (h : Prof4) : isSorted4 (normShift4 h) = isSorted4 h := by
  rw [normShift4_eq]; rcases h with ⟨a, b, c, d⟩; unfold isSorted4 minCol4; dsimp only
  apply Bool.eq_iff_iff.mpr; simp only [Bool.and_eq_true, Nat.ble_eq]; omega

theorem isSorted4_dualNorm4 (h : Prof4) (hb : Bounded4 h) : isSorted4 (dualNorm4 h) = isSorted4 h := by
  rcases h with ⟨a, b, c, d⟩; unfold Bounded4 at hb; dsimp only at hb
  unfold dualNorm4; rw [isSorted4_normShift4]; unfold isSorted4
  apply Bool.eq_iff_iff.mpr; simp only [Bool.and_eq_true, Nat.ble_eq]; omega

theorem stepRaw4_shift (u s : Nat) (hu : u < 4) (h : Prof4) :
    let m := minCol4 h
    stepRaw4 u s (normShift4 h) =
      let y := stepRaw4 u s h; (y.1 - m, y.2.1 - m, y.2.2.1 - m, y.2.2.2 - m) := by
  refine prof4_ext fun c hc => ?_
  have hm_u := minCol4_le h u hu; have hm_v := minCol4_le h ((u + s) % 4) (Nat.mod_lt _ (by omega))
  have hm_c := minCol4_le h c hc
  rw [getCol4_stepRaw4 u s hu (normShift4 h) c hc, getCol4_normShift4 h c hc,
      getCol4_normShift4 h u hu, getCol4_normShift4 h ((u + s) % 4) (Nat.mod_lt _ (by omega))]
  have hget : getCol4 ((stepRaw4 u s h).1 - minCol4 h, (stepRaw4 u s h).2.1 - minCol4 h,
      (stepRaw4 u s h).2.2.1 - minCol4 h, (stepRaw4 u s h).2.2.2 - minCol4 h) c =
      getCol4 (stepRaw4 u s h) c - minCol4 h := by
    have hc4 : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
    rcases hc4 with rfl | rfl | rfl | rfl <;> rfl
  dsimp only; rw [hget, getCol4_stepRaw4 u s hu h c hc]
  split
  · rfl
  · split
    · omega
    · split <;> omega

theorem stepNorm4_shift (u s : Nat) (hu : u < 4) (h : Prof4) :
    stepNorm4 u s (normShift4 h) = stepNorm4 u s h := by
  unfold stepNorm4; rw [stepRaw4_shift u s hu h]
  refine normShift4_sub_const (stepRaw4 u s h) (minCol4 h) fun c hc => ?_
  rw [getCol4_stepRaw4 u s hu h c hc]
  have hm_u := minCol4_le h u hu; have hm_v := minCol4_le h ((u + s) % 4) (Nat.mod_lt _ (by omega))
  have hm_c := minCol4_le h c hc
  split
  · exact hm_c
  · split
    · omega
    · split <;> omega

/-- Dual forward period-4 template under wire reversal `w ↦ 15 - w` and `0 ↔ 1`. -/
def dualGate (gt : PGate) : PGate := { u := 3 - (gt.u + gt.s) % 4, s := gt.s }

theorem dualGate_wf (gt : PGate) (hwf : gt.WellFormed 4) : (dualGate gt).WellFormed 4 :=
  ⟨by unfold dualGate; dsimp only; omega, hwf.2⟩

theorem dualNorm4_normShift4 (h : Prof4) (hb : Bounded4 h) : dualNorm4 (normShift4 h) = dualNorm4 h := by
  rcases h with ⟨a, b, c, d⟩; unfold Bounded4 at hb; dsimp only at hb
  have hm : minCol4 (a, b, c, d) ≤ a ∧ minCol4 (a, b, c, d) ≤ b ∧
      minCol4 (a, b, c, d) ≤ c ∧ minCol4 (a, b, c, d) ≤ d := by unfold minCol4; dsimp only; omega
  let m := minCol4 (a, b, c, d)
  have h1 : dualNorm4 (normShift4 (a, b, c, d)) = normShift4 (4 - (d - m), 4 - (c - m), 4 - (b - m), 4 - (a - m)) := by
    unfold dualNorm4; rw [normShift4_eq (a, b, c, d)]
  have h2 : dualNorm4 (a, b, c, d) = normShift4 ((4 - (d - m)) - m, (4 - (c - m)) - m,
      (4 - (b - m)) - m, (4 - (a - m)) - m) := by
    unfold dualNorm4; refine congrArg normShift4 ?_
    dsimp only [m]; simp only [Prod.mk.injEq]; omega
  rw [h1, h2]
  exact (normShift4_sub_const (4 - (d - m), 4 - (c - m), 4 - (b - m), 4 - (a - m)) m fun c' hc' => by
    have hc4 : c' = 0 ∨ c' = 1 ∨ c' = 2 ∨ c' = 3 := by omega
    dsimp only [m]
    rcases hc4 with rfl | rfl | rfl | rfl <;> (simp only [getCol4]; omega)).symm

theorem stepNorm4_dual (gt : PGate) (hwf : gt.WellFormed 4) (h : Prof4) (hb : Bounded4 h) :
    stepNorm4 (dualGate gt).u (dualGate gt).s (dualNorm4 h) = dualNorm4 (stepNorm4 gt.u gt.s h) := by
  rcases hwf with ⟨hu, hs⟩; have hdu_lt : (dualGate gt).u < 4 := (dualGate_wf gt ⟨hu, hs⟩).1
  have hraw : stepRaw4 (dualGate gt).u (dualGate gt).s (4 - h.2.2.2, 4 - h.2.2.1, 4 - h.2.1, 4 - h.1) =
      let y := stepRaw4 gt.u gt.s h; (4 - y.2.2.2, 4 - y.2.2.1, 4 - y.2.1, 4 - y.1) := by
    refine prof4_ext fun c hc => ?_
    have hgetRev : ∀ (x : Prof4) (k : Nat), k < 4 →
        getCol4 (4 - x.2.2.2, 4 - x.2.2.1, 4 - x.2.1, 4 - x.1) k = 4 - getCol4 x (3 - k) := by
      intro ⟨a, b, c', d⟩ k hk; have hk4 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
      rcases hk4 with rfl | rfl | rfl | rfl <;> rfl
    dsimp only; rw [getCol4_stepRaw4 _ _ hdu_lt _ c hc, hgetRev (stepRaw4 gt.u gt.s h) c hc,
        getCol4_stepRaw4 gt.u gt.s hu h (3 - c) (by omega),
        hgetRev h c hc, hgetRev h (dualGate gt).u hdu_lt,
        hgetRev h (((dualGate gt).u + (dualGate gt).s) % 4) (Nat.mod_lt _ (by omega))]
    have hdu : ((dualGate gt).u + (dualGate gt).s) % 4 = 3 - gt.u := by unfold dualGate; dsimp only; omega
    have hdq : ((dualGate gt).u + (dualGate gt).s) / 4 = (gt.u + gt.s) / 4 := by unfold dualGate; dsimp only; omega
    have h3u : 3 - (dualGate gt).u = (gt.u + gt.s) % 4 := by unfold dualGate; dsimp only; omega
    have h3v : 3 - ((dualGate gt).u + (dualGate gt).s) % 4 = gt.u := by omega
    rw [h3u, h3v, hdq]
    have hbu := getCol4_le_four h hb gt.u hu; have hbv := getCol4_le_four h hb ((gt.u + gt.s) % 4) (Nat.mod_lt _ (by omega))
    have hbc := getCol4_le_four h hb (3 - c) (by omega)
    have hskip : ((dualGate gt).u = ((dualGate gt).u + (dualGate gt).s) % 4 ∨ 4 ≤ (gt.u + gt.s) / 4) ↔
        (gt.u = (gt.u + gt.s) % 4 ∨ 4 ≤ (gt.u + gt.s) / 4) := by unfold dualGate; dsimp only; omega
    have hcu : (c = (dualGate gt).u) ↔ (3 - c = (gt.u + gt.s) % 4) := by unfold dualGate; dsimp only; omega
    have hcv : (c = ((dualGate gt).u + (dualGate gt).s) % 4) ↔ (3 - c = gt.u) := by omega
    by_cases hs' : gt.u = (gt.u + gt.s) % 4 ∨ 4 ≤ (gt.u + gt.s) / 4
    · simp only [hs', hskip.mpr hs', ↓reduceIte]
    · simp only [hs', mt hskip.mp hs', ↓reduceIte]
      by_cases hc1 : 3 - c = gt.u
      · have hc2 : ¬ (3 - c = (gt.u + gt.s) % 4) := by omega
        rw [ite_eq_right (mt hcu.mp hc2), ite_eq_left (hcv.mpr hc1), ite_eq_left hc1]; omega
      · by_cases hc2 : 3 - c = (gt.u + gt.s) % 4
        · rw [ite_eq_left (hcu.mpr hc2), ite_eq_right hc1, ite_eq_left hc2]; omega
        · rw [ite_eq_right (mt hcu.mp hc2), ite_eq_right (mt hcv.mp hc1), ite_eq_right hc1, ite_eq_right hc2]
  rw [show dualNorm4 h = normShift4 (4 - h.2.2.2, 4 - h.2.2.1, 4 - h.2.1, 4 - h.1) from rfl,
      stepNorm4_shift _ _ hdu_lt, show stepNorm4 gt.u gt.s h = normShift4 (stepRaw4 gt.u gt.s h) from rfl,
      dualNorm4_normShift4 _ (stepRaw4_bounded gt.u gt.s hu h hb)]
  unfold stepNorm4 dualNorm4; rw [hraw]

/-- Normalized sequential application of periodic gates on a profile. -/
def applyNetNorm : List PGate → Prof4 → Prof4
  | [], h => normShift4 h
  | gt :: rest, h => applyNetNorm rest (stepNorm4 gt.u gt.s h)

theorem applyNetNorm_shift (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed 4) (h : Prof4) :
    applyNetNorm net (normShift4 h) = applyNetNorm net h := by
  cases net with
  | nil =>
    have heq := normShift4_sub_const h (minCol4 h) (minCol4_le h)
    simpa [applyNetNorm, normShift4_eq] using heq
  | cons gt rest =>
    simp only [applyNetNorm, stepNorm4_shift gt.u gt.s (hwf gt (List.mem_cons_self ..)).1 h]

theorem applyNetNorm_eq_normShift_applyNetRaw (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed 4) (h : Prof4) :
    applyNetNorm net h = normShift4 (applyNetRaw net h) := by
  induction net generalizing h with
  | nil => rfl
  | cons gt rest ih =>
    have hrest := fun g hg => hwf g (List.mem_cons_of_mem _ hg)
    simp only [applyNetNorm, applyNetRaw, stepNorm4]
    rw [applyNetNorm_shift rest hrest, ih hrest]

/-- `S` cannot be sorted by any well-formed period-4 template list of length `≤ rem`. -/
def Unsortable (rem : Nat) (S : List Prof4) : Prop :=
  ∀ net : List PGate, (∀ gt ∈ net, gt.WellFormed 4) → net.length ≤ rem →
    ∃ h ∈ S, isSorted4 (applyNetNorm net h) = false

theorem unsortable_dual {rem : Nat} {S : List Prof4}
    (hb : ∀ h ∈ S, Bounded4 h) (hu : Unsortable rem S) : Unsortable rem (S.map dualNorm4) := by
  intro net hwf hlen
  let dnet := net.map dualGate
  have hdwf : ∀ gt ∈ dnet, gt.WellFormed 4 := fun gt hg => by
    rcases List.mem_map.mp hg with ⟨g, hg', rfl⟩; exact dualGate_wf g (hwf g hg')
  rcases hu dnet hdwf (by simpa [dnet] using hlen) with ⟨h, hm, hs⟩
  refine ⟨dualNorm4 h, List.mem_map.mpr ⟨h, hm, rfl⟩, ?_⟩
  have hcomm : ∀ (xs : List PGate) (x : Prof4), (∀ g ∈ xs, g.WellFormed 4) → Bounded4 x →
      applyNetNorm xs (dualNorm4 x) = dualNorm4 (applyNetNorm (xs.map dualGate) x) := by
    intro xs; induction xs with
    | nil =>
      intro x _ hx; simp only [List.map_nil, applyNetNorm]
      rw [dualNorm4_normShift4 x hx]
      exact applyNetNorm_shift [] (by simp) (4 - x.2.2.2, 4 - x.2.2.1, 4 - x.2.1, 4 - x.1)
    | cons g rs ih =>
      intro x hgx hx
      have hg := hgx g (List.mem_cons_self ..); have hdg := dualGate_wf g hg
      have hdd : dualGate (dualGate g) = g := by
        rcases g with ⟨u, s⟩; rcases hg with ⟨hu', _⟩; dsimp only at hu'; unfold dualGate; dsimp only; congr 1; omega
      have hstep := stepNorm4_dual (dualGate g) hdg x hx; rw [hdd] at hstep
      simp only [List.map_cons, applyNetNorm]; rw [hstep]
      exact ih _ (fun q hq => hgx q (List.mem_cons_of_mem _ hq))
        (normShift4_bounded _ (stepRaw4_bounded _ _ hdg.1 _ hx))
  rw [hcomm net h hwf (hb h hm), isSorted4_dualNorm4 _ (by
    rw [applyNetNorm_eq_normShift_applyNetRaw _ hdwf]; exact normShift4_bounded _ (applyNetRaw_bounded _ hdwf _ (hb h hm))), hs]

/-! ## Certificate Decoding Helpers -/

theorem allNatUpTo_sound (n : Nat) (f : Nat → Bool) (h : allNatUpTo n f = true) :
    ∀ k, k < n → f k = true := by
  induction n with
  | zero => intro k hk; omega
  | succ m ih =>
    simp only [allNatUpTo, Bool.and_eq_true] at h
    intro k hk; by_cases hkm : k < m
    · exact ih h.1 k hkm
    · rw [show k = m by omega]; exact h.2

theorem allSetBits_sound (f : Nat → Bool) (d lo m : Nat) (h : allSetBits f d lo m = true) :
    ∀ k, k < 2 ^ d → m.testBit k = true → f (lo + k) = true := by
  induction d generalizing lo m with
  | zero =>
    intro k hk hb
    have hk0 : k = 0 := by simp at hk; omega
    subst hk0; simp only [allSetBits] at h
    have hne : Nat.land m 1 ≠ 0 := by
      intro hz; have h0 := congrArg (fun x => x.testBit 0) hz
      change (m &&& 1).testBit 0 = (0 : Nat).testBit 0 at h0
      rw [Nat.testBit_and, hb] at h0; simp at h0
    rw [nat_beq_eq_false hne] at h; simpa using h
  | succ d ih =>
    intro k hk hb
    simp only [allSetBits] at h
    have hm0 : m ≠ 0 := by intro hz; subst hz; simp at hb
    rw [nat_beq_eq_false hm0] at h
    simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at h
    have hhalf : Nat.shiftLeft 1 d = 2 ^ d := by
      change (1 <<< d) = 2 ^ d; rw [Nat.shiftLeft_eq, Nat.one_mul]
    rw [hhalf] at h
    have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
    by_cases hlt : k < 2 ^ d
    · have hb' : (Nat.land m (Nat.shiftLeft 1 (2 ^ d) - 1)).testBit k = true := by
        change (m &&& ((1 <<< 2 ^ d) - 1)).testBit k = true
        rw [testBit_and_lowMask hlt]; exact hb
      exact ih lo _ h.1 k hlt hb'
    · have hb' : (Nat.shiftRight m (2 ^ d)).testBit (k - 2 ^ d) = true := by
        change (m >>> 2 ^ d).testBit (k - 2 ^ d) = true
        rw [Nat.testBit_shiftRight, show 2 ^ d + (k - 2 ^ d) = k by omega]; exact hb
      simpa [show lo + 2 ^ d + (k - 2 ^ d) = lo + k by omega] using ih (lo + 2 ^ d) _ h.2 (k - 2 ^ d) (by omega) hb'

theorem mem_of_testBit_listToMask (xs : List Nat) (p : Nat)
    (h : (listToMask xs).testBit p = true) : p ∈ xs := by
  induction xs with
  | nil => simp [listToMask] at h
  | cons x rest ih =>
    simp only [listToMask] at h
    change ((1 <<< x) ||| listToMask rest).testBit p = true at h
    rw [Nat.testBit_or, Bool.or_eq_true] at h
    rcases h with hx | hr
    · rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow, decide_eq_true_eq] at hx
      subst hx; exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (ih hr)

theorem exists_testBit_of_ne_zero {a : Nat} (ha : a ≠ 0) : ∃ p, a.testBit p = true :=
  Classical.byContradiction fun h => ha (Nat.eq_of_testBit_eq fun p => by
    cases hb : a.testBit p
    · simp
    · exact absurd ⟨p, hb⟩ h)

theorem beqProf4_eq {x y : Prof4} (h : beqProf4 x y = true) : x = y := by
  rcases x with ⟨a, b, c, d⟩; rcases y with ⟨a', b', c', d'⟩
  simp only [beqProf4, Bool.and_eq_true, Nat.beq_eq] at h
  rcases h with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩; rfl

theorem prof_props (p : Nat) (hp : p < numProfs) :
    Bounded4 (BT.get (0, 0, 0, 0) 8 profBT p) ∧ isSorted4 (BT.get (0, 0, 0, 0) 8 profBT p) = false := by
  have h := allNatUpTo_sound numProfs _ checkProfs_ok p hp
  simp only [Bool.and_eq_true, Bool.not_eq_true', Nat.ble_eq] at h
  exact ⟨⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2⟩, h.2⟩

theorem dualBT_spec (p : Nat) (hp : p < numProfs) :
    BT.get 0 8 dualBT p < numProfs ∧
      BT.get (0, 0, 0, 0) 8 profBT (BT.get 0 8 dualBT p) = dualNorm4 (BT.get (0, 0, 0, 0) 8 profBT p) := by
  have h := allNatUpTo_sound numProfs _ checkDuals_ok p hp
  simp only [Bool.and_eq_true, Nat.blt_eq] at h
  exact ⟨h.1, beqProf4_eq h.2⟩

theorem checkDualList_sound (cs dcs : List Nat) (h : checkDualList cs dcs = true) :
    (∀ p ∈ cs, p < numProfs) ∧ dcs = cs.map (BT.get 0 8 dualBT) := by
  induction cs generalizing dcs with
  | nil => cases dcs with | nil => exact ⟨by simp, rfl⟩ | cons _ _ => simp [checkDualList] at h
  | cons p ps ih =>
    cases dcs with
    | nil => simp [checkDualList] at h
    | cons dp dps =>
      simp only [checkDualList, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
      have ⟨hp, hmap⟩ := ih dps h.2
      exact ⟨fun q hq => by rcases List.mem_cons.mp hq with rfl | hq'; exact h.1.1; exact hp q hq',
             by simp [h.1.2, hmap]⟩

theorem checkCover_sound (t : Nat) (ht : t < 42) (cs need : List Nat)
    (hcs : ∀ p ∈ cs, p < numProfs) (hneed : ∀ q ∈ need, q < numProfs)
    (hok : checkCover (BT.get BT.e 6 preBT t) (listToMask cs) need = true) :
    let tpl := BT.get (0, 0) 6 tplBT t
    ∀ q ∈ need, ∃ p ∈ cs, stepNorm4 tpl.1 tpl.2 (BT.get (0, 0, 0, 0) 8 profBT p) = BT.get (0, 0, 0, 0) 8 profBT q := by
  intro tpl q hq
  induction need with
  | nil => cases hq
  | cons x xs ih =>
    simp only [checkCover, Bool.and_eq_true, Bool.not_eq_true'] at hok
    rcases List.mem_cons.mp hq with rfl | hqx
    · have hne : Nat.land (listToMask cs) (BT.get 0 8 (BT.get BT.e 6 preBT t) q) ≠ 0 := by
        intro hz; rw [hz] at hok; simp at hok
      rcases exists_testBit_of_ne_zero hne with ⟨p, hp⟩
      change ((listToMask cs) &&& (BT.get 0 8 (BT.get BT.e 6 preBT t) q)).testBit p = true at hp
      rw [Nat.testBit_and, Bool.and_eq_true] at hp
      have hpcs : p ∈ cs := mem_of_testBit_listToMask cs p hp.1
      have hplt : p < numProfs := hcs p hpcs
      have hpre := allNatUpTo_sound numProfs _ (allNatUpTo_sound 42 _ checkPreAll_ok t ht) q (hneed q (List.mem_cons_self ..))
      have hbit := allSetBits_sound _ 8 0 _ hpre p (by unfold numProfs at hplt; omega) hp.2
      simp only [Nat.zero_add, Bool.and_eq_true] at hbit
      exact ⟨p, hpcs, beqProf4_eq hbit.2⟩
    · exact ih (fun y hy => hneed y (List.mem_cons_of_mem _ hy)) hok.2 hqx

theorem active_template_index (gt : PGate) (hwf : gt.WellFormed 4)
    (hne : gt.u ≠ (gt.u + gt.s) % 4) (hlt : gt.u + gt.s < 16) :
    ∃ t, t < 42 ∧ BT.get (0, 0) 6 tplBT t = (gt.u, gt.s) := by
  have hu := hwf.1; have hs := hwf.2
  have hmem : (gt.u, gt.s) ∈ templates42 := by
    have hu4 : gt.u = 0 ∨ gt.u = 1 ∨ gt.u = 2 ∨ gt.u = 3 := by omega
    have hs16 : gt.s = 1 ∨ gt.s = 2 ∨ gt.s = 3 ∨ gt.s = 4 ∨ gt.s = 5 ∨ gt.s = 6 ∨ gt.s = 7 ∨ gt.s = 8 ∨
        gt.s = 9 ∨ gt.s = 10 ∨ gt.s = 11 ∨ gt.s = 12 ∨ gt.s = 13 ∨ gt.s = 14 ∨ gt.s = 15 := by omega
    rcases gt with ⟨u', s'⟩; dsimp only at hu4 hs16 hne hlt
    rcases hu4 with rfl | rfl | rfl | rfl <;> rcases hs16 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> first | omega | decide
  rcases List.getElem_of_mem hmem with ⟨t, ht, hget⟩
  have hlen : templates42.length = 42 := rfl
  have hchk := allNatUpTo_sound 42 _ checkTplBT_ok t (by omega)
  rw [List.getElem?_eq_getElem ht, hget] at hchk; simp only [Bool.and_eq_true, Nat.beq_eq] at hchk
  refine ⟨t, by omega, ?_⟩
  rcases hbt : BT.get (0, 0) 6 tplBT t with ⟨a, b⟩
  rw [hbt] at hchk; simp only [Prod.mk.injEq]; exact ⟨hchk.1.symm, hchk.2.symm⟩

end VpmSort
