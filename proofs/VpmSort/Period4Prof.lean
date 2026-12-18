module

public import PeriodicMerge
public import VpmSort.Eval
public import VpmSort.Merge
public import VpmSort.Period4OptCert

@[expose] public section

namespace VpmSort

open PeriodicMerge
open Period4OptCert

/-- Boundedness of a 4-row column-height profile: every height lies in `[0, 4]`. -/
def Bounded4 (h : Prof4) : Prop :=
  h.1 ≤ 4 ∧ h.2.1 ≤ 4 ∧ h.2.2.1 ≤ 4 ∧ h.2.2.2 ≤ 4

/-- Total number of zeros in a 4-row column-height profile. -/
def sum4 (h : Prof4) : Nat := h.1 + h.2.1 + h.2.2.1 + h.2.2.2

/-- Exact list of the 35 normalized reachable profiles `{(a, b, c, 0) : 4 ≥ a ≥ b ≥ c ≥ 0}`. -/
def reachableProfiles : List Prof4 :=
  (List.range 5).flatMap fun a =>
    (List.range (a + 1)).flatMap fun b =>
      (List.range (b + 1)).map fun c => (a, b, c, 0)

theorem reachableProfiles_length : reachableProfiles.length = 35 := by decide

theorem mem_reachableProfiles_iff (h : Prof4) :
    h ∈ reachableProfiles ↔ h.1 ≤ 4 ∧ h.2.1 ≤ h.1 ∧ h.2.2.1 ≤ h.2.1 ∧ h.2.2.2 = 0 := by
  rcases h with ⟨a, b, c, d⟩
  simp only [reachableProfiles, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨a', ha', b', hb', c', hc', rfl, rfl, rfl, rfl⟩; omega
  · rintro ⟨ha, hb, hc, rfl⟩; exact ⟨a, by omega, b, by omega, c, by omega, rfl, rfl, rfl, rfl⟩

/-- Zero height in residue `t` after merging four sorted runs with zero counts `z0, z1, z2, z3`. -/
def fourRunHeight (z0 z1 z2 z3 t : Nat) : Nat :=
  strideZeroCount z0 t + strideZeroCount z1 t + strideZeroCount z2 t + strideZeroCount z3 t

/-- Shifting the four-run zero heights by `h_3` always produces a profile in `reachableProfiles`. -/
theorem fourRunHeight_normalized_mem (z0 z1 z2 z3 : Nat) :
    let b := fourRunHeight z0 z1 z2 z3 3
    (fourRunHeight z0 z1 z2 z3 0 - b, fourRunHeight z0 z1 z2 z3 1 - b,
     fourRunHeight z0 z1 z2 z3 2 - b, 0) ∈ reachableProfiles := by
  rw [mem_reachableProfiles_iff]; dsimp only; unfold fourRunHeight strideZeroCount; omega

/-- Converse reachability: every one of the 35 profiles occurs from four sorted runs `z0, z1, z2, z3 < 4`. -/
theorem reachableProfiles_realizable (h : Prof4) (hh : h ∈ reachableProfiles) :
    ∃ z0 z1 z2 z3, z0 < 4 ∧ z1 < 4 ∧ z2 < 4 ∧ z3 < 4 ∧
      ∀ t, t < 4 → fourRunHeight z0 z1 z2 z3 t = getCol4 h t := by
  rcases h with ⟨a, b, c, d⟩
  rw [mem_reachableProfiles_iff] at hh; dsimp only at hh
  let mk (j : Nat) : Nat := (if j < a then 1 else 0) + (if j < b then 1 else 0) + (if j < c then 1 else 0)
  have hmk : ∀ j, mk j < 4 := fun j => by dsimp only [mk]; split <;> split <;> split <;> omega
  refine ⟨mk 0, mk 1, mk 2, mk 3, hmk 0, hmk 1, hmk 2, hmk 3, fun t ht => ?_⟩
  have h0 : ∀ j, strideZeroCount (mk j) 0 = if j < a then 1 else 0 := fun j => by
    unfold strideZeroCount; dsimp only [mk]; split <;> split <;> split <;> omega
  have h1 : ∀ j, strideZeroCount (mk j) 1 = if j < b then 1 else 0 := fun j => by
    unfold strideZeroCount; dsimp only [mk]; split <;> split <;> split <;> omega
  have h2 : ∀ j, strideZeroCount (mk j) 2 = if j < c then 1 else 0 := fun j => by
    unfold strideZeroCount; dsimp only [mk]; split <;> split <;> split <;> omega
  have h3 : ∀ j, strideZeroCount (mk j) 3 = 0 := fun j => by
    unfold strideZeroCount; dsimp only [mk]; split <;> split <;> split <;> omega
  have ht4 : t = 0 ∨ t = 1 ∨ t = 2 ∨ t = 3 := by omega
  rcases ht4 with rfl | rfl | rfl | rfl
  · unfold fourRunHeight; rw [h0 0, h0 1, h0 2, h0 3]; simp only [getCol4]; grind
  · unfold fourRunHeight; rw [h1 0, h1 1, h1 2, h1 3]; simp only [getCol4]; grind
  · unfold fourRunHeight; rw [h2 0, h2 1, h2 2, h2 3]; simp only [getCol4]; grind
  · unfold fourRunHeight; rw [h3 0, h3 1, h3 2, h3 3]; simp only [getCol4]; omega

/-- Sequential application of periodic gates on a 4-row column-height profile. -/
def applyNetRaw : List PGate → Prof4 → Prof4
  | [], h => h
  | gt :: rest, h => applyNetRaw rest (stepRaw4 gt.u gt.s h)

theorem prof4_ext {x y : Prof4} (h : ∀ c, c < 4 → getCol4 x c = getCol4 y c) : x = y := by
  rcases x with ⟨a, b, c, d⟩; rcases y with ⟨a', b', c', d'⟩
  have h0 := h 0 (by omega); have h1 := h 1 (by omega)
  have h2 := h 2 (by omega); have h3 := h 3 (by omega)
  simp only [getCol4] at h0 h1 h2 h3; subst h0; subst h1; subst h2; subst h3; rfl

theorem getCol4_setCol4 (h : Prof4) (i v j : Nat) (hi : i < 4) (hj : j < 4) :
    getCol4 (setCol4 h i v) j = if j = i then v else getCol4 h j := by
  rcases h with ⟨a, b, c, d⟩
  have hi4 : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  have hj4 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
  rcases hi4 with rfl | rfl | rfl | rfl <;> rcases hj4 with rfl | rfl | rfl | rfl <;> rfl

theorem getCol4_le_four (h : Prof4) (hb : Bounded4 h) (c : Nat) (hc : c < 4) : getCol4 h c ≤ 4 := by
  rcases h with ⟨a, b, c', d⟩; unfold Bounded4 at hb; dsimp only at hb
  have hc4 : c = 0 ∨ c = 1 ∨ c = 2 ∨ c = 3 := by omega
  rcases hc4 with rfl | rfl | rfl | rfl <;> (simp only [getCol4]; omega)

theorem nat_ble_eq_false {a b : Nat} (h : ¬ a ≤ b) : Nat.ble a b = false := by
  cases hb : Nat.ble a b
  · rfl
  · exact absurd (Nat.ble_eq.mp hb) h

theorem nat_beq_eq_false {a b : Nat} (h : a ≠ b) : Nat.beq a b = false := by
  cases hb : Nat.beq a b
  · rfl
  · exact absurd (Nat.beq_eq.mp hb) h

theorem nat_blt_eq_false {a b : Nat} (h : ¬ a < b) : Nat.blt a b = false := by
  cases hb : Nat.blt a b
  · rfl
  · exact absurd (Nat.blt_eq.mp hb) h

theorem minNat_eq_min (a b : Nat) : minNat a b = min a b := by
  unfold minNat
  by_cases hle : a ≤ b
  · simp [Nat.ble_eq.mpr hle, Nat.min_eq_left hle]
  · simp [nat_ble_eq_false hle, Nat.min_eq_right (show b ≤ a by omega)]

theorem getCol4_stepRaw4 (u s : Nat) (hu : u < 4) (h : Prof4) (c : Nat) (hc : c < 4) :
    getCol4 (stepRaw4 u s h) c =
      if u = (u + s) % 4 ∨ 4 ≤ (u + s) / 4 then getCol4 h c
      else if c = u then max (getCol4 h u) (getCol4 h ((u + s) % 4) - (u + s) / 4)
      else if c = (u + s) % 4 then min (getCol4 h ((u + s) % 4)) (getCol4 h u + (u + s) / 4)
      else getCol4 h c := by
  have hv : (u + s) % 4 < 4 := Nat.mod_lt _ (by omega)
  unfold stepRaw4; dsimp only
  by_cases hskip : u = (u + s) % 4 ∨ 4 ≤ (u + s) / 4
  · have htr : (Nat.beq u ((u + s) % 4) || Nat.ble 4 ((u + s) / 4)) = true := by
      rcases hskip with h1 | h2
      · simp [Nat.beq_eq.mpr h1]
      · simp [Nat.ble_eq.mpr h2]
    simp only [htr, ↓reduceIte, hskip]
  · have hne : u ≠ (u + s) % 4 := fun h1 => hskip (Or.inl h1)
    have hq : ¬ (4 ≤ (u + s) / 4) := fun h2 => hskip (Or.inr h2)
    simp only [nat_beq_eq_false hne, nat_ble_eq_false hq, Bool.or_self, Bool.false_eq_true, ↓reduceIte, hskip]
    by_cases hlt : getCol4 h u + (u + s) / 4 < getCol4 h ((u + s) % 4)
    · simp only [Nat.blt_eq.mpr hlt, ↓reduceIte, getCol4_setCol4 _ _ _ _ hv hc, getCol4_setCol4 _ _ _ _ hu hc]
      by_cases hcu : c = u
      · subst hcu; simp only [↓reduceIte, hne]; omega
      · by_cases hcv : c = (u + s) % 4
        · subst hcv; simp only [↓reduceIte, hcu]; omega
        · simp [hcu, hcv]
    · simp only [nat_blt_eq_false hlt, Bool.false_eq_true, ↓reduceIte]
      by_cases hcu : c = u
      · subst hcu; simp only [↓reduceIte]; omega
      · by_cases hcv : c = (u + s) % 4
        · subst hcv; simp only [↓reduceIte, hcu]; omega
        · simp [hcu, hcv]

theorem stepRaw4_bounded (u s : Nat) (hu : u < 4) (h : Prof4) (hb : Bounded4 h) :
    Bounded4 (stepRaw4 u s h) := by
  have hall : ∀ c, c < 4 → getCol4 (stepRaw4 u s h) c ≤ 4 := fun c hc => by
    rw [getCol4_stepRaw4 u s hu h c hc]
    have := getCol4_le_four h hb u hu; have := getCol4_le_four h hb ((u + s) % 4) (Nat.mod_lt _ (by omega))
    have := getCol4_le_four h hb c hc
    split
    · omega
    · split
      · omega
      · split <;> omega
  exact ⟨hall 0 (by omega), hall 1 (by omega), hall 2 (by omega), hall 3 (by omega)⟩

theorem stepRaw4_sum (u s : Nat) (hu : u < 4) (h : Prof4) : sum4 (stepRaw4 u s h) = sum4 h := by
  have hsum : ∀ x : Prof4, sum4 x = getCol4 x 0 + getCol4 x 1 + getCol4 x 2 + getCol4 x 3 := fun _ => rfl
  rw [hsum, hsum, getCol4_stepRaw4 u s hu h 0 (by omega), getCol4_stepRaw4 u s hu h 1 (by omega),
      getCol4_stepRaw4 u s hu h 2 (by omega), getCol4_stepRaw4 u s hu h 3 (by omega)]
  by_cases hskip : u = (u + s) % 4 ∨ 4 ≤ (u + s) / 4
  · simp [hskip]
  · simp only [hskip, ↓reduceIte]
    have hu4 : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 := by omega
    have hv4 : (u + s) % 4 = 0 ∨ (u + s) % 4 = 1 ∨ (u + s) % 4 = 2 ∨ (u + s) % 4 = 3 := by omega
    rcases hu4 with rfl | rfl | rfl | rfl <;> rcases hv4 with hv | hv | hv | hv <;>
      (simp only [hv] at hskip ⊢; first | exact absurd (Or.inl rfl) hskip | (simp only [↓reduceIte, Nat.reduceEqDiff]; omega))

private theorem applyCEs_same_col (f : Nat → Nat) (cs : List (Nat × Nat))
    (hcs : ∀ p ∈ cs, p.1 % 4 = p.2 % 4 ∧ p.1 ≤ p.2) :
    applyCEs cs (ProfileInit 4 f) = ProfileInit 4 f := by
  induction cs with
  | nil => rfl
  | cons p rest ih =>
    have hp := hcs p (List.mem_cons_self ..)
    have h1 : applyCE p.1 p.2 (ProfileInit 4 f) = ProfileInit 4 f := by
      funext w; unfold applyCE ProfileInit
      have hdiv : p.1 / 4 ≤ p.2 / 4 := Nat.div_le_div_right hp.2
      by_cases hwa : w = p.1
      · subst hwa; simp only [↓reduceIte, hp.1]; rw [← Bool.decide_and]; exact decide_eq_decide.mpr (by omega)
      · by_cases hwb : w = p.2
        · subst hwb; simp only [hwa, ↓reduceIte, hp.1]; rw [← Bool.decide_or]; exact decide_eq_decide.mpr (by omega)
        · simp [hwa, hwb]
    rw [applyCEs, h1]; exact ih fun q hq => hcs q (List.mem_cons_of_mem _ hq)

private theorem applyCEs_diff_col_prefix (u s kRem : Nat) (hu : u < 4)
    (hne : u ≠ (u + s) % 4) (h : Prof4) (w : Nat) :
    applyCEs ((List.range kRem).map fun k => (u + k * 4, u + k * 4 + s)) (ProfileInit 4 (getCol4 h)) w =
      if w % 4 = u ∧ w / 4 < kRem then decide (max (getCol4 h u) (getCol4 h ((u + s) % 4) - (u + s) / 4) ≤ w / 4)
      else if w % 4 = (u + s) % 4 ∧ (u + s) / 4 ≤ w / 4 ∧ w / 4 < (u + s) / 4 + kRem then
        decide (min (getCol4 h ((u + s) % 4)) (getCol4 h u + (u + s) / 4) ≤ w / 4)
      else ProfileInit 4 (getCol4 h) w := by
  induction kRem generalizing w with
  | zero =>
    simp only [List.range_zero, List.map_nil, applyCEs, Nat.not_lt_zero, and_false, ↓reduceIte, Nat.add_zero]
    split
    · omega
    · rfl
  | succ k ih =>
    rw [List.range_succ, List.map_append, List.map_cons, List.map_nil, applyCEs_append, applyCEs, applyCEs]
    unfold applyCE
    have ha_mod : (u + k * 4) % 4 = u := by omega
    have ha_div : (u + k * 4) / 4 = k := by omega
    have hb_mod : (u + k * 4 + s) % 4 = (u + s) % 4 := by omega
    have hb_div : (u + k * 4 + s) / 4 = (u + s) / 4 + k := by omega
    have hfa' : applyCEs ((List.range k).map fun j => (u + j * 4, u + j * 4 + s)) (ProfileInit 4 (getCol4 h)) (u + k * 4) =
        decide (getCol4 h u ≤ k) := by
      have := ih (u + k * 4); rw [ha_mod, ha_div] at this; rw [this]; simp [Nat.lt_irrefl, hne, ProfileInit, ha_mod, ha_div]
    have hfb' : applyCEs ((List.range k).map fun j => (u + j * 4, u + j * 4 + s)) (ProfileInit 4 (getCol4 h)) (u + k * 4 + s) =
        decide (getCol4 h ((u + s) % 4) ≤ (u + s) / 4 + k) := by
      have := ih (u + k * 4 + s); rw [hb_mod, hb_div] at this; rw [this]; simp [Nat.lt_irrefl, hne.symm, ProfileInit, hb_mod, hb_div]
    by_cases hwa : w = u + k * 4
    · subst hwa; simp only [↓reduceIte, ha_mod, ha_div, hfa', hfb', show k < k + 1 by omega, and_self]
      rw [← Bool.decide_and]; exact decide_eq_decide.mpr (by omega)
    · by_cases hwb : w = u + k * 4 + s
      · subst hwb
        simp only [hwa, ↓reduceIte, hb_mod, hb_div, hfa', hfb', hne.symm, false_and,
          show (u + s) / 4 ≤ (u + s) / 4 + k by omega, show (u + s) / 4 + k < (u + s) / 4 + (k + 1) by omega, and_self]
        rw [← Bool.decide_or]; exact decide_eq_decide.mpr (by omega)
      · simp only [hwa, hwb, ↓reduceIte, ih w]
        have h1 : (w % 4 = u ∧ w / 4 < k) ↔ (w % 4 = u ∧ w / 4 < k + 1) := by omega
        have h2 : (w % 4 = (u + s) % 4 ∧ (u + s) / 4 ≤ w / 4 ∧ w / 4 < (u + s) / 4 + k) ↔
            (w % 4 = (u + s) % 4 ∧ (u + s) / 4 ≤ w / 4 ∧ w / 4 < (u + s) / 4 + (k + 1)) := by omega
        simp only [h1, h2]

/-- Exact equivalence between one forward period-4 template on 16 wires and `stepRaw4`. -/
theorem applyPNet_single_eq_stepRaw4 (gt : PGate) (hgt : gt.WellFormed 4)
    (h : Prof4) (hb : Bounded4 h) (w : Nat) (hw : w < 16) :
    applyPNet 4 4 [gt] (ProfileInit 4 (getCol4 h)) w = ProfileInit 4 (getCol4 (stepRaw4 gt.u gt.s h)) w := by
  unfold applyPNet instantiate; simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [instantiateOne_eq_map 4 4 (by omega) gt]; unfold PGate.delta
  have hu := hgt.1
  by_cases hq : 4 ≤ (gt.u + gt.s) / 4
  · have hstep : stepRaw4 gt.u gt.s h = h := prof4_ext fun c hc => by
      rw [getCol4_stepRaw4 gt.u gt.s hu h c hc]; simp [hq]
    rw [hstep, show 4 - (gt.u + gt.s) / 4 = 0 by omega]; rfl
  · by_cases huv : gt.u = (gt.u + gt.s) % 4
    · have hstep : stepRaw4 gt.u gt.s h = h := prof4_ext fun c hc => by
        rw [getCol4_stepRaw4 gt.u gt.s hu h c hc]; simp only [Or.inl huv, ↓reduceIte]
      rw [hstep]
      exact congrFun (applyCEs_same_col (getCol4 h) _ fun p hp => by
        rcases List.mem_map.mp hp with ⟨k, _, rfl⟩; exact ⟨by omega, by omega⟩) w
    · rw [applyCEs_diff_col_prefix gt.u gt.s (4 - (gt.u + gt.s) / 4) hu huv h w]
      have hbv := getCol4_le_four h hb ((gt.u + gt.s) % 4) (Nat.mod_lt _ (by omega))
      unfold ProfileInit; rw [getCol4_stepRaw4 gt.u gt.s hu h (w % 4) (Nat.mod_lt w (by omega))]
      have hskip : ¬ (gt.u = (gt.u + gt.s) % 4 ∨ 4 ≤ (gt.u + gt.s) / 4) := fun h' => by
        rcases h' with h1 | h2; exact huv h1; exact hq h2
      simp only [hskip, ↓reduceIte]
      by_cases hwu : w % 4 = gt.u
      · simp only [hwu, true_and, ↓reduceIte, huv, false_and]
        by_cases hr : w / 4 < 4 - (gt.u + gt.s) / 4
        · simp only [hr, ↓reduceIte]
        · simp only [hr, ↓reduceIte]; exact decide_eq_decide.mpr (by omega)
      · by_cases hwv : w % 4 = (gt.u + gt.s) % 4
        · have hne2 : (gt.u + gt.s) % 4 ≠ gt.u := fun heq => huv heq.symm
          simp only [hwv, hne2, false_and, true_and, ↓reduceIte, show w / 4 < (gt.u + gt.s) / 4 + (4 - (gt.u + gt.s) / 4) by omega, and_true]
          by_cases hr : (gt.u + gt.s) / 4 ≤ w / 4
          · simp only [hr, ↓reduceIte]
          · simp only [hr, ↓reduceIte]; exact decide_eq_decide.mpr (by omega)
        · simp only [hwu, hwv, false_and, ↓reduceIte]

/-- Induction over an arbitrary well-formed period-4 template list on 16 wires. -/
theorem applyPNet_eq_applyNetRaw (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed 4)
    (h : Prof4) (hb : Bounded4 h) :
    ∀ w, w < 16 → applyPNet 4 4 net (ProfileInit 4 (getCol4 h)) w =
      ProfileInit 4 (getCol4 (applyNetRaw net h)) w := by
  induction net generalizing h with
  | nil => intro w _; rfl
  | cons gt rest ih =>
    have hgt := hwf gt (List.mem_cons_self ..); have hrest := fun x hx => hwf x (List.mem_cons_of_mem _ hx)
    intro w hw
    have hsplit : applyPNet 4 4 (gt :: rest) (ProfileInit 4 (getCol4 h)) w =
        applyCEs (instantiate 4 4 rest) (applyPNet 4 4 [gt] (ProfileInit 4 (getCol4 h))) w := by
      unfold applyPNet instantiate; simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, applyCEs_append]
    rw [hsplit]
    have hbounds : ∀ p ∈ instantiate 4 4 rest, p.1 < 16 ∧ p.2 < 16 := by
      intro p hp; rcases List.mem_flatMap.mp hp with ⟨g, hg, hm⟩; rcases List.mem_filterMap.mp hm with ⟨k, _, hs⟩
      have := hrest g hg; dsimp only at hs; split at hs
      · injection hs with heq; subst heq; exact ⟨by omega, ‹_›⟩
      · cases hs
    rw [applyCEs_congr 16 (instantiate 4 4 rest) _ _ hbounds (applyPNet_single_eq_stepRaw4 gt hgt h hb) w hw]
    exact ih hrest (stepRaw4 gt.u gt.s h) (stepRaw4_bounded gt.u gt.s hgt.1 h hb) w hw

theorem applyNetRaw_sum (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed 4) (h : Prof4) :
    sum4 (applyNetRaw net h) = sum4 h := by
  induction net generalizing h with
  | nil => rfl
  | cons gt rest ih =>
    exact (ih (fun x hx => hwf x (List.mem_cons_of_mem _ hx)) _).trans
      (stepRaw4_sum gt.u gt.s (hwf gt (List.mem_cons_self ..)).1 h)

theorem applyNetRaw_bounded (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed 4)
    (h : Prof4) (hb : Bounded4 h) : Bounded4 (applyNetRaw net h) := by
  induction net generalizing h with
  | nil => exact hb
  | cons gt rest ih =>
    exact ih (fun x hx => hwf x (List.mem_cons_of_mem _ hx)) _
      (stepRaw4_bounded gt.u gt.s (hwf gt (List.mem_cons_self ..)).1 h hb)

/-- A bounded 4-row profile is sorted as a 16-wire 0-1 array iff `isSorted4 h = true`. -/
theorem isSorted4_iff_isSortedWithZeros (h : Prof4) (hb : Bounded4 h) :
    isSorted4 h = true ↔ IsSortedWithZeros 16 (sum4 h) (ProfileInit 4 (getCol4 h)) := by
  rcases h with ⟨a, b, c, d⟩; unfold Bounded4 at hb; dsimp only at hb; rcases hb with ⟨ha, hb, hc, hd⟩
  unfold isSorted4 IsSortedWithZeros sum4 ProfileInit; dsimp only
  constructor
  · intro hs; simp only [Bool.and_eq_true, Nat.ble_eq] at hs
    refine ⟨by omega, fun w hw => ?_⟩
    have hm : w % 4 = 0 ∨ w % 4 = 1 ∨ w % 4 = 2 ∨ w % 4 = 3 := by omega
    rcases hm with h0 | h1 | h2 | h3
    · rw [h0]; simp only [getCol4]; exact decide_eq_decide.mpr (by omega)
    · rw [h1]; simp only [getCol4]; exact decide_eq_decide.mpr (by omega)
    · rw [h2]; simp only [getCol4]; exact decide_eq_decide.mpr (by omega)
    · rw [h3]; simp only [getCol4]; exact decide_eq_decide.mpr (by omega)
  · rintro ⟨_, hsort⟩
    have hcol : ∀ r c1, r < 4 → c1 < 4 → (getCol4 (a, b, c, d) c1 ≤ r ↔ a + b + c + d ≤ 4 * r + c1) := by
      intro r c1 hr hc1; have hw := hsort (4 * r + c1) (by omega)
      rw [show (4 * r + c1) % 4 = c1 by omega, show (4 * r + c1) / 4 = r by omega] at hw
      exact decide_eq_decide.mp hw
    have hab : b ≤ a := Classical.byContradiction fun hlt => by
      have h1 := (hcol a 0 (by omega) (by omega)).mp (by simp only [getCol4]; omega)
      have h2 := (hcol a 1 (by omega) (by omega)).mpr (by omega); simp only [getCol4] at h2; omega
    have hbc : c ≤ b := Classical.byContradiction fun hlt => by
      have h1 := (hcol b 1 (by omega) (by omega)).mp (by simp only [getCol4]; omega)
      have h2 := (hcol b 2 (by omega) (by omega)).mpr (by omega); simp only [getCol4] at h2; omega
    have hcd : d ≤ c := Classical.byContradiction fun hlt => by
      have h1 := (hcol c 2 (by omega) (by omega)).mp (by simp only [getCol4]; omega)
      have h2 := (hcol c 3 (by omega) (by omega)).mpr (by omega); simp only [getCol4] at h2; omega
    have had : a ≤ d + 1 := Classical.byContradiction fun hlt => by
      have h1 := (hcol d 3 (by omega) (by omega)).mp (by simp only [getCol4]; omega)
      have h2 := (hcol (d + 1) 0 (by omega) (by omega)).mpr (by omega); simp only [getCol4] at h2; omega
    simp [Nat.ble_eq, hab, hbc, hcd, had]

end VpmSort
