module

public import BinaryVerif.BuilderBitonic

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

def Builder.vpmMerge4D4 (b : Nat) : Nat → Array Nat → Builder → Array Nat × Builder
  | 0, ws, st =>
    if b == 2 then
      let inter := (Array.range 8).map fun idx => ws.getD ((idx % 4) * 2 + (idx / 4)) 0
      Builder.applyNet vm4_2_net inter st
    else
      let inter := (Array.range 16).map fun idx => ws.getD ((idx % 4) * 4 + (idx / 4)) 0
      Builder.applyNet vm4_4_pebble_net inter st
  | k + 1, ws, st =>
    let m := b * 4 ^ (k + 1)
    let n := 4 * m
    let subW (t : Nat) : Array Nat := (Array.range m).map fun j => ws.getD (t + 4 * j) 0
    let (s0, st1) := Builder.vpmMerge4D4 b k (subW 0) st
    let (s1, st2) := Builder.vpmMerge4D4 b k (subW 1) st1
    let (s2, st3) := Builder.vpmMerge4D4 b k (subW 2) st2
    let (s3, st4) := Builder.vpmMerge4D4 b k (subW 3) st3
    let merged := (Array.range n).map fun i =>
      match i % 4 with | 0 => s0.getD (i / 4) 0 | 1 => s1.getD (i / 4) 0 | 2 => s2.getD (i / 4) 0 | _ => s3.getD (i / 4) 0
    Builder.applyNet (instantiate 4 m f4_4_d4) merged st4

private theorem quarterInterleave_of_contiguous (m z0 z1 z2 z3 : Nat) (f : Nat → Bool)
    (h0 : ∀ r, r < m → f r = decide (z0 ≤ r)) (h1 : ∀ r, r < m → f (m + r) = decide (z1 ≤ r))
    (h2 : ∀ r, r < m → f (2 * m + r) = decide (z2 ≤ r)) (h3 : ∀ r, r < m → f (3 * m + r) = decide (z3 ≤ r)) :
    ∀ u, u < 4 * m → f ((u % 4) * m + u / 4) = quarterInterleave z0 z1 z2 z3 u := fun u hu => by
  unfold quarterInterleave
  have hq : u / 4 < m := by omega
  have hr : u % 4 = 0 ∨ u % 4 = 1 ∨ u % 4 = 2 ∨ u % 4 = 3 := by omega
  rcases hr with h | h | h | h <;> rw [h]
  · simpa using h0 (u / 4) hq
  · simpa using h1 (u / 4) hq
  · simpa using h2 (u / 4) hq
  · simpa using h3 (u / 4) hq

private theorem vpmMerge4D4_base_spec (b : Nat) (net : List (Nat × Nat))
    (hb : ∀ p ∈ net, p.1 < 4 * b ∧ p.2 < 4 * b) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (hsorts : ∀ z0 z1 z2 z3, z0 ≤ b → z1 ≤ b → z2 ≤ b → z3 ≤ b →
      IsSortedWithZeros (4 * b) (z0 + z1 + z2 + z3) (applyCEs net (quarterInterleave z0 z1 z2 z3)))
    (ws : Array Nat) (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 4 * b → ws.getD i 0 < st.size) :
    let inter := (Array.range (4 * b)).map fun idx => ws.getD ((idx % 4) * b + idx / 4) 0
    let (ws', st') := Builder.applyNet net inter st
    st'.wf ∧ st.Extends st' ∧ ws'.size = 4 * b ∧ (∀ i, i < 4 * b → ws'.getD i 0 < st'.size) ∧
    (∀ (v : Nat → Bool) (z0 z1 z2 z3 : Nat), z0 ≤ b → z1 ≤ b → z2 ≤ b → z3 ≤ b →
      (∀ r, r < b → st.evalW v (ws.getD r 0) = decide (z0 ≤ r)) →
      (∀ r, r < b → st.evalW v (ws.getD (b + r) 0) = decide (z1 ≤ r)) →
      (∀ r, r < b → st.evalW v (ws.getD (2 * b + r) 0) = decide (z2 ≤ r)) →
      (∀ r, r < b → st.evalW v (ws.getD (3 * b + r) 0) = decide (z3 ≤ r)) →
      ∀ i, i < 4 * b → st'.evalW v (ws'.getD i 0) = decide (z0 + z1 + z2 + z3 ≤ i)) := by
  dsimp only
  let inter := (Array.range (4 * b)).map fun idx => ws.getD ((idx % 4) * b + idx / 4) 0
  have hap := Builder.applyNet_spec net (4 * b) hb hne inter (by simp [inter]) st hwf fun i hi => by
    rw [getD_map_range (4 * b) _ 0 i hi]
    have hq : i / 4 < b := by omega
    have hr := Nat.mul_le_mul_right b (show i % 4 ≤ 3 by omega)
    exact hws_lt _ (by omega)
  change let (ws', st') := Builder.applyNet net inter st; _
  generalize Builder.applyNet net inter st = rap at hap ⊢
  rcases rap with ⟨ws', st'⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf', hext', hsz', hlt', hev'⟩
  refine ⟨hwf', hext', hsz', hlt', fun v z0 z1 z2 z3 hz0 hz1 hz2 hz3 h0 h1 h2 h3 i hi => ?_⟩
  rw [hev' v i hi, applyCEs_congr (4 * b) net _ (quarterInterleave z0 z1 z2 z3) hb (fun j hj => by
    rw [getD_map_range (4 * b) _ 0 j hj]
    exact quarterInterleave_of_contiguous b z0 z1 z2 z3 (fun x => st.evalW v (ws.getD x 0)) h0 h1 h2 h3 j hj) i hi]
  exact (hsorts z0 z1 z2 z3 hz0 hz1 hz2 hz3).2 i hi

theorem Builder.vpmMerge4D4_spec (b : Nat) (hb : b = 2 ∨ b = 4) (k : Nat)
    (ws : Array Nat) (hws_sz : ws.size = 4 * (b * 4 ^ k))
    (st : Builder) (hwf : st.wf) (hws_lt : ∀ i, i < 4 * (b * 4 ^ k) → ws.getD i 0 < st.size) :
    let m := b * 4 ^ k
    let (ws', st') := Builder.vpmMerge4D4 b k ws st
    st'.wf ∧ st.Extends st' ∧ ws'.size = 4 * m ∧ (∀ i, i < 4 * m → ws'.getD i 0 < st'.size) ∧
    (∀ (v : Nat → Bool) (z0 z1 z2 z3 : Nat), z0 ≤ m → z1 ≤ m → z2 ≤ m → z3 ≤ m →
      (∀ r, r < m → st.evalW v (ws.getD r 0) = decide (z0 ≤ r)) →
      (∀ r, r < m → st.evalW v (ws.getD (m + r) 0) = decide (z1 ≤ r)) →
      (∀ r, r < m → st.evalW v (ws.getD (2 * m + r) 0) = decide (z2 ≤ r)) →
      (∀ r, r < m → st.evalW v (ws.getD (3 * m + r) 0) = decide (z3 ≤ r)) →
      ∀ i, i < 4 * m → st'.evalW v (ws'.getD i 0) = decide (z0 + z1 + z2 + z3 ≤ i)) := by
  induction k generalizing ws st with
  | zero =>
    rcases hb with rfl | rfl
    · simpa [Builder.vpmMerge4D4] using vpmMerge4D4_base_spec 2 vm4_2_net (by decide) (by decide) vm4_2_sorts ws st hwf hws_lt
    · simpa [Builder.vpmMerge4D4] using vpmMerge4D4_base_spec 4 vm4_4_pebble_net (by decide) (by decide) vm4_4_pebble_sorts ws st hwf hws_lt
  | succ k ih =>
    let m' := b * 4 ^ k; let m := b * 4 ^ (k + 1)
    have hm_eq : m = 4 * m' := by
      dsimp [m, m']; rw [Nat.pow_succ, Nat.mul_comm (4 ^ k) 4, ← Nat.mul_assoc, Nat.mul_comm b 4, Nat.mul_assoc]
    simp only [Builder.vpmMerge4D4]
    let subW (t : Nat) : Array Nat := (Array.range m).map fun j => ws.getD (t + 4 * j) 0
    have hsub_sz : ∀ t, (subW t).size = 4 * m' := fun t => by simp [subW, hm_eq]
    have hsub_lt : ∀ t, t < 4 → ∀ j, j < 4 * m' → (subW t).getD j 0 < st.size := fun t ht j hj => by
      rw [getD_map_range m _ 0 j (by omega)]; exact hws_lt _ (by omega)
    have hr0 := ih (subW 0) (hsub_sz 0) st hwf (hsub_lt 0 (by omega))
    generalize Builder.vpmMerge4D4 b k (subW 0) st = r0 at hr0 ⊢
    rcases r0 with ⟨s0, st1⟩; dsimp only at hr0 ⊢; rcases hr0 with ⟨hwf1, hext1, hsz0, hlt0, hev0⟩
    have hr1 := ih (subW 1) (hsub_sz 1) st1 hwf1 fun j hj => Nat.lt_of_lt_of_le (hsub_lt 1 (by omega) j hj) hext1.2.1
    generalize Builder.vpmMerge4D4 b k (subW 1) st1 = r1 at hr1 ⊢
    rcases r1 with ⟨s1, st2⟩; dsimp only at hr1 ⊢; rcases hr1 with ⟨hwf2, hext2, hsz1, hlt1, hev1⟩
    have hr2 := ih (subW 2) (hsub_sz 2) st2 hwf2 fun j hj => Nat.lt_of_lt_of_le (hsub_lt 2 (by omega) j hj) (hext1.trans hext2).2.1
    generalize Builder.vpmMerge4D4 b k (subW 2) st2 = r2 at hr2 ⊢
    rcases r2 with ⟨s2, st3⟩; dsimp only at hr2 ⊢; rcases hr2 with ⟨hwf3, hext3, hsz2, hlt2, hev2⟩
    have hr3 := ih (subW 3) (hsub_sz 3) st3 hwf3 fun j hj => Nat.lt_of_lt_of_le (hsub_lt 3 (by omega) j hj) ((hext1.trans hext2).trans hext3).2.1
    generalize Builder.vpmMerge4D4 b k (subW 3) st3 = r3 at hr3 ⊢
    rcases r3 with ⟨s3, st4⟩; dsimp only at hr3 ⊢; rcases hr3 with ⟨hwf4, hext4, hsz3, hlt3, hev3⟩
    have hext04 : st.Extends st4 := ((hext1.trans hext2).trans hext3).trans hext4
    let merged := (Array.range (4 * m)).map fun i =>
      match i % 4 with | 0 => s0.getD (i / 4) 0 | 1 => s1.getD (i / 4) 0 | 2 => s2.getD (i / 4) 0 | _ => s3.getD (i / 4) 0
    have hm_lt : ∀ i, i < 4 * m → merged.getD i 0 < st4.size := fun i hi => by
      rw [getD_map_range (4 * m) _ 0 i hi]; have hq : i / 4 < 4 * m' := by omega
      have hr : i % 4 = 0 ∨ i % 4 = 1 ∨ i % 4 = 2 ∨ i % 4 = 3 := by omega
      rcases hr with h | h | h | h <;> rw [h]
      · exact Nat.lt_of_lt_of_le (hlt0 _ hq) ((hext2.trans hext3).trans hext4).2.1
      · exact Nat.lt_of_lt_of_le (hlt1 _ hq) (hext3.trans hext4).2.1
      · exact Nat.lt_of_lt_of_le (hlt2 _ hq) hext4.2.1
      · exact hlt3 _ hq
    have hfin_b : ∀ p ∈ instantiate 4 m f4_4_d4, p.1 < 4 * m ∧ p.2 < 4 * m := fun p hp => by
      rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hmem⟩
      rcases List.mem_filterMap.mp hmem with ⟨kk, _, hsome⟩
      have := f4_4_d4_wf gt hgt; dsimp only at hsome
      split at hsome
      · injection hsome with h; subst h; exact ⟨by omega, ‹_›⟩
      · cases hsome
    have hfin_ne : ∀ p ∈ instantiate 4 m f4_4_d4, p.1 ≠ p.2 := fun p hp => by
      rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hmem⟩
      rcases List.mem_filterMap.mp hmem with ⟨kk, _, hsome⟩
      rcases f4_4_d4_wf gt hgt with ⟨_, hs_pos⟩; dsimp only at hsome
      split at hsome
      · injection hsome with h; subst h; omega
      · cases hsome
    have hap := Builder.applyNet_spec (instantiate 4 m f4_4_d4) (4 * m) hfin_b hfin_ne merged (by simp [merged]) st4 hwf4 hm_lt
    generalize Builder.applyNet (instantiate 4 m f4_4_d4) merged st4 = rap at hap ⊢
    rcases rap with ⟨ws5, st5⟩; dsimp only at hap ⊢; rcases hap with ⟨hwf5, hext5, hsz5, hlt5, heval5⟩
    refine ⟨hwf5, hext04.trans hext5, hsz5, hlt5, fun v z0 z1 z2 z3 hz0 hz1 hz2 hz3 h0 h1 h2 h3 i hi => ?_⟩
    rw [heval5 v i hi]
    have hszc : ∀ z t r, decide (z ≤ t + 4 * r) = decide (strideZeroCount z t ≤ r) := fun z t r => by
      unfold strideZeroCount; exact decide_eq_decide.mpr (by omega)
    have hsub_ev : ∀ (stX : Builder) (he : st.Extends stX) (t : Nat) (_ : t < 4),
        (∀ r, r < m' → stX.evalW v ((subW t).getD r 0) = decide (strideZeroCount z0 t ≤ r)) ∧
        (∀ r, r < m' → stX.evalW v ((subW t).getD (m' + r) 0) = decide (strideZeroCount z1 t ≤ r)) ∧
        (∀ r, r < m' → stX.evalW v ((subW t).getD (2 * m' + r) 0) = decide (strideZeroCount z2 t ≤ r)) ∧
        (∀ r, r < m' → stX.evalW v ((subW t).getD (3 * m' + r) 0) = decide (strideZeroCount z3 t ≤ r)) := by
      intro stX he t ht
      refine ⟨fun r hr => ?_, fun r hr => ?_, fun r hr => ?_, fun r hr => ?_⟩
      · rw [he.2.2 v _ (hsub_lt t ht r (by omega)), getD_map_range m _ 0 r (by omega), h0 _ (by omega), hszc]
      · rw [he.2.2 v _ (hsub_lt t ht (m' + r) (by omega)), getD_map_range m _ 0 (m' + r) (by omega),
            show t + 4 * (m' + r) = m + (t + 4 * r) by omega, h1 _ (by omega), hszc]
      · rw [he.2.2 v _ (hsub_lt t ht (2 * m' + r) (by omega)), getD_map_range m _ 0 (2 * m' + r) (by omega),
            show t + 4 * (2 * m' + r) = 2 * m + (t + 4 * r) by omega, h2 _ (by omega), hszc]
      · rw [he.2.2 v _ (hsub_lt t ht (3 * m' + r) (by omega)), getD_map_range m _ 0 (3 * m' + r) (by omega),
            show t + 4 * (3 * m' + r) = 3 * m + (t + 4 * r) by omega, h3 _ (by omega), hszc]
    have hzc_le : ∀ z t, z ≤ m → strideZeroCount z t ≤ m' := fun z t _ => by unfold strideZeroCount; omega
    let zc (t : Nat) : Nat := strideZeroCount z0 t + strideZeroCount z1 t + strideZeroCount z2 t + strideZeroCount z3 t
    have h0_res := let ⟨a, b, c, d⟩ := hsub_ev st (.refl st) 0 (by omega)
      hev0 v _ _ _ _ (hzc_le _ 0 hz0) (hzc_le _ 0 hz1) (hzc_le _ 0 hz2) (hzc_le _ 0 hz3) a b c d
    have h1_res := let ⟨a, b, c, d⟩ := hsub_ev st1 hext1 1 (by omega)
      hev1 v _ _ _ _ (hzc_le _ 1 hz0) (hzc_le _ 1 hz1) (hzc_le _ 1 hz2) (hzc_le _ 1 hz3) a b c d
    have h2_res := let ⟨a, b, c, d⟩ := hsub_ev st2 (hext1.trans hext2) 2 (by omega)
      hev2 v _ _ _ _ (hzc_le _ 2 hz0) (hzc_le _ 2 hz1) (hzc_le _ 2 hz2) (hzc_le _ 2 hz3) a b c d
    have h3_res := let ⟨a, b, c, d⟩ := hsub_ev st3 ((hext1.trans hext2).trans hext3) 3 (by omega)
      hev3 v _ _ _ _ (hzc_le _ 3 hz0) (hzc_le _ 3 hz1) (hzc_le _ 3 hz2) (hzc_le _ 3 hz3) a b c d
    have hmono : ∀ z a b, a ≤ b → b < 4 → strideZeroCount z b ≤ strideZeroCount z a := fun z a b _ _ => by unfold strideZeroCount; omega
    have hskew : ∀ z, strideZeroCount z 0 ≤ strideZeroCount z 3 + 1 := fun z => by unfold strideZeroCount; omega
    have hsum1 : ∀ z, strideZeroCount z 0 + strideZeroCount z 1 + strideZeroCount z 2 + strideZeroCount z 3 = z := fun z => by unfold strideZeroCount; omega
    have hprof : IsMonotoneProfile 4 4 m zc :=
      ⟨fun c1 c2 h12 hc2 => by have := hmono z0 c1 c2 h12 hc2; have := hmono z1 c1 c2 h12 hc2; have := hmono z2 c1 c2 h12 hc2; have := hmono z3 c1 c2 h12 hc2; dsimp [zc]; omega,
       fun _ => by have := hzc_le z0 0 hz0; have := hzc_le z1 0 hz1; have := hzc_le z2 0 hz2; have := hzc_le z3 0 hz3; dsimp [zc]; omega,
       fun _ => by show zc 0 ≤ zc 3 + 4; have := hskew z0; have := hskew z1; have := hskew z2; have := hskew z3; dsimp [zc]; omega⟩
    have hfin_ok := f4_4_d4_valid m zc hprof
    have hsum_eq : sumRange zc 4 = z0 + z1 + z2 + z3 := by
      have := hsum1 z0; have := hsum1 z1; have := hsum1 z2; have := hsum1 z3; simp [sumRange, zc]; omega
    rw [applyCEs_congr (4 * m) (instantiate 4 m f4_4_d4) _ (ProfileInit 4 zc) hfin_b (fun j hj => by
      rw [getD_map_range (4 * m) _ 0 j hj]; unfold ProfileInit
      have hq : j / 4 < 4 * m' := by omega
      have hr : j % 4 = 0 ∨ j % 4 = 1 ∨ j % 4 = 2 ∨ j % 4 = 3 := by omega
      rcases hr with h | h | h | h <;> simp only [h]
      · rw [((hext2.trans hext3).trans hext4).2.2 v _ (hlt0 _ hq), h0_res _ hq]
      · rw [(hext3.trans hext4).2.2 v _ (hlt1 _ hq), h1_res _ hq]
      · rw [hext4.2.2 v _ (hlt2 _ hq), h2_res _ hq]
      · rw [h3_res _ hq]) i hi]
    simpa [applyPNet, hsum_eq] using hfin_ok.2 i hi

attribute [irreducible] Builder.vpmMerge4D4

def vtPairRevLoop (len : Nat) (L R : Array Nat) :
    Nat → Array Nat → Array Nat → Builder → Array Nat × Array Nat × Builder
  | 0,     loA, hiA, s => (loA, hiA, s)
  | k + 1, loA, hiA, s =>
    let (loA', hiA', s1) := vtPairRevLoop len L R k loA hiA s
    let ((lo, hi), s2) := s1.ce (L.getD k 0) (R.getD (len - 1 - k) 0)
    (loA'.push lo, hiA'.push hi, s2)

def Builder.vtMergeCols (m : Nat) : Nat → Array (Array Nat) → Builder → Array Nat × Builder
  | 0,     cols, st => (cols.getD 0 #[], st)
  | w + 1, cols, st =>
    let half := 2 ^ w; let len := half * 2 ^ m
    let leftCols  := (Array.range half).map fun c => cols.getD c #[]
    let rightCols := (Array.range half).map fun c => cols.getD (half + c) #[]
    let (L, st1) := Builder.vtMergeCols m w leftCols st
    let (R, st2) := Builder.vtMergeCols m w rightCols st1
    let (lo0, hi0, st3) := vtPairRevLoop len L R len #[] #[] st2
    let (lo1, st4) := Builder.bitonicClean (w + m) lo0 st3
    let (hi1, st5) := Builder.bitonicClean (w + m) hi0 st4
    (lo1 ++ hi1, st5)

private theorem vtMergeCols_congr (m w : Nat) (f g : Nat → Nat → Bool)
    (heq : ∀ c r, c < 2 ^ w → r < 2 ^ m → f c r = g c r) :
    ∀ idx, idx < 2 ^ w * 2 ^ m →
      VerticalTransposeSort.vtMergeCols m w f idx = VerticalTransposeSort.vtMergeCols m w g idx := by
  induction w generalizing f g with
  | zero => intro idx hidx; exact heq 0 idx (by omega) (by simpa using hidx)
  | succ w ih =>
    intro idx hidx; simp only [VerticalTransposeSort.vtMergeCols]
    have hL := ih f g fun c r hc hr => heq c r (by rw [Nat.pow_succ]; omega) hr
    have hR := ih (fun c => f (2 ^ w + c)) (fun c => g (2 ^ w + c)) fun c r hc hr => heq (2 ^ w + c) r (by rw [Nat.pow_succ]; omega) hr
    have hlen : 2 ^ w * 2 ^ m = 2 ^ (w + m) := (Nat.pow_add 2 w m).symm
    have htot : 2 ^ (w + 1) * 2 ^ m = 2 * (2 ^ w * 2 ^ m) := by rw [Nat.pow_succ, Nat.mul_comm (2 ^ w) 2, Nat.mul_assoc]
    by_cases hs : idx < 2 ^ w * 2 ^ m
    · simp only [hs, ↓reduceIte]; exact bitonicClean_congr_bv (w + m) _ _
        (fun j hj => by unfold revPairLo; rw [hL j (by omega), hR (2 ^ w * 2 ^ m - 1 - j) (by omega)]) idx (by omega)
    · simp only [hs, ↓reduceIte]; exact bitonicClean_congr_bv (w + m) _ _
        (fun j hj => by unfold revPairHi; rw [hL j (by omega), hR (2 ^ w * 2 ^ m - 1 - j) (by omega)]) (idx - 2 ^ w * 2 ^ m) (by omega)

theorem Builder.vtMergeCols_spec (m w : Nat) (cols : Array (Array Nat))
    (hcols_sz : cols.size = 2 ^ w) (hcol_sz : ∀ c, c < 2 ^ w → (cols.getD c #[]).size = 2 ^ m)
    (st : Builder) (hwf : st.wf)
    (hcol_lt : ∀ c i, c < 2 ^ w → i < 2 ^ m → (cols.getD c #[]).getD i 0 < st.size) :
    let (out, st') := Builder.vtMergeCols m w cols st
    st'.wf ∧ st.Extends st' ∧ out.size = 2 ^ w * 2 ^ m ∧ (∀ i, i < 2 ^ w * 2 ^ m → out.getD i 0 < st'.size) ∧
    (∀ v i, i < 2 ^ w * 2 ^ m → st'.evalW v (out.getD i 0) =
      VerticalTransposeSort.vtMergeCols m w (fun c r => st.evalW v ((cols.getD c #[]).getD r 0)) i) := by
  induction w generalizing cols st with
  | zero =>
    simp only [Builder.vtMergeCols, Nat.pow_zero, Nat.one_mul]
    exact ⟨hwf, .refl st, hcol_sz 0 (by omega), fun i hi => hcol_lt 0 i (by omega) hi, fun _ _ _ => rfl⟩
  | succ w ih =>
    let half := 2 ^ w; let M := 2 ^ m; let len := half * M
    have hpow : 2 ^ (w + 1) = 2 * half := by dsimp [half]; rw [Nat.pow_succ]; omega
    have hlen_pow : len = 2 ^ (w + m) := by dsimp [len, half, M]; rw [Nat.pow_add]
    have htot : 2 ^ (w + 1) * M = 2 * len := by rw [hpow, Nat.mul_assoc]
    simp only [Builder.vtMergeCols]
    let leftCols  := (Array.range half).map fun c => cols.getD c #[]
    let rightCols := (Array.range half).map fun c => cols.getD (half + c) #[]
    have h1 := ih leftCols (by simp [leftCols, half]) (fun c hc => by rw [getD_map_range half _ #[] c hc]; exact hcol_sz c (by omega))
      st hwf (fun c i hc hi => by rw [getD_map_range half _ #[] c hc]; exact hcol_lt c i (by omega) hi)
    generalize Builder.vtMergeCols m w leftCols st = r1 at h1 ⊢
    rcases r1 with ⟨L, st1⟩; dsimp only at h1 ⊢; rcases h1 with ⟨hwf1, hext1, hszL, hltL, hevL⟩
    have h2 := ih rightCols (by simp [rightCols, half]) (fun c hc => by rw [getD_map_range half _ #[] c hc]; exact hcol_sz (half + c) (by omega))
      st1 hwf1 (fun c i hc hi => by rw [getD_map_range half _ #[] c hc]; exact Nat.lt_of_lt_of_le (hcol_lt (half + c) i (by omega) hi) hext1.2.1)
    generalize Builder.vtMergeCols m w rightCols st1 = r2 at h2 ⊢
    rcases r2 with ⟨R, st2⟩; dsimp only at h2 ⊢; rcases h2 with ⟨hwf2, hext2, hszR, hltR, hevR⟩
    have hpair : ∀ k, k ≤ len →
        let (lo0, hi0, st3) := vtPairRevLoop len L R k #[] #[] st2
        st3.wf ∧ st2.Extends st3 ∧ lo0.size = k ∧ hi0.size = k ∧
        (∀ i, i < k → lo0.getD i 0 < st3.size ∧ hi0.getD i 0 < st3.size) ∧
        (∀ v i, i < k →
          st3.evalW v (lo0.getD i 0) = (st2.evalW v (L.getD i 0) && st2.evalW v (R.getD (len - 1 - i) 0)) ∧
          st3.evalW v (hi0.getD i 0) = (st2.evalW v (L.getD i 0) || st2.evalW v (R.getD (len - 1 - i) 0))) := by
      intro k hk; induction k with
      | zero => exact ⟨hwf2, .refl st2, rfl, rfl, fun _ h0 => by omega, fun _ _ h0 => by omega⟩
      | succ k ihk =>
        have hp := ihk (by omega); simp only [vtPairRevLoop]
        generalize vtPairRevLoop len L R k #[] #[] st2 = rp at hp ⊢
        rcases rp with ⟨loA, hiA, stA⟩; dsimp only at hp ⊢; rcases hp with ⟨hwfA, hextA, hszLA, hszHA, hltA, hevA⟩
        have hk_lt : k < 2 ^ w * 2 ^ m := by dsimp [len, half, M] at hk; omega
        have hr_lt : len - 1 - k < 2 ^ w * 2 ^ m := by dsimp [len, half, M] at hk ⊢; omega
        have hce := Builder.ce_spec stA hwfA (L.getD k 0) (R.getD (len - 1 - k) 0)
          (Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le (hltL k hk_lt) hext2.2.1) hextA.2.1)
          (Nat.lt_of_lt_of_le (hltR (len - 1 - k) hr_lt) hextA.2.1)
        generalize stA.ce (L.getD k 0) (R.getD (len - 1 - k) 0) = rc at hce ⊢
        rcases rc with ⟨⟨lo, hi⟩, stB⟩; dsimp only at hce ⊢; rcases hce with ⟨hwfB, hextB, hloB, hhiB, hevB⟩
        refine ⟨hwfB, hextA.trans hextB, by simp [hszLA], by simp [hszHA], fun i hi_k => ?_, fun v i hi_k => ?_⟩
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
            rw [hextA.2.2 v _ (Nat.lt_of_lt_of_le (hltL i hk_lt) hext2.2.1),
                hextA.2.2 v _ (hltR (len - 1 - i) hr_lt)] at h
            exact ⟨by rw [← hszLA, getD_push_eq, hszLA]; exact h.1, by rw [← hszHA, getD_push_eq, hszHA]; exact h.2⟩
    have hp := hpair len (Nat.le_refl len)
    generalize vtPairRevLoop len L R len #[] #[] st2 = rp at hp ⊢
    rcases rp with ⟨lo0, hi0, st3⟩; dsimp only at hp ⊢; rcases hp with ⟨hwf3, hext3, hszLo0, hszHi0, hlt3, hev3⟩
    have hbcL := Builder.bitonicClean_spec (w + m) lo0 (by omega) st3 hwf3 fun i hi => (hlt3 i (by omega)).1
    generalize Builder.bitonicClean (w + m) lo0 st3 = rL at hbcL ⊢
    rcases rL with ⟨lo1, st4⟩; dsimp only at hbcL ⊢; rcases hbcL with ⟨hwf4, hext4, hszLo1, hltLo1, hevLo1⟩
    have hbcH := Builder.bitonicClean_spec (w + m) hi0 (by omega) st4 hwf4 fun i hi => Nat.lt_of_lt_of_le (hlt3 i (by omega)).2 hext4.2.1
    generalize Builder.bitonicClean (w + m) hi0 st4 = rH at hbcH ⊢
    rcases rH with ⟨hi1, st5⟩; dsimp only at hbcH ⊢; rcases hbcH with ⟨hwf5, hext5, hszHi1, hltHi1, hevHi1⟩
    have htot' : 2 ^ (w + 1) * 2 ^ m = 2 * len := htot
    refine ⟨hwf5, (((hext1.trans hext2).trans hext3).trans hext4).trans hext5, by simp [hszLo1, hszHi1]; omega, fun i hi => ?_, fun v i hi => ?_⟩
    · by_cases h1 : i < len
      · rw [getD_append_lt _ _ i (by omega)]; exact Nat.lt_of_lt_of_le (hltLo1 i (by omega)) hext5.2.1
      · rw [getD_append_ge _ _ i (by omega) (by rw [hszLo1, hszHi1]; omega), hszLo1, ← hlen_pow]; exact hltHi1 (i - len) (by omega)
    · have hL_ev : ∀ j, j < len → st2.evalW v (L.getD j 0) =
          VerticalTransposeSort.vtMergeCols m w (fun c r => st.evalW v ((cols.getD c #[]).getD r 0)) j := fun j hj => by
        rw [hext2.2.2 v _ (hltL j hj), hevL v j hj]
        exact vtMergeCols_congr m w _ _ (fun c r hc _ => by rw [getD_map_range half _ #[] c hc]) j hj
      have hR_ev : ∀ j, j < len → st2.evalW v (R.getD j 0) =
          VerticalTransposeSort.vtMergeCols m w (fun c r => st.evalW v ((cols.getD (half + c) #[]).getD r 0)) j := fun j hj => by
        rw [hevR v j hj]
        exact vtMergeCols_congr m w _ _ (fun c r hc hr => by
          rw [getD_map_range half _ #[] c hc, hext1.2.2 v _ (hcol_lt (half + c) r (by omega) hr)]) j hj
      simp only [VerticalTransposeSort.vtMergeCols]
      by_cases h1 : i < len
      · simp only [show i < 2 ^ w * 2 ^ m from h1, ↓reduceIte]
        rw [getD_append_lt _ _ i (by omega), hext5.2.2 v _ (hltLo1 i (by omega)), hevLo1 v i (by omega)]
        exact bitonicClean_congr_bv (w + m) _ _ (fun j hj => by
          rw [(hev3 v j (by omega)).1, hL_ev j (by omega), hR_ev (len - 1 - j) (by omega)]; rfl) i (by omega)
      · simp only [show ¬(i < 2 ^ w * 2 ^ m) from h1, ↓reduceIte]
        rw [getD_append_ge _ _ i (by omega) (by rw [hszLo1, hszHi1]; omega), hszLo1, ← hlen_pow, hevHi1 v (i - len) (by omega)]
        exact bitonicClean_congr_bv (w + m) _ _ (fun j hj => by
          rw [hext4.2.2 v _ (hlt3 j (by omega)).2, (hev3 v j (by omega)).2, hL_ev j (by omega), hR_ev (len - 1 - j) (by omega)]; rfl) (i - len) (by omega)

attribute [irreducible] Builder.vtMergeCols

end BinaryVerif