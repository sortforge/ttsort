module

public import PeriodicMerge
public import VerticalTransposeSort
public import VpmSort

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

inductive Gate where
  | min : Nat → Nat → Gate
  | max : Nat → Nat → Gate
  deriving DecidableEq, Repr

/-- Straight-line `min`/`max` DAG with inputs `0..numInputs-1` and constant `+∞` wire `numInputs`. -/
structure Circuit where
  numInputs : Nat
  gates     : Array Gate
  outputs   : Array Nat
  deriving Repr

def Gate.inBounds (g : Gate) (n : Nat) : Prop :=
  match g with | .min a b => a < n ∧ b < n | .max a b => a < n ∧ b < n

def Gate.stepBool (env : Array Bool) : Gate → Array Bool
  | .min a b => env.push (env.getD a false && env.getD b false)
  | .max a b => env.push (env.getD a false || env.getD b false)

def Gate.stepInt (env : Array Int) : Gate → Array Int
  | .min a b => env.push (Min.min (env.getD a 0) (env.getD b 0))
  | .max a b => env.push (Max.max (env.getD a 0) (env.getD b 0))

def Circuit.evalBoolArr (c : Circuit) (v : Nat → Bool) : Array Bool :=
  c.gates.foldl Gate.stepBool (((Array.range c.numInputs).map v).push true)

def Circuit.evalBool (c : Circuit) (v : Nat → Bool) (i : Nat) : Bool :=
  (c.evalBoolArr v).getD (c.outputs.getD i 0) false

def Circuit.evalIntArr (c : Circuit) (topVal : Int) (v : Nat → Int) : Array Int :=
  c.gates.foldl Gate.stepInt (((Array.range c.numInputs).map v).push topVal)

def Circuit.evalInt (c : Circuit) (topVal : Int) (v : Nat → Int) (i : Nat) : Int :=
  (c.evalIntArr topVal v).getD (c.outputs.getD i 0) 0

/-- Every gate reads only prior wires and every output wire is in range. -/
def Circuit.WellFormed (c : Circuit) : Prop :=
  (∀ k (hk : k < c.gates.size), c.gates[k].inBounds (c.numInputs + 1 + k)) ∧
  (∀ i (hi : i < c.outputs.size), c.outputs[i] < c.numInputs + 1 + c.gates.size)

theorem getD_push_lt {α : Type} (arr : Array α) (x d : α) (k : Nat) (hk : k < arr.size) :
    (arr.push x).getD k d = arr.getD k d := by
  simp [Array.getD, Array.size_push, hk, Nat.lt_succ_of_lt hk, Array.getElem_push_lt]

theorem getD_push_eq {α : Type} (arr : Array α) (x d : α) :
    (arr.push x).getD arr.size d = x := by
  simp [Array.getD, Array.size_push]

theorem getD_map_range {α : Type} (n : Nat) (f : Nat → α) (d : α) (k : Nat) (hk : k < n) :
    ((Array.range n).map f).getD k d = f k := by
  simp [Array.getD, hk]

theorem getD_map_range_push_lt {α : Type} (n : Nat) (f : Nat → α) (top d : α)
    (k : Nat) (hk : k < n) : (((Array.range n).map f).push top).getD k d = f k := by
  rw [getD_push_lt _ _ _ k (by simp [hk]), getD_map_range n f d k hk]

theorem getD_map_range_push_eq {α : Type} (n : Nat) (f : Nat → α) (top d : α) :
    (((Array.range n).map f).push top).getD n d = top := by
  have hsz : ((Array.range n).map f).size = n := by simp
  simpa [hsz] using getD_push_eq ((Array.range n).map f) top d

private theorem int_min_eq (x y : Int) : Min.min x y = if x ≤ y then x else y := rfl
private theorem int_max_eq (x y : Int) : Max.max x y = if x ≤ y then y else x := rfl

private theorem push_threshold (t : Int) (envI : Array Int) (envB : Array Bool) (vI : Int) (vB : Bool)
    (hsz : envI.size = envB.size) (hv : decide (t ≤ vI) = vB)
    (hrel : ∀ k, k < envI.size → decide (t ≤ envI.getD k 0) = envB.getD k false) :
    (envI.push vI).size = envI.size + 1 ∧ (envB.push vB).size = envB.size + 1 ∧
    ∀ k, k < (envI.push vI).size → decide (t ≤ (envI.push vI).getD k 0) = (envB.push vB).getD k false := by
  refine ⟨Array.size_push .., Array.size_push .., fun k hk => ?_⟩
  rw [Array.size_push] at hk
  by_cases hlt : k < envI.size
  · rw [getD_push_lt _ _ _ k hlt, getD_push_lt _ _ _ k (by omega)]; exact hrel k hlt
  · have hkeq : k = envI.size := by omega
    subst hkeq; rw [getD_push_eq, hsz, getD_push_eq, hv]

private theorem step_threshold (t : Int) (g : Gate) (envI : Array Int) (envB : Array Bool)
    (hsz : envI.size = envB.size) (hg : g.inBounds envI.size)
    (hrel : ∀ k, k < envI.size → decide (t ≤ envI.getD k 0) = envB.getD k false) :
    (g.stepInt envI).size = envI.size + 1 ∧ (g.stepBool envB).size = envB.size + 1 ∧
    ∀ k, k < (g.stepInt envI).size → decide (t ≤ (g.stepInt envI).getD k 0) = (g.stepBool envB).getD k false := by
  cases g with
  | min a b | max a b =>
    rcases hg with ⟨ha, hb⟩
    refine push_threshold t envI envB _ _ hsz ?_ hrel
    rw [← hrel a ha, ← hrel b hb]
    first | rw [int_min_eq] | rw [int_max_eq]
    by_cases hc : envI.getD a 0 ≤ envI.getD b 0 <;> simp only [hc, ↓reduceIte] <;>
      (cases hx : decide (t ≤ envI.getD a 0) <;> cases hy : decide (t ≤ envI.getD b 0) <;>
        simp only [decide_eq_true_eq, decide_eq_false_iff_not] at hx hy <;> simp <;> omega)

private theorem foldl_step_threshold (t : Int) :
    ∀ (gs : List Gate) (envI : Array Int) (envB : Array Bool),
      envI.size = envB.size →
      (∀ k, k < envI.size → decide (t ≤ envI.getD k 0) = envB.getD k false) →
      (∀ idx (hidx : idx < gs.length), gs[idx].inBounds (envI.size + idx)) →
      let resI := gs.foldl Gate.stepInt envI
      let resB := gs.foldl Gate.stepBool envB
      resI.size = envI.size + gs.length ∧ resB.size = envB.size + gs.length ∧
      (∀ k, k < resI.size → decide (t ≤ resI.getD k 0) = resB.getD k false)
  | [], _, _, _, hrel, _ => ⟨by simp, by simp, hrel⟩
  | g :: rest, envI, envB, hsz, hrel, hwf => by
    have hg0 : g.inBounds envI.size := by simpa only [List.getElem_cons_zero, Nat.add_zero] using hwf 0 (Nat.zero_lt_succ _)
    have ⟨hsI, hsB, hrel'⟩ := step_threshold t g envI envB hsz hg0 hrel
    have hrest : ∀ idx (hidx : idx < rest.length), rest[idx].inBounds ((g.stepInt envI).size + idx) :=
      fun idx hidx => by rw [hsI, Nat.add_right_comm]; exact hwf (idx + 1) (by simp; omega)
    have ih := foldl_step_threshold t rest (g.stepInt envI) (g.stepBool envB) (by omega) hrel' hrest
    exact ⟨by simp only [List.foldl_cons, List.length_cons]; omega,
           by simp only [List.foldl_cons, List.length_cons]; omega, ih.2.2⟩

private theorem foldl_int_le_top (topVal : Int) :
    ∀ (gs : List Gate) (envI : Array Int),
      (∀ k, k < envI.size → envI.getD k 0 ≤ topVal) →
      (∀ idx (hidx : idx < gs.length), gs[idx].inBounds (envI.size + idx)) →
      (gs.foldl Gate.stepInt envI).size = envI.size + gs.length ∧
      (∀ k, k < (gs.foldl Gate.stepInt envI).size → (gs.foldl Gate.stepInt envI).getD k 0 ≤ topVal)
  | [], _, hle, _ => ⟨by simp, hle⟩
  | g :: rest, envI, hle, hwf => by
    have hg0 : g.inBounds envI.size := by simpa only [List.getElem_cons_zero, Nat.add_zero] using hwf 0 (Nat.zero_lt_succ _)
    have hsz1 : (g.stepInt envI).size = envI.size + 1 := by cases g <;> exact Array.size_push ..
    have hle' : ∀ k, k < (g.stepInt envI).size → (g.stepInt envI).getD k 0 ≤ topVal := fun k hk => by
      by_cases hlt : k < envI.size
      · cases g <;> simp only [Gate.stepInt, getD_push_lt _ _ _ k hlt] <;> exact hle k hlt
      · have hkeq : k = envI.size := by omega
        subst hkeq
        cases g with
        | min a b | max a b =>
          rcases hg0 with ⟨ha, hb⟩; have := hle a ha; have := hle b hb
          dsimp only [Gate.stepInt]; rw [getD_push_eq]
          first | rw [int_min_eq] | rw [int_max_eq]
          by_cases hc : envI.getD a 0 ≤ envI.getD b 0 <;> simp only [hc, ↓reduceIte] <;> assumption
    have hrest : ∀ idx (hidx : idx < rest.length), rest[idx].inBounds ((g.stepInt envI).size + idx) :=
      fun idx hidx => by rw [hsz1, Nat.add_right_comm]; exact hwf (idx + 1) (by simp; omega)
    have ih := foldl_int_le_top topVal rest (g.stepInt envI) hle' hrest
    exact ⟨by simp only [List.foldl_cons, List.length_cons]; omega, ih.2⟩

private theorem Circuit.wf_toList (c : Circuit) (hwf : c.WellFormed) :
    ∀ idx (hidx : idx < c.gates.toList.length), c.gates.toList[idx].inBounds (c.numInputs + 1 + idx) :=
  fun idx hidx => hwf.1 idx (by simpa using hidx)

theorem Circuit.evalInt_le_top (c : Circuit) (hwf : c.WellFormed)
    (topVal : Int) (v : Nat → Int) (hbound : ∀ i, i < c.numInputs → v i ≤ topVal)
    (i : Nat) (hi : i < c.outputs.size) : c.evalInt topVal v i ≤ topVal := by
  let initI := ((Array.range c.numInputs).map v).push topVal
  have hszI : initI.size = c.numInputs + 1 := by simp [initI]
  have hle : ∀ k, k < initI.size → initI.getD k 0 ≤ topVal := fun k hk => by
    by_cases hlt : k < c.numInputs
    · rw [getD_map_range_push_lt c.numInputs v topVal 0 k hlt]; exact hbound k hlt
    · have hkeq : k = c.numInputs := by omega
      subst hkeq; rw [getD_map_range_push_eq]; exact Int.le_refl topVal
  have hstep := foldl_int_le_top topVal c.gates.toList initI hle (by simpa [hszI] using c.wf_toList hwf)
  unfold Circuit.evalInt Circuit.evalIntArr; rw [← Array.foldl_toList]
  have hout : c.outputs.getD i 0 < (c.gates.toList.foldl Gate.stepInt initI).size := by
    rw [hstep.1, hszI]; simpa [Array.getD, hi] using hwf.2 i hi
  exact hstep.2 _ hout

/-- Thresholding a well-formed `min`/`max` DAG over `Int` at `t ≤ topVal` matches Boolean evaluation. -/
theorem Circuit.evalBool_threshold (c : Circuit) (hwf : c.WellFormed)
    (topVal t : Int) (ht : t ≤ topVal) (v : Nat → Int) (i : Nat) (hi : i < c.outputs.size) :
    decide (t ≤ c.evalInt topVal v i) = c.evalBool (fun k => decide (t ≤ v k)) i := by
  let initI := ((Array.range c.numInputs).map v).push topVal
  let initB := ((Array.range c.numInputs).map (fun k => decide (t ≤ v k))).push true
  have hszI : initI.size = c.numInputs + 1 := by simp [initI]
  have hszB : initB.size = c.numInputs + 1 := by simp [initB]
  have hrel : ∀ k, k < initI.size → decide (t ≤ initI.getD k 0) = initB.getD k false := fun k hk => by
    by_cases hlt : k < c.numInputs
    · rw [getD_map_range_push_lt _ _ _ _ k hlt, getD_map_range_push_lt _ _ _ _ k hlt]
    · have hkeq : k = c.numInputs := by omega
      subst hkeq; rw [getD_map_range_push_eq, getD_map_range_push_eq, decide_eq_true ht]
  have hstep := foldl_step_threshold t c.gates.toList initI initB (by omega) hrel (by simpa [hszI] using c.wf_toList hwf)
  unfold Circuit.evalInt Circuit.evalBool Circuit.evalIntArr Circuit.evalBoolArr
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  have hout : c.outputs.getD i 0 < (c.gates.toList.foldl Gate.stepInt initI).size := by
    rw [hstep.1, hszI]; simpa [Array.getD, hi] using hwf.2 i hi
  exact hstep.2.2 _ hout

/-- Number of `true` entries in `f` on `[0, n)`. -/
def countOnes (n : Nat) (f : Nat → Bool) : Nat :=
  match n with | 0 => 0 | k + 1 => countOnes k f + if f k then 1 else 0

theorem countOnes_le (n : Nat) (f : Nat → Bool) : countOnes n f ≤ n := by
  induction n with | zero => exact Nat.le_refl 0 | succ k ih => unfold countOnes; split <;> omega

theorem countOnes_congr (n : Nat) (f g : Nat → Bool) (h : ∀ i, i < n → f i = g i) :
    countOnes n f = countOnes n g := by
  induction n with | zero => rfl | succ k ih => unfold countOnes; rw [ih fun i hi => h i (by omega), h k (by omega)]

theorem countOnes_zero_of_all_false (n : Nat) (f : Nat → Bool) (h : ∀ i, i < n → f i = false) :
    countOnes n f = 0 := by
  induction n with | zero => rfl | succ k ih => simp [countOnes, ih fun i hi => h i (by omega), h k (by omega)]

theorem countOnes_all_true (n : Nat) (f : Nat → Bool) (h : ∀ i, i < n → f i = true) :
    countOnes n f = n := by
  induction n with | zero => rfl | succ k ih => simp [countOnes, ih fun i hi => h i (by omega), h k (by omega)]

theorem countOnes_sorted01 (n w : Nat) (hw : w ≤ n) : countOnes n (sorted01 n w) = w := by
  have haux : ∀ k, k ≤ n → countOnes k (sorted01 n w) = if k ≤ n - w then 0 else k - (n - w) := by
    intro k hk; induction k with
    | zero => simp [countOnes]
    | succ k ih =>
      unfold countOnes; rw [ih (by omega)]; unfold sorted01
      by_cases h1 : n - w ≤ k <;> by_cases h2 : k ≤ n - w <;> by_cases h3 : k + 1 ≤ n - w <;> simp [h1, h2, h3] <;> omega
  rw [haux n (Nat.le_refl n)]; split <;> omega

theorem countOnes_add (a b : Nat) (f : Nat → Bool) :
    countOnes (a + b) f = countOnes a f + countOnes b (fun i => f (a + i)) := by
  induction b with | zero => simp [countOnes] | succ b ih => rw [Nat.add_succ, countOnes, countOnes, ih]; omega

theorem countOnes_plus_countZeros (n : Nat) (f : Nat → Bool) :
    countOnes n f + countZeros1D n f = n := by
  unfold countZeros1D; induction n with | zero => rfl | succ k ih => unfold countOnes sumRange; cases f k <;> simp <;> omega

/-- Knuth's 0-1 principle for `min`/`max` DAGs: Boolean sorting implies sorting and threshold-count preservation over `Int`. -/
theorem Circuit.zeroOne_sorts (c : Circuit) (hwf : c.WellFormed) (hout : c.outputs.size = c.numInputs)
    (hbool : ∀ (b : Nat → Bool) (i : Nat), i < c.numInputs → c.evalBool b i = sorted01 c.numInputs (countOnes c.numInputs b) i)
    (topVal : Int) (v : Nat → Int) (hbound : ∀ i, i < c.numInputs → v i ≤ topVal) :
    (∀ i j, i ≤ j → j < c.numInputs → c.evalInt topVal v i ≤ c.evalInt topVal v j) ∧
    (∀ t : Int,
      countOnes c.numInputs (fun i => decide (t ≤ c.evalInt topVal v i)) =
      countOnes c.numInputs (fun i => decide (t ≤ v i))) := by
  refine ⟨fun i j hij hj => ?_, fun t => ?_⟩
  · let t := c.evalInt topVal v i
    have ht : t ≤ topVal := c.evalInt_le_top hwf topVal v hbound i (by omega)
    have hi : c.evalBool (fun k => decide (t ≤ v k)) i = true := by
      rw [← c.evalBool_threshold hwf topVal t ht v i (by omega)]; exact decide_eq_true (Int.le_refl t)
    have hj' : c.evalBool (fun k => decide (t ≤ v k)) j = true := by
      rw [hbool _ j hj]; exact sorted01_isSorted c.numInputs _ i j hij hj (hbool _ i (by omega) ▸ hi)
    rw [← c.evalBool_threshold hwf topVal t ht v j (by omega)] at hj'; exact of_decide_eq_true hj'
  · by_cases ht : t ≤ topVal
    · rw [countOnes_congr c.numInputs _ (sorted01 c.numInputs (countOnes c.numInputs fun k => decide (t ≤ v k)))
            fun i hi => by rw [c.evalBool_threshold hwf topVal t ht v i (by omega), hbool _ i hi]]
      exact countOnes_sorted01 c.numInputs _ (countOnes_le _ _)
    · rw [countOnes_zero_of_all_false c.numInputs _ fun i hi => decide_eq_false (by have := c.evalInt_le_top hwf topVal v hbound i (by omega); omega),
          countOnes_zero_of_all_false c.numInputs _ fun i hi => decide_eq_false (by have := hbound i hi; omega)]

end BinaryVerif