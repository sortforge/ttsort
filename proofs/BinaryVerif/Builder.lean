module

public import BinaryVerif.TruncMerge

@[expose] public section

namespace BinaryVerif

open PeriodicMerge VerticalTransposeSort VpmSort

def sort2_net : List (Nat × Nat) := [(0, 1)]
def sort4_net : List (Nat × Nat) := [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)]

theorem sort2_sorts (v : Nat → Bool) : IsSortedWithZeros 2 (countZeros1D 2 v) (applyCEs sort2_net v) :=
  sorts_of_checkSortMask 2 sort2_net (by decide) (by decide) (by decide) v

theorem sort4_sorts (v : Nat → Bool) : IsSortedWithZeros 4 (countZeros1D 4 v) (applyCEs sort4_net v) :=
  sorts_of_checkSortMask 4 sort4_net (by decide) (by decide) (by decide) v

structure Builder where
  numInputs : Nat
  gates     : Array Gate
  deriving Repr

def Builder.wf (st : Builder) : Prop :=
  ∀ k (hk : k < st.gates.size), st.gates[k].inBounds (st.numInputs + 1 + k)

def Builder.size (st : Builder) : Nat := st.numInputs + 1 + st.gates.size

def Builder.evalArr (st : Builder) (v : Nat → Bool) : Array Bool :=
  st.gates.foldl Gate.stepBool (((Array.range st.numInputs).map v).push true)

def Builder.evalW (st : Builder) (v : Nat → Bool) (w : Nat) : Bool :=
  (st.evalArr v).getD w false

def Builder.ce (st : Builder) (a b : Nat) : (Nat × Nat) × Builder :=
  if a == b then ((a, b), st)
  else if a == st.numInputs then ((b, a), st)
  else if b == st.numInputs then ((a, b), st)
  else
    let lo := st.numInputs + 1 + st.gates.size
    let hi := lo + 1
    let gs := (st.gates.push (.min a b)).push (.max a b)
    ((lo, hi), { st with gates := gs })

def Builder.Extends (st1 st2 : Builder) : Prop :=
  st2.numInputs = st1.numInputs ∧ st1.size ≤ st2.size ∧
  (∀ v w, w < st1.size → st2.evalW v w = st1.evalW v w)

theorem Builder.Extends.refl (st : Builder) : st.Extends st :=
  ⟨rfl, Nat.le_refl _, fun _ _ _ => rfl⟩

theorem Builder.Extends.trans {a b c : Builder} (h1 : a.Extends b) (h2 : b.Extends c) : a.Extends c :=
  ⟨h2.1.trans h1.1, Nat.le_trans h1.2.1 h2.2.1,
   fun v w hw => (h2.2.2 v w (Nat.lt_of_lt_of_le hw h1.2.1)).trans (h1.2.2 v w hw)⟩

private theorem evalArr_size (st : Builder) (v : Nat → Bool) : (st.evalArr v).size = st.size := by
  unfold Builder.evalArr Builder.size; rw [← Array.foldl_toList]
  have hgo : ∀ (gs : List Gate) (env : Array Bool), (gs.foldl Gate.stepBool env).size = env.size + gs.length := by
    intro gs; induction gs with
    | nil => intro _; simp
    | cons g _ ih => intro env; cases g <;> simp only [List.foldl_cons, List.length_cons, Gate.stepBool, ih, Array.size_push] <;> omega
  simpa using hgo st.gates.toList (((Array.range st.numInputs).map v).push true)

private theorem evalW_init (st : Builder) (v : Nat → Bool) (k : Nat) (hk : k < st.numInputs + 1) :
    st.evalW v k = (((Array.range st.numInputs).map v).push true).getD k false := by
  unfold Builder.evalW Builder.evalArr; rw [← Array.foldl_toList]
  have hgo : ∀ (gs : List Gate) (env : Array Bool), k < env.size →
      (gs.foldl Gate.stepBool env).getD k false = env.getD k false := by
    intro gs; induction gs with
    | nil => intro _ _; rfl
    | cons g _ ih =>
      intro env hlt
      cases g <;> simp only [List.foldl_cons, Gate.stepBool] <;>
        rw [ih _ (by simp; omega), getD_push_lt _ _ _ _ hlt]
  exact hgo st.gates.toList _ (by simp; omega)

theorem evalW_top (st : Builder) (v : Nat → Bool) : st.evalW v st.numInputs = true := by
  rw [evalW_init st v st.numInputs (by omega), getD_map_range_push_eq]

theorem evalW_input (st : Builder) (v : Nat → Bool) (i : Nat) (hi : i < st.numInputs) :
    st.evalW v i = v i := by
  rw [evalW_init st v i (by omega), getD_map_range_push_lt _ _ _ _ i hi]

private def Gate.evalW (st : Builder) (v : Nat → Bool) : Gate → Bool
  | .min a b => st.evalW v a && st.evalW v b
  | .max a b => st.evalW v a || st.evalW v b

private theorem push_gate_spec (st : Builder) (hwf : st.wf) (g : Gate) (hg : g.inBounds st.size) :
    let st' : Builder := { st with gates := st.gates.push g }
    st'.wf ∧ st.Extends st' ∧ st'.size = st.size + 1 ∧
    (∀ v, st'.evalW v st.size = g.evalW st v) := by
  let st' : Builder := { st with gates := st.gates.push g }
  have hwf' : st'.wf := fun k hk => by
    simp only [st', Array.size_push] at hk
    by_cases hlt : k < st.gates.size
    · simpa [st', Array.getElem_push_lt hlt] using hwf k hlt
    · have hkeq : k = st.gates.size := by omega
      subst hkeq; simpa [st', Builder.size] using hg
  have hevArr : ∀ v, st'.evalArr v = Gate.stepBool (st.evalArr v) g := fun v => by simp [st', Builder.evalArr]
  refine ⟨hwf', ⟨rfl, by simp [Builder.size], fun v w hw => ?_⟩, by simp [Builder.size]; omega, fun v => ?_⟩
  · unfold Builder.evalW; rw [hevArr]; have hsz := evalArr_size st v
    cases g <;> exact getD_push_lt _ _ _ w (by omega)
  · unfold Builder.evalW; rw [hevArr]
    cases g <;> (dsimp only [Gate.stepBool, Gate.evalW]; rw [← evalArr_size st v, getD_push_eq]; rfl)

theorem Builder.ce_spec (st : Builder) (hwf : st.wf) (a b : Nat)
    (ha : a < st.size) (hb : b < st.size) :
    let ((lo, hi), st') := st.ce a b
    st'.wf ∧ st.Extends st' ∧ lo < st'.size ∧ hi < st'.size ∧
    (∀ v, st'.evalW v lo = (st.evalW v a && st.evalW v b) ∧
          st'.evalW v hi = (st.evalW v a || st.evalW v b)) := by
  unfold Builder.ce
  cases hab : (a == b)
  · simp only [Bool.false_eq_true, ↓reduceIte]
    cases hat : (a == st.numInputs)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases hbt : (b == st.numInputs)
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have ⟨hwf1, hext1, hsz1, hev1⟩ := push_gate_spec st hwf (.min a b) ⟨ha, hb⟩
        have ⟨hwf2, hext2, _, hev2⟩ := push_gate_spec { st with gates := st.gates.push (.min a b) } hwf1 (.max a b) ⟨by omega, by omega⟩
        refine ⟨hwf2, hext1.trans hext2, by simp [Builder.size]; omega, by simp [Builder.size]; omega, fun v => ?_⟩
        constructor
        · rw [show st.numInputs + 1 + st.gates.size = st.size from rfl, hext2.2.2 v st.size (by omega), hev1 v]; rfl
        · rw [show st.numInputs + 1 + st.gates.size + 1 = ({ st with gates := st.gates.push (.min a b) } : Builder).size by simp [Builder.size]; omega,
              hev2 v]; dsimp only [Gate.evalW]; rw [hext1.2.2 v a ha, hext1.2.2 v b hb]
      · have h := beq_iff_eq.mp hbt; subst h; simp only [↓reduceIte]
        exact ⟨hwf, .refl st, ha, hb, fun v => by simp [evalW_top]⟩
    · have h := beq_iff_eq.mp hat; subst h; simp only [↓reduceIte]
      exact ⟨hwf, .refl st, hb, ha, fun v => by simp [evalW_top]⟩
  · have h := beq_iff_eq.mp hab; subst h; simp only [↓reduceIte]
    exact ⟨hwf, .refl st, ha, hb, fun _ => ⟨by simp, by simp⟩⟩

def Builder.applyNet (net : List (Nat × Nat)) (ws : Array Nat) (st : Builder) : Array Nat × Builder :=
  net.foldl (init := (ws, st)) fun (cur, s) (i, j) =>
    let ((lo, hi), s') := s.ce (cur.getD i 0) (cur.getD j 0)
    ((cur.set! i lo).set! j hi, s')

theorem getD_set_eq (arr : Array Nat) (i v : Nat) (hi : i < arr.size) : (arr.set! i v).getD i 0 = v := by
  simp [Array.getD, Array.set!, hi]

theorem getD_set_ne (arr : Array Nat) (i j v : Nat) (hne : i ≠ j) : (arr.set! i v).getD j 0 = arr.getD j 0 := by
  by_cases hj : j < arr.size <;> simp [Array.getD, Array.set!, hj, Array.getElem_setIfInBounds_ne (h := hne)]

theorem getD_append_lt (a b : Array Nat) (i : Nat) (hi : i < a.size) : (a ++ b).getD i 0 = a.getD i 0 := by
  simp [Array.getD, hi, Nat.lt_of_lt_of_le hi (Nat.le_add_right a.size b.size), Array.getElem_append_left]

theorem getD_append_ge (a b : Array Nat) (i : Nat) (hge : a.size ≤ i) (hi : i < a.size + b.size) :
    (a ++ b).getD i 0 = b.getD (i - a.size) 0 := by
  simp [Array.getD, hi, show i - a.size < b.size by omega, Array.getElem_append_right hge]

theorem getD_extract (arr : Array Nat) (a b i : Nat) (hi : i < b - a) (hb : b ≤ arr.size) :
    (arr.extract a b).getD i 0 = arr.getD (a + i) 0 := by
  simp [Array.getD, show (arr.extract a b).size = b - a by simp [Array.size_extract]; omega,
        hi, show a + i < arr.size by omega, Array.getElem_extract]

theorem getD_reverse (arr : Array Nat) (i : Nat) (hi : i < arr.size) :
    arr.reverse.getD i 0 = arr.getD (arr.size - 1 - i) 0 := by
  simp [Array.getD, Array.size_reverse, hi, show arr.size - 1 - i < arr.size by omega, Array.getElem_reverse]

theorem Builder.applyNet_spec (net : List (Nat × Nat)) (n : Nat)
    (hb : ∀ p ∈ net, p.1 < n ∧ p.2 < n) (hne : ∀ p ∈ net, p.1 ≠ p.2)
    (ws : Array Nat) (hws_sz : ws.size = n) (st : Builder) (hwf : st.wf)
    (hws_lt : ∀ i, i < n → ws.getD i 0 < st.size) :
    let (ws', st') := Builder.applyNet net ws st
    st'.wf ∧ st.Extends st' ∧ ws'.size = n ∧ (∀ i, i < n → ws'.getD i 0 < st'.size) ∧
    (∀ v i, i < n → st'.evalW v (ws'.getD i 0) = applyCEs net (fun j => st.evalW v (ws.getD j 0)) i) := by
  induction net generalizing ws st with
  | nil => exact ⟨hwf, .refl st, hws_sz, hws_lt, fun _ _ _ => rfl⟩
  | cons p rest ih =>
    rcases p with ⟨a, b⟩
    have hp := hb (a, b) (List.mem_cons_self ..); have hpne := hne (a, b) (List.mem_cons_self ..)
    have hbr := fun q hq => hb q (List.mem_cons_of_mem _ hq)
    have hce := Builder.ce_spec st hwf (ws.getD a 0) (ws.getD b 0) (hws_lt a hp.1) (hws_lt b hp.2)
    generalize hce_eq : st.ce (ws.getD a 0) (ws.getD b 0) = res at hce
    rcases res with ⟨⟨lo, hi⟩, st1⟩; rcases hce with ⟨hwf1, hext1, hlo1, hhi1, heval1⟩
    let ws1 := (ws.set! a lo).set! b hi
    have hlt1 : ∀ i, i < n → ws1.getD i 0 < st1.size := fun i hi_n => by
      by_cases hib : i = b
      · subst hib; rw [getD_set_eq _ _ _ (by simp [hws_sz, hp.2])]; exact hhi1
      · rw [getD_set_ne _ b i _ (Ne.symm hib)]
        by_cases hia : i = a
        · subst hia; rw [getD_set_eq _ _ _ (by omega)]; exact hlo1
        · rw [getD_set_ne _ a i _ (Ne.symm hia)]; exact Nat.lt_of_lt_of_le (hws_lt i hi_n) hext1.2.1
    have hstep := ih hbr (fun q hq => hne q (List.mem_cons_of_mem _ hq)) ws1 (by simp [ws1, hws_sz]) st1 hwf1 hlt1
    have hfold : Builder.applyNet ((a, b) :: rest) ws st = Builder.applyNet rest ws1 st1 := by
      simp only [Builder.applyNet, List.foldl_cons, hce_eq, ws1]
    rw [hfold]; rcases hstep with ⟨hwf2, hext2, hsz2, hlt2, heval2⟩
    refine ⟨hwf2, hext1.trans hext2, hsz2, hlt2, fun v i hi_n => ?_⟩
    rw [heval2 v i hi_n]; simp only [applyCEs]
    refine applyCEs_congr n rest _ _ hbr (fun j hj => ?_) i hi_n
    unfold applyCE
    by_cases hjb : j = b
    · subst hjb; rw [getD_set_eq _ _ _ (by simp [hws_sz, hp.2]), (heval1 v).2]; simp [Ne.symm hpne]
    · rw [getD_set_ne _ b j _ (Ne.symm hjb)]
      by_cases hja : j = a
      · subst hja; rw [getD_set_eq _ _ _ (by omega), (heval1 v).1]; simp
      · rw [getD_set_ne _ a j _ (Ne.symm hja), hext1.2.2 v _ (hws_lt j hj)]; simp [hja, hjb]

attribute [irreducible] Builder.ce Builder.applyNet

end BinaryVerif