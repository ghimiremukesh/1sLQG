import Signaling.BinaryUpdate

noncomputable section
namespace Signaling.Splitting
open Set
variable {X W : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] {s : Players W} {q r : Quad X}

/-- Complete-information Riccati recursions with the same stage data. -/
inductive Pair (s : Players W) (q r : Quad X) :
    List (Stage X W) → Quad X → Quad X → List ℝ → Prop
  | leaf (eq : q.P = r.P) : Pair s q r [] q r []
  | step {gs l h ds} (g : Stage X W) (tail : Pair s q r gs l h ds)
      (a : Strict s (g.H l)) (b : Strict s (g.H h)) :
      Pair s q r (g::gs) (g.reduce l a) (g.reduce h b) (increment g l h a :: ds)

/-- Arbitrary binary posterior splits. Each child is free to select a
different continuation tree, with its own posterior and controls. -/
inductive Tree (s : Players W) (q r : Quad X) :
    List (Stage X W) → ℝ → Quad X → Prop
  | leaf (p : ℝ) : Tree s q r [] p (blend q r p 0)
  | step {gs p v w} (g : Stage X W) (a : Split p)
      (l : Tree s q r gs a.b v) (h : Tree s q r gs a.c w)
      (b : Strict s (g.H v)) (c : Strict s (g.H w)) :
      Tree s q r (g::gs) p (blend (g.reduce v b) (g.reduce w c) a.mass 0)

variable {gs : List (Stage X W)} {l h : Quad X} {ds : List ℝ}
    (rec : Pair s q r gs l h ds)
include rec

theorem Pair.shared : l.P = h.P := by
  induction rec with
  | leaf eq => exact eq
  | step _ _ _ _ ih => exact sameP _ _ _ _ _ ih

theorem Pair.excess {p : ℝ} {v : Quad X} (tree : Tree s q r gs p v) :
    ∃ e, Excess ds p e ∧ v = blend l h p e := by
  induction rec generalizing p v with
  | leaf eq =>
    cases tree
    exact ⟨_,.leaf _,rfl⟩
  | @step gs l h ds g tail a b ih =>
    cases tree with
    | step _ split left right u w =>
      obtain ⟨x,hx,rfl⟩ := ih left
      obtain ⟨y,hy,rfl⟩ := ih right
      refine ⟨_,.node split _ hx hy,?_⟩
      rw [update_blend g l h a b tail.shared,update_blend g l h a b tail.shared,
        branch_blend]

theorem Pair.realize {p e : ℝ} (x : Excess ds p e) :
    Tree s q r gs p (blend l h p e) := by
  induction rec generalizing p e with
  | leaf eq =>
    cases x
    exact .leaf _
  | @step gs l h ds g tail a b ih =>
    cases x with
    | node split _ left right =>
      have tree := Tree.step g split (ih left) (ih right) a a
      rw [update_blend g l h a b tail.shared,update_blend g l h a b tail.shared,
        branch_blend] at tree
      exact tree

/-- The tree that attains the scalar minimum works for all public
states. The competing trees can use arbitrary posterior splits. -/
theorem Pair.optimal_tree {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) :
    ∃ v, Tree s q r gs p v ∧ ∀ x,
      v.val x = p*l.val x + (1-p)*h.val x + var p*coeff ds ∧
      ∀ w, Tree s q r gs p w → v.val x ≤ w.val x := by
  have m := optimal ds hp
  refine ⟨_,rec.realize m.1,fun x => ⟨blend_val _ _ rec.shared _ _ x,?_⟩⟩
  intro w hw
  obtain ⟨e,he,rfl⟩ := rec.excess hw
  rw [blend_val _ _ rec.shared,blend_val _ _ rec.shared]
  exact add_le_add_right (m.2 he) _


/-- A single schedule, independent of both state and prior. True means
reveal at this move. False uses equal branch weights for both types. -/
def schedule : List ℝ → List Bool
  | [] => []
  | d::tail => decide (0 < coeff tail + d) :: schedule tail

inductive Chosen (s : Players W) (q r : Quad X) :
    List (Stage X W) → List Bool → ℝ → Quad X → Prop
  | leaf (p : ℝ) : Chosen s q r [] [] p (blend q r p 0)
  | step {gs bs p v w} (g : Stage X W) (a : Split p) (flag : Bool)
      (hp : p ∈ Icc (0:ℝ) 1) (chosen : a = if flag then reveal hp else pool hp)
      (left : Chosen s q r gs bs a.b v) (right : Chosen s q r gs bs a.c w)
      (b : Strict s (g.H v)) (c : Strict s (g.H w)) :
      Chosen s q r (g::gs) (flag::bs) p (blend (g.reduce v b) (g.reduce w c) a.mass 0)

omit rec in
theorem Chosen.tree {p : ℝ} {v : Quad X} {bs : List Bool}
    (ch : Chosen s q r gs bs p v) : Tree s q r gs p v := by
  induction ch with
  | leaf => exact .leaf _
  | step g a _ _ _ _ _ b c ih jh => exact .step g a ih jh b c

theorem Pair.canonical {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) :
    Chosen s q r gs (schedule ds) p (blend l h p (var p*coeff ds)) := by
  induction rec generalizing p with
  | leaf =>
    rw [schedule,coeff,mul_zero]
    exact .leaf _
  | @step gs l h ds g tail a b ih =>
    let f := decide (0 < coeff ds + increment g l h a)
    let t := if f then reveal hp else pool hp
    have tree := Chosen.step g t f hp rfl (ih t.left) (ih t.right) a a
    rw [update_blend g l h a b tail.shared,update_blend g l h a b tail.shared,
      branch_blend] at tree
    rw [schedule,coeff]
    convert tree using 2
    by_cases pos : 0 < coeff ds + increment g l h a
    · simp [t,f,pos,reveal,var,min_eq_left pos.le]
    · simp [t,f,pos,pool,min_eq_right (le_of_not_gt pos)]
      ring

theorem Pair.pool_or_reveal {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) :
    ∃ v, Chosen s q r gs (schedule ds) p v ∧ Tree s q r gs p v ∧
      ∀ x w, Tree s q r gs p w → v.val x ≤ w.val x := by
  have ch := rec.canonical hp
  refine ⟨_,ch,ch.tree,?_⟩
  intro x w hw
  obtain ⟨e,he,rfl⟩ := rec.excess hw
  rw [blend_val _ _ rec.shared,blend_val _ _ rec.shared]
  exact add_le_add_right ((optimal ds hp).2 he) _
end Signaling.Splitting
