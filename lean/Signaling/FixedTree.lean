import Signaling.Uniform

/-! Theorem 4.2 from a tree without control or value witnesses.
At a node one may index just the positive-mass successors. -/
noncomputable section
namespace Signaling.FixedTree
open scoped RealInnerProductSpace

variable {X W I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [Fintype I]

structure Model (X W I : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] where
  A : X →ₗ[ℝ] X
  B : W →ₗ[ℝ] X
  D : I → W →ₗ[ℝ] W
  sym : ∀ i, Sym (D i)
  terminal : I → Quad X

variable (g : Model X W I) (s : Players W)
def Model.edge (p : Row I) : Stage X W where
  A := g.A
  B := g.B
  D := ∑ i, p.p i • g.D i
  sym := by
    intro x y
    simp only [LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,real_inner_smul_right]
    exact Finset.sum_congr rfl fun i _ => by rw [g.sym i]

def Model.objective (p : Row I) (f : X → ℝ) (x : X) (w : W) :=
  (∑ i, p.p i * (⟪w,g.D i w⟫/2)) + f (g.A x + g.B w)

theorem Model.identify (p : Row I) (q : Quad X) (x : X) :
    g.objective p q.val x = (g.edge p).stageCost q x := by
  funext w
  simp only [objective,edge,Stage.stageCost,LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,
    real_inner_smul_right,Finset.sum_div,mul_div_assoc]

inductive Tree (I : Type) [Fintype I] : ℕ → Row I → Type 1
  | leaf (p : Row I) : Tree I 0 p
  | node {A : Type} [Fintype A] {n : ℕ} (p : Row I) (mass : Row A)
      (post : A → Row I) (child : ∀ a, Tree I n (post a)) : Tree I (n+1) p

/-- Semantic evaluation only uses the actual edge costs and saddles.
There is no quadratic representation in this definition. -/
inductive Value : {n : ℕ} → {p : Row I} → Tree I n p → (X → ℝ) → Prop
  | leaf (p : Row I) : Value (.leaf p) (fun x => ∑ i, p.p i * (g.terminal i).val x)
  | node {A : Type} [Fintype A] {n : ℕ} {p : Row I} {mass : Row A}
      {post : A → Row I} {child : ∀ a, Tree I n (post a)}
      (f : A → X → ℝ) (z : A → X → W) (sub : ∀ a, Value (child a) (f a))
      (saddle : ∀ a x, Saddle s (g.objective (post a) (f a) x) (z a x)) :
      Value (.node p mass post child)
        (fun x => ∑ a, mass.p a * g.objective (post a) (f a) x (z a x))

variable [FiniteDimensional ℝ X] [FiniteDimensional ℝ W]

/-- Check a pivot whenever the child admits a quadratic evaluation.
A missing evaluation cannot be supplied as an assumption. -/
def Pivots : {n : ℕ} → {p : Row I} → Tree I n p → Prop
  | _,_,.leaf _ => True
  | _,_,@Tree.node _ _ A _ _ _ _ post child =>
    ∀ a : A, Pivots (child a) ∧ ∀ q : Quad X, Value g s (child a) q.val →
      Strict s ((g.edge (post a)).H q)

variable {n : ℕ} {p : Row I}

theorem solve (t : Tree I n p) (ok : Pivots g s t) :
    ∃ q : Quad X, Value g s t q.val ∧ ∀ f, Value g s t f → f = q.val := by
  induction t with
  | leaf p =>
    refine ⟨average p.p g.terminal,?_,?_⟩
    · rw [show (average p.p g.terminal).val =
        (fun x => ∑ i, p.p i * (g.terminal i).val x) from funext (avg_val _ _)]
      exact .leaf _
    · intro f hf
      cases hf
      exact (funext (avg_val _ _)).symm
  | @node A _ k p mass post child ih =>
    rw [Pivots] at ok
    choose q val unique using fun a => ih a (ok a).1
    let st := fun a => (ok a).2 (q a) (val a)
    let e := fun a => g.edge (post a)
    let z := fun a x => -(solver ((e a).symH (q a)) (st a) ((e a).F (q a) x + (e a).h (q a)))
    let r := fun a => (e a).reduce (q a) (st a)
    have h (a : A) (x : X) :
        (Saddle s (g.objective (post a) (q a).val x) (z a x) ∧
          ∀ w, Saddle s (g.objective (post a) (q a).val x) w → w = z a x) ∧
          g.objective (post a) (q a).val x (z a x) = (r a).val x := by
      rw [g.identify]
      exact (e a).edge (q a) (st a) x
    refine ⟨average mass.p r,?_,?_⟩
    · have eq : (average mass.p r).val =
          (fun x => ∑ a, mass.p a * g.objective (post a) (q a).val x (z a x)) := by
        funext x
        rw [avg_val]
        exact Finset.sum_congr rfl fun a _ => by rw [(h a x).2]
      rw [eq]
      exact .node (fun a => (q a).val) z val (fun a x => (h a x).1.1)
    · intro f hf
      cases hf with
      | node f w sub saddle =>
        funext x
        rw [avg_val]
        refine Finset.sum_congr rfl fun a _ => ?_
        have ha := saddle a x
        rw [unique a _ (sub a)] at ha ⊢
        rw [(h a x).1.2 _ ha,(h a x).2]
end Signaling.FixedTree
