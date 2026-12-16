import Signaling.Saddle
import Mathlib.Analysis.InnerProductSpace.Adjoint

noncomputable section
namespace Signaling
open scoped RealInnerProductSpace
open LinearMap

structure Quad (X : Type*) [NormedAddCommGroup X] [InnerProductSpace ℝ X] where
  P : X →ₗ[ℝ] X
  r : X
  c : ℝ
  sym : Sym P

variable {X W : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W]
  {ι : Type*} [Fintype ι]

def Quad.val (q : Quad X) := cost q.P q.r q.c

/-- One operation for the terminal posterior average and the branch average. -/
def average (p : ι → ℝ) (q : ι → Quad X) : Quad X where
  P := ∑ i, p i • (q i).P
  r := ∑ i, p i • (q i).r
  c := ∑ i, p i * (q i).c
  sym := by
    intro u v
    simp only [LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,real_inner_smul_right]
    exact Finset.sum_congr rfl fun i _ => by rw [(q i).sym]

theorem avg_val (p : ι → ℝ) (q : ι → Quad X) (x : X) :
    (average p q).val x = ∑ i, p i * (q i).val x := by
  simp only [average,Quad.val,cost,LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,
    real_inner_smul_right,Finset.sum_div, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

variable [FiniteDimensional ℝ X] [FiniteDimensional ℝ W]
structure Stage (X W : Type*) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] where
  A : X →ₗ[ℝ] X
  B : W →ₗ[ℝ] X
  D : W →ₗ[ℝ] W
  sym : Sym D

namespace Stage
variable (g : Stage X W) (q : Quad X)

def H := g.D + (adjoint g.B) ∘ₗ q.P ∘ₗ g.B
def F := (adjoint g.B) ∘ₗ q.P ∘ₗ g.A
def h := adjoint g.B q.r
def stageCost (x : X) (w : W) := ⟪w,g.D w⟫ / 2 + q.val (g.A x + g.B w)

theorem symH : Sym (g.H q) := by
  intro u v
  simp only [H,LinearMap.add_apply,LinearMap.comp_apply,inner_add_right,adjoint_inner_right]
  rw [g.sym, q.sym]

theorem expand (x : X) : g.stageCost q x =
    cost (g.H q) (g.F q x + g.h q) (q.val (g.A x)) := by
  funext w
  simp only [stageCost, H,F,h,Quad.val,cost,LinearMap.add_apply,LinearMap.comp_apply,map_add,inner_add_left,
    inner_add_right,adjoint_inner_right]
  rw [q.sym (g.A x) (g.B w)]
  ring

variable {s : Players W} (hs : Strict s (g.H q))
include hs

/-- The coefficients of the Schur complement. -/
def reduce (hs : Strict s (g.H q)) : Quad X where
  P := (adjoint g.A) ∘ₗ q.P ∘ₗ g.A -
    (adjoint (g.F q)) ∘ₗ (solver (g.symH q) hs).toLinearMap ∘ₗ (g.F q)
  r := adjoint g.A q.r - adjoint (g.F q) (solver (g.symH q) hs (g.h q))
  c := q.c - ⟪g.h q, solver (g.symH q) hs (g.h q)⟫ / 2
  sym := by
    intro u v
    simp only [LinearMap.sub_apply,LinearMap.comp_apply,inner_sub_right,adjoint_inner_right,LinearEquiv.coe_coe]
    rw [q.sym, inverse_sym]

theorem edge (x : X) :
    let z := -(solver (g.symH q) hs (g.F q x + g.h q))
    (Saddle s (g.stageCost q x) z ∧ ∀ y, Saddle s (g.stageCost q x) y → y = z) ∧
    g.stageCost q x z = (g.reduce q hs).val x := by
  rw [expand]
  obtain ⟨a,b⟩ := solve_saddle (g.symH q) hs (g.F q x + g.h q) (q.val (g.A x))
  refine ⟨a, b.trans ?_⟩
  simp only [reduce,Quad.val,cost,LinearMap.sub_apply,LinearMap.comp_apply,inner_sub_right,adjoint_inner_right,
    LinearEquiv.coe_coe,map_add,inner_add_left,inner_add_right]
  rw [inverse_sym (g.symH q) hs (g.h q) (g.F q x)]
  ring

end Stage

/-- A semantic tree. Child values are functions; the controls used to
evaluate an edge are arbitrary saddle witnesses. Only positive-weight
branches need be included. The rule requires strict diagonal pivots on
quadratic representations of each child, never a formula for the parent. -/
inductive Fixed (s : Players W) : ℕ → (X → ℝ) → Prop
  | leaf (q : ι → Quad X) (p : ι → ℝ) : Fixed s 0 (fun x => ∑ i, p i * (q i).val x)
  | node {k : ℕ} (g : ι → Stage X W) (f : ι → X → ℝ) (p : ι → ℝ)
      (z : ι → X → W)
      (child : ∀ i, Fixed s k (f i))
      (pivots : ∀ i (q : Quad X), f i = q.val → Strict s ((g i).H q))
      (acts : ∀ i x, Saddle s (fun w => ⟪w,(g i).D w⟫/2 +
        f i ((g i).A x + (g i).B w)) (z i x)) :
      Fixed s (k+1) (fun x => ∑ i, p i * (⟪z i x,(g i).D (z i x)⟫/2 +
        f i ((g i).A x + (g i).B (z i x))))

theorem closure {s : Players W} {n : ℕ} {f : X → ℝ}
    (tree : Fixed (ι := ι) s n f) : ∃ q : Quad X, f = q.val := by
  induction tree with
  | leaf q p => exact ⟨average p q,funext fun x => (avg_val p q x).symm⟩
  | node g f p z child pivots acts ih =>
    choose q hq using ih
    let h i := pivots i (q i) (hq i)
    refine ⟨average p (fun i => (g i).reduce (q i) (h i)), ?_⟩
    funext x
    rw [avg_val]
    refine Finset.sum_congr rfl fun i _ => congrArg (p i * ·) ?_
    have a := acts i x
    rw [hq i] at a ⊢
    change (g i).stageCost (q i) x (z i x) = _
    obtain ⟨⟨_,eq⟩,ev⟩ := (g i).edge (q i) (h i) x
    rw [eq _ a]
    exact ev

end Signaling
