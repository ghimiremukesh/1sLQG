import Signaling.Plans
import Mathlib.Analysis.InnerProductSpace.ProdL2

/-! Proposition C.1 from the original state space and two terminal
costs. The extra coordinate of the augmented state is the binary
posterior mean, with endpoints −1 and 1. -/
noncomputable section
namespace Signaling.Binary.Physical
open WithLp
open scoped RealInnerProductSpace

abbrev Aug (X : Type) := WithLp 2 (X × ℝ)

variable {X W V : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]

def axis : Aug X := toLp 2 (0,1)
def start (x : X) : Aug X := toLp 2 (x,0)
theorem unit : ⟪(axis : Aug X),axis⟫ = 1 := by simp [axis]
theorem orth (x : X) : ⟪axis,start x⟫ = 0 := by simp [axis,start]

omit [NormedAddCommGroup X] [InnerProductSpace ℝ X] in
theorem eq_pair {x y : Aug X} (h : x.fst = y.fst) (g : x.snd = y.snd) : x = y :=
  congrArg (toLp 2) (Prod.ext h g : ofLp x = ofLp y)

def matrix (l : Quad X) (d : X) : Aug X →ₗ[ℝ] Aug X where
  toFun z := toLp 2 (l.P z.fst + z.snd • d, ⟪z.fst,d⟫)
  map_add' x y := by
    apply eq_pair <;> simp [add_smul,inner_add_left]
    abel
  map_smul' a x := by
    apply eq_pair <;> simp [smul_add,mul_smul,real_inner_smul_left]

theorem matrix_sym (l : Quad X) (d : X) : Sym (matrix l d) := by
  intro x y
  change ⟪x.fst,l.P y.fst + y.snd • d⟫ + ⟪x.snd,⟪y.fst,d⟫⟫ =
    ⟪y.fst,l.P x.fst + x.snd • d⟫ + ⟪y.snd,⟪x.fst,d⟫⟫
  rw [inner_add_right,inner_add_right,real_inner_smul_right,real_inner_smul_right,
    l.sym,Real.inner_apply,Real.inner_apply]
  ring

def terminal (l r : Quad X) : Quad (Aug X) where
  P := matrix l ((2:ℝ)⁻¹ • (r.r-l.r))
  r := toLp 2 ((2:ℝ)⁻¹ • (l.r+r.r),(r.c-l.c)/2)
  c := (l.c+r.c)/2
  sym := matrix_sym _ _

theorem zero_curvature (l r : Quad X) :
    ⟪axis,(terminal l r).P axis⟫ = 0 := by
  simp [terminal,axis,matrix]

theorem terminal_mean (l r : Quad X) (same : l.P = r.P) (x : X) (m : ℝ) :
    (terminal l r).val (start x + m • axis) = avg m (l.val x) (r.val x) := by
  let d := (2:ℝ)⁻¹ • (r.r-l.r)
  let t := (2:ℝ)⁻¹ • (l.r+r.r)
  rw [show start x + m • axis = toLp 2 (x,m) by apply eq_pair <;> simp [start,axis]]
  change (⟪x,l.P x + m • d⟫ + ⟪m,⟪x,d⟫⟫)/2 +
    (⟪x,t⟫ + ⟪m,(r.c-l.c)/2⟫) + (l.c+r.c)/2 = _
  simp only [d,t,avg,Quad.val,cost,inner_add_right,inner_sub_right,real_inner_smul_right,
    Real.inner_apply,same]
  ring

def stateLift (A : X →ₗ[ℝ] X) : Aug X →ₗ[ℝ] Aug X where
  toFun z := toLp 2 (A z.fst,z.snd)
  map_add' x y := by apply eq_pair <;> simp
  map_smul' a x := by apply eq_pair <;> simp

def controlLift (B : W →ₗ[ℝ] X) : W →ₗ[ℝ] Aug X where
  toFun a := start (B a)
  map_add' x y := by apply eq_pair <;> simp [start]
  map_smul' a x := by apply eq_pair <;> simp [start]

def step (A : X →ₗ[ℝ] X) (B : W →ₗ[ℝ] X) (D : W →ₗ[ℝ] W) (h : Sym D) :
    Lift (Aug X) W axis where
  A := stateLift A
  B := controlLift B
  D := D
  sym := h
  keep := by apply eq_pair <;> simp [stateLift,axis]
  disjoint := by
    intro x hx w
    simp [axis,stateLift,controlLift,start] at hx ⊢
    exact hx

structure Dynamics (X W V : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V] where
  A : X →ₗ[ℝ] X
  B₁ : W →ₗ[ℝ] X
  B₂ : V →ₗ[ℝ] X
  R : W →ₗ[ℝ] W
  S : V →ₗ[ℝ] V
  symR : Sym R
  symS : Sym S
  τ : ℝ

namespace Dynamics
variable (g : Dynamics X W V)

def first := step g.A g.B₂ ((-g.τ) • g.S)
  (by intro x y; simp only [LinearMap.smul_apply,real_inner_smul_right,g.symS x y])
def second := step LinearMap.id g.B₁ (g.τ • g.R)
  (by intro x y; simp only [LinearMap.smul_apply,real_inner_smul_right,g.symR x y])

def next (x : X) (a : W) (b : V) := g.A x + g.B₁ a + g.B₂ b
def cost (a : W) (b : V) := g.τ * (⟪a,g.R a⟫/2 - ⟪b,g.S b⟫/2)

theorem transition (x : X) (a : W) (b : V) :
    g.second.go (g.first.go (start x) b) a = start (g.next x a b) := by
  apply eq_pair <;> simp [Lift.go,first,second,step,start,controlLift,stateLift,next,add_right_comm]

theorem running (a : W) (b : V) : g.first.run b + g.second.run a = g.cost a b := by
  simp only [Lift.run,first,second,step,LinearMap.smul_apply,real_inner_smul_right,cost]
  ring
end Dynamics

end Signaling.Binary.Physical
