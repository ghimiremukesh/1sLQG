import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module

/-! Joint controls live in one real inner product space. The two subspaces
are unilateral perturbations. No sign constraint is imposed on their coupling. -/
noncomputable section
namespace Signaling
open scoped RealInnerProductSpace
variable {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]

structure Players (W : Type*) [NormedAddCommGroup W] [InnerProductSpace ℝ W] where
  U : Submodule ℝ W
  V : Submodule ℝ W
  split : ∀ z, ∃ u ∈ U, ∃ v ∈ V, z = u + v
  orth : ∀ u ∈ U, ∀ v ∈ V, ⟪u, v⟫ = 0

def Sym (H : W →ₗ[ℝ] W) := ∀ u v, ⟪u, H v⟫ = ⟪v, H u⟫

structure Strict (s : Players W) (H : W →ₗ[ℝ] W) : Prop where
  pos : ∀ u ∈ s.U, u ≠ 0 → 0 < ⟪u,H u⟫
  neg : ∀ v ∈ s.V, v ≠ 0 → ⟪v,H v⟫ < 0

def Saddle (s : Players W) (f : W → ℝ) (z : W) : Prop :=
  (∀ u ∈ s.U, f z ≤ f (z+u)) ∧ (∀ v ∈ s.V, f (z+v) ≤ f z)

def cost (H : W →ₗ[ℝ] W) (b : W) (c : ℝ) (w : W) := ⟪w,H w⟫ / 2 + ⟪w,b⟫ + c

variable {s : Players W} {H : W →ₗ[ℝ] W}

theorem signed_identity (sym : Sym H) (u v : W) :
    ⟪u-v,H (u+v)⟫ = ⟪u,H u⟫ - ⟪v,H v⟫ := by
  rw [map_add, inner_sub_left, inner_add_right, inner_add_right, sym u v]
  ring

theorem nonsingular (sym : Sym H) (hs : Strict s H) : Function.Injective H := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro z hz
  obtain ⟨u,hu,v,hv,rfl⟩ := s.split z
  have h := signed_identity sym u v
  rw [hz,inner_zero_right] at h
  by_cases a : u = 0
  · subst u
    simp at h
    by_cases b : v = 0
    · simp [b]
    · exact ((hs.neg v hv b).ne h).elim
  · have p := hs.pos u hu a
    by_cases b : v = 0
    · subst v; rw [inner_zero_left] at h; linarith
    · linarith [hs.neg v hv b]

variable [FiniteDimensional ℝ W]

def solver (sym : Sym H) (hs : Strict s H) : W ≃ₗ[ℝ] W :=
  (LinearEquiv.ofInjectiveEndo H (nonsingular sym hs)).symm

@[simp] theorem solve_eq (sym : Sym H) (hs : Strict s H) (x : W) :
    H (solver sym hs x) = x :=
  (LinearEquiv.ofInjectiveEndo H (nonsingular sym hs)).apply_symm_apply x

theorem inverse_sym (sym : Sym H) (hs : Strict s H) (x y : W) :
    ⟪x,solver sym hs y⟫ = ⟪y,solver sym hs x⟫ := by
  rw [real_inner_comm, real_inner_comm (solver sym hs x)]
  simpa only [solve_eq] using sym (solver sym hs y) (solver sym hs x)

omit [FiniteDimensional ℝ W] in
theorem completion (sym : Sym H) (b : W) (c : ℝ) (z : W) (hz : H z = -b) (d : W) :
    cost H b c (z+d) = cost H b c z + ⟪d,H d⟫ / 2 := by
  unfold cost
  rw [map_add, inner_add_left, inner_add_right, inner_add_right, sym z d, hz,
      inner_neg_right, inner_neg_right, inner_add_left]
  ring

omit [FiniteDimensional ℝ W] in
theorem saddle_unique {f : W → ℝ} {x : W}
    (up : ∀ u ∈ s.U, u ≠ 0 → f x < f (x+u))
    (down : ∀ v ∈ s.V, v ≠ 0 → f (x+v) < f x) :
    Saddle s f x ∧ ∀ y, Saddle s f y → y = x := by
  have ex : Saddle s f x := by
    constructor
    · intro u hu; by_cases a : u = 0
      · simp [a]
      · exact (up u hu a).le
    · intro v hv; by_cases a : v = 0
      · simp [a]
      · exact (down v hv a).le
  refine ⟨ex,?_⟩
  intro y ey
  obtain ⟨u,hu,v,hv,h⟩ := s.split (y-x)
  have e1 := ey.1 (-u) (s.U.neg_mem hu)
  have e2 := ey.2 (-v) (s.V.neg_mem hv)
  rw [show y + -u = x+v by rw [sub_eq_iff_eq_add.mp h]; abel] at e1
  rw [show y + -v = x+u by rw [sub_eq_iff_eq_add.mp h]; abel] at e2
  by_cases a : u = 0
  · by_cases b : v = 0
    · exact sub_eq_zero.mp (by simpa [a,b] using h)
    · linarith [ex.1 u hu,down v hv b]
  · linarith [up u hu a,ex.2 v hv]

theorem solve_saddle (sym : Sym H) (hs : Strict s H) (b : W) (c : ℝ) :
    let z := -(solver sym hs b)
    (Saddle s (cost H b c) z ∧ ∀ y, Saddle s (cost H b c) y → y = z) ∧
    cost H b c z = c - ⟪b,solver sym hs b⟫ / 2 := by
  dsimp only
  have eq : H (-(solver sym hs b)) = -b := by simp
  constructor
  · apply saddle_unique
    · intro u hu ne; rw [completion sym b c _ eq]; linarith [hs.pos u hu ne]
    · intro v hv ne; rw [completion sym b c _ eq]; linarith [hs.neg v hv ne]
  · unfold cost
    rw [eq, inner_neg_left, inner_neg_right, inner_neg_left,real_inner_comm]
    ring

end Signaling
