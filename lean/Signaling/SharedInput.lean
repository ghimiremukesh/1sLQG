import Signaling.Splitting

/-! Common quadratic terms and an input that acts through u + v.
The excess coefficient d is the negative of the auxiliary saddle value.
The state term F can be indefinite. The comparison uses only F 0 = 0. -/
noncomputable section
namespace Signaling.Splitting.SharedInput
open Set

variable {U : Type} [AddCommGroup U] (R S F : U → ℝ)

def cost (u v : U) : ℝ := R u - S v + F (u + v)

/-- A P1 command can cancel any fixed P2 command in the auxiliary game.
At a saddle this gives an upper bound on -d. -/
theorem nonnegative {d : ℝ} {v : U} (hz : F 0 = 0)
    (effort : ∀ x, R (-x) ≤ S x)
    (saddle : ∀ u, -d ≤ cost R S F u v) : 0 ≤ d := by
  have h := saddle (-v)
  simp only [cost, neg_add_cancel, hz] at h
  linarith [effort v]

/-- Cancellation in the opposite direction reverses the bound. -/
theorem nonpositive {d : ℝ} {u : U} (hz : F 0 = 0)
    (effort : ∀ x, S (-x) ≤ R x)
    (saddle : ∀ v, cost R S F u v ≤ -d) : d ≤ 0 := by
  have h := saddle (-u)
  simp only [cost, add_neg_cancel, hz] at h
  linarith [effort u]

theorem reveal_coeff (ds : List ℝ) (h : ∀ d ∈ ds, 0 ≤ d) : coeff ds = 0 := by
  induction ds with
  | nil => rfl
  | cons d rest ih =>
    rw [coeff, ih (fun x hx => h x (List.mem_cons_of_mem _ hx)), zero_add,
      min_eq_left (h d (by simp))]

theorem pool_coeff (ds : List ℝ) (h : ∀ d ∈ ds, d ≤ 0) : coeff ds = ds.sum := by
  induction ds with
  | nil => rfl
  | cons d rest ih =>
    have tail : ∀ x ∈ rest, x ≤ (0 : ℝ) := fun x hx => h x (List.mem_cons_of_mem _ hx)
    have le : rest.sum ≤ (0:ℝ) := by
      rw [← ih tail]
      cases rest with
      | nil => exact le_refl _
      | cons a l => exact min_le_left _ _
    rw [coeff, ih tail, min_eq_right (add_nonpos le (h d (by simp))), List.sum_cons,
      add_comm]

/-- The full-disclosure split at the first move attains the lower bound
on excess, even for a degenerate prior. -/
theorem immediate {p d : ℝ} {ds : List ℝ} (hp : p ∈ Icc (0:ℝ) 1)
    (h : ∀ c ∈ d::ds, 0 ≤ c) :
    IsLeast {x | Excess (d::ds) p x} (0:ℝ) := by
  constructor
  · have a := Excess.node (reveal hp) d
      (optimal ds (by norm_num : (1:ℝ) ∈ Icc 0 1)).1
      (optimal ds (by norm_num : (0:ℝ) ∈ Icc 0 1)).1
    simpa [reveal, var] using a
  · simpa [reveal_coeff (d::ds) h] using (optimal (d::ds) hp).2

/-- Construct the always-conceal strategy by iterating the pooling split. -/
theorem all_pool {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) (ds : List ℝ) :
    Excess ds p (var p * ds.sum) := by
  induction ds with
  | nil => simp only [List.sum_nil, mul_zero]; exact .leaf p
  | cons d ds ih =>
    have a := Excess.node (pool hp) d ih ih
    unfold pool at a
    dsimp only at a
    rw [List.sum_cons]
    convert a using 1
    ring

theorem conceal {p : ℝ} (hp : p ∈ Icc (0:ℝ) 1) (ds : List ℝ)
    (h : ∀ d ∈ ds, d ≤ 0) : IsLeast {x | Excess ds p x} (var p * ds.sum) := by
  exact ⟨all_pool hp ds, by simpa only [pool_coeff ds h] using (optimal ds hp).2⟩

/-- Standard first-order conditions on a complete-information yaw trajectory.
The yaw state is an integrator, so the costate and both commands are
constant on that trajectory. The last residual includes all 32 moves. -/
def yaw (x target u v : ℝ) : Prop :=
  let residual := (x + 32 * (1/40) * (u+v) - target) / 4
  3/400 * u + residual = 0 ∧ -(1/25) * v + residual = 0

/-- The opening commands of the two target types are physically distinct
at any common initial yaw. -/
theorem yaw_separation (x a b u v : ℝ)
    (left : yaw x (-4/25) a b) (right : yaw x (4/25) u v) :
    u - a = 8/17 ∧ a ≠ u := by
  unfold yaw at left right
  dsimp only at left right
  have gap : u - a = 8/17 := by linarith [left.1, left.2, right.1, right.2]
  exact ⟨gap, by intro he; linarith⟩

end Signaling.Splitting.SharedInput
