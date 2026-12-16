import Signaling.Binary
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.ContDiff.Bounds
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.Calculus.MeanValue

noncomputable section
namespace Signaling.Projected
open Set Filter Topology
open scoped RealInnerProductSpace
variable {X : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    {S : Set X} {f : X → ℝ} {g : X → X} {L : ℝ}

theorem segment (cv : Convex ℝ S) {x y : X} (hx : x ∈ S) (hy : y ∈ S)
    {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) : x + t • (y-x) ∈ S := by
  rw [show x + t • (y-x) = (1-t) • x + t • y by module]
  exact cv hx hy (sub_nonneg.mpr ht.2) ht.1 (by ring)

theorem descent (cv : Convex ℝ S)
    (df : ∀ x ∈ S, HasFDerivAt f (innerSL ℝ (g x)) x)
    (lip : ∀ x ∈ S, ∀ y ∈ S, ‖g x - g y‖ ≤ L * ‖x-y‖)
    {x y : X} (hx : x ∈ S) (hy : y ∈ S) :
    f y ≤ f x + ⟪g x,y-x⟫ + L*‖y-x‖^2/2 := by
  let d := y-x
  let u := fun t : ℝ => x + t • d
  let F := fun t : ℝ => f (u t) - ⟪g x,d⟫ * t - (L*‖d‖^2/2) * t^2
  have mem (t) (ht : t ∈ Icc (0:ℝ) 1) : u t ∈ S := segment cv hx hy ht
  have derivF (t) (ht : t ∈ Icc (0:ℝ) 1) : HasDerivAt F
      (⟪g (u t),d⟫ - ⟪g x,d⟫ - (L*‖d‖^2/2)*(2*t)) t := by
    have du : HasDerivAt u d t := by
      simpa only [one_smul] using ((hasDerivAt_id' t).smul_const d).const_add x
    have a := (df _ (mem t ht)).comp_hasDerivAt t du
    have b := (hasDerivAt_id' t).const_mul ⟪g x,d⟫
    have c := ((hasDerivAt_id' t).pow 2).const_mul (L*‖d‖^2/2)
    have key := (a.sub b).sub c
    simp only [innerSL_apply_apply,mul_one,Nat.cast_ofNat,Nat.reduceSub,pow_one] at key
    exact key
  have atn : AntitoneOn F (Icc 0 1) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
    · exact fun t ht => (derivF t ht).continuousAt.continuousWithinAt
    · exact fun t ht => (derivF t (interior_subset ht)).differentiableAt.differentiableWithinAt
    intro t ht
    have s := interior_subset ht
    rw [(derivF t s).deriv]
    have e := lip _ (mem t s) _ hx
    rw [show u t - x = t • d by simp [u],norm_smul,Real.norm_eq_abs,abs_of_nonneg s.1] at e
    have b := (le_abs_self _).trans (abs_real_inner_le_norm (g (u t) - g x) d)
    rw [inner_sub_left] at b
    linarith [mul_le_mul_of_nonneg_right e (norm_nonneg d)]
  have a := atn (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp [F,u,d] at a
  linarith

def Projects (S : Set X) (x z : X) := z ∈ S ∧ ∀ y ∈ S, ‖x-z‖^2 ≤ ‖x-y‖^2

theorem projection (cv : Convex ℝ S) {x z : X} (h : Projects S x z) (y : X) (hy : y ∈ S) :
    ⟪x-z,y-z⟫ ≤ 0 := by
  have key : 0 ≤ -2*⟪x-z,y-z⟫ := by
    apply Binary.directional _ (2*‖y-z‖^2)
    intro t p le
    have a := h.2 _ (segment cv h.1 hy ⟨p.le,le⟩)
    rw [← sub_sub, norm_sub_sq_real (x-z),real_inner_smul_right,norm_smul,
      Real.norm_eq_abs,abs_of_pos p] at a
    linarith
  linarith

def Accept (f : X → ℝ) (g : X → X) (x z : X) (η : ℝ) :=
  f z ≤ f x + ⟪g x,z-x⟫ + ‖z-x‖^2/(2*η)

theorem backtracking (cv : Convex ℝ S)
    (df : ∀ x ∈ S, HasFDerivAt f (innerSL ℝ (g x)) x)
    (lip : ∀ x ∈ S, ∀ y ∈ S, ‖g x - g y‖ ≤ L * ‖x-y‖)
    (hL : 0 < L) {x : X} (hx : x ∈ S) {η β : ℝ}
    (e : 0 < η) (p : 0 < β) (u : β < 1) (z : ℕ → X) (hz : ∀ k, z k ∈ S) :
    ∃ k : ℕ, Accept f g x (z k) (η*β^k) ∧
      (∀ j < k, ¬ Accept f g x (z j) (η*β^j)) ∧
      min η (β/L) ≤ η*β^k ∧ η*β^k ≤ η := by
  classical
  have small (k : ℕ) (le : η*β^k ≤ 1/L) : Accept f g x (z k) (η*β^k) := by
    apply (descent cv df lip hx (hz k)).trans
    apply add_le_add_right
    rw [le_div_iff₀ (by positivity : 0 < 2*(η*β^k))]
    rw [le_div_iff₀ hL] at le
    linarith [mul_le_mul_of_nonneg_right le (sq_nonneg ‖z k-x‖)]
  have existsGood : ∃ k : ℕ, Accept f g x (z k) (η*β^k) := by
    have t := (tendsto_pow_atTop_nhds_zero_of_lt_one p.le u).const_mul η
    rw [mul_zero] at t
    obtain ⟨k,hk⟩ := (t.eventually (gt_mem_nhds (by positivity : (0:ℝ) < 1/L))).exists
    exact ⟨k,small k hk.le⟩
  let k := Nat.find existsGood
  refine ⟨k,Nat.find_spec existsGood,fun j hj => Nat.find_min existsGood hj,?_,
    mul_le_of_le_one_right e.le (pow_le_one₀ p.le u.le)⟩
  cases hk : k with
  | zero => simp
  | succ j =>
    have h : 1/L < η*β^j := by
      by_contra! a
      exact Nat.find_min existsGood (show j < k by omega) (small j a)
    apply (min_le_right _ _).trans
    rw [pow_succ,← mul_assoc,show β/L = 1/L*β by ring]
    exact mul_le_mul_of_nonneg_right h.le p.le
end Signaling.Projected
