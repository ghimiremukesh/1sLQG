import Signaling.Saddle
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Signaling.Tracking
open scoped RealInnerProductSpace
open Finset Set
variable {X K I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [Fintype I] [Fintype K]

/-- Innovations live in a real Hilbert space, for example L². A zero
coefficient means that an innovation has not been observed yet. -/
def energy (r : ℝ) (b : K → ℝ) (θ : X) (a : K → X) :=
  ‖θ - ∑ k, b k • a k‖^2 + r * ∑ k, ‖a k‖^2

def allowed (ξ : I → X) (seen : K → I → Prop) (a : K → X) :=
  ∀ k i, ¬seen k i → ⟪a k,ξ i⟫ = 0

variable (ξ : I → X) (seen : K → I → Prop) [∀ k i, Decidable (seen k i)]
    (b : K → ℝ) (r : ℝ)

def denom (i : I) := r + ∑ k, if seen k i then (b k)^2 else 0
def coeff (k : K) (i : I) := if seen k i then b k / denom seen b r i else 0
def track (k : K) := ∑ i, coeff seen b r k i • ξ i
def residual := ∑ i, (r / denom seen b r i) • ξ i

omit [Fintype I] in
theorem positive (hr : 0 < r) (i : I) : 0 < denom seen b r i := by
  apply add_pos_of_pos_of_nonneg hr
  exact sum_nonneg fun k _ => by split <;> positivity

theorem identity (hr : 0 < r) :
    ∑ i, ξ i = residual ξ seen b r + ∑ k, b k • track ξ seen b r k := by
  unfold track residual
  simp_rw [Finset.smul_sum,smul_smul]
  rw [sum_comm (s := (univ : Finset K)),← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  have a : ∀ k, b k * coeff seen b r k i =
      (if seen k i then b k^2 else 0) / denom seen b r i := by
    intro k; unfold coeff; split <;> ring
  simp_rw [a]
  rw [← sum_smul,← add_smul,← sum_div,← add_div]
  change _ = (denom seen b r i / denom seen b r i) • _
  rw [div_self (positive seen b r hr i).ne',one_smul]

theorem feasible (orth : ∀ i j, i ≠ j → ⟪ξ i,ξ j⟫ = 0) :
    allowed ξ seen (track ξ seen b r) := by
  classical
  intro k i hi
  simp only [track,sum_inner,real_inner_smul_left]
  apply sum_eq_zero
  intro j _
  by_cases h : j = i
  · simp [h,coeff,hi]
  · simp [orth j i h]

theorem normal {a : K → X} (ha : allowed ξ seen a) :
    ⟪∑ k, b k • a k,residual ξ seen b r⟫ =
      r * ∑ k, ⟪a k,track ξ seen b r k⟫ := by
  rw [sum_inner,mul_sum]
  apply sum_congr rfl
  intro k _
  simp only [residual,track,inner_sum,real_inner_smul_left,real_inner_smul_right,mul_sum]
  apply sum_congr rfl
  intro i _
  by_cases h : seen k i
  · simp [coeff,h]; ring
  · simp [coeff,h,ha k i h]

theorem optimum (hr : 0 < r) (orth : ∀ i j, i ≠ j → ⟪ξ i,ξ j⟫ = 0) (θ : X)
    (ht : θ = ∑ i, ξ i) :
    IsLeast (energy r b θ '' {a | allowed ξ seen a})
      (∑ i, r / denom seen b r i * ‖ξ i‖^2) := by
  classical
  let R := residual ξ seen b r
  let w := track ξ seen b r
  have e : θ = R + ∑ k, b k • w k := ht.trans (identity ξ seen b r hr)
  have val : ⟪θ,R⟫ = ∑ i, r / denom seen b r i * ‖ξ i‖^2 := by
    rw [ht,sum_inner]
    apply sum_congr rfl
    intro i _
    simp only [R,residual,inner_sum,real_inner_smul_right]
    rw [sum_eq_single i]
    · rw [real_inner_self_eq_norm_sq]
    · intro j _ h; simp [orth i j h.symm]
    · simp
  rw [← val]
  have ok : allowed ξ seen w := feasible ξ seen b r orth
  have base : ⟪θ,R⟫ = ‖R‖^2 + r * ∑ k, ‖w k‖^2 := by
    rw [e,inner_add_left,real_inner_self_eq_norm_sq]
    have n := normal ξ seen b r ok
    change ⟪∑ k, b k • w k,R⟫ = r * ∑ k, ⟪w k,w k⟫ at n
    simp only [real_inner_self_eq_norm_sq] at n
    rw [n]
  constructor
  · refine ⟨w,ok,?_⟩
    rw [base,energy,e,add_sub_cancel_right]
  rintro _ ⟨a,ha,rfl⟩
  have a₁ := norm_sub_sq_real (θ - ∑ k, b k • a k) R
  rw [inner_sub_left,normal ξ seen b r ha] at a₁
  have a₂ : 0 ≤ ∑ k, (‖a k‖^2-2*⟪a k,w k⟫+‖w k‖^2) :=
    sum_nonneg fun k _ => by rw [← norm_sub_sq_real]; positivity
  rw [sum_add_distrib,sum_sub_distrib,← mul_sum] at a₂
  change ‖θ - ∑ k, b k • a k - R‖^2 =
    ‖θ - ∑ k, b k • a k‖^2-2*(⟪θ,R⟫ - r * ∑ k, ⟪a k,w k⟫)+‖R‖^2 at a₁
  unfold energy
  linarith [sq_nonneg ‖θ - ∑ k, b k • a k - R‖,mul_nonneg hr.le a₂]
end Signaling.Tracking
