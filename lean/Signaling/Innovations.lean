import Signaling.Tracking

noncomputable section
namespace Signaling.Tracking
open scoped RealInnerProductSpace
open Finset Set
variable {X : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X] {n : ℕ}

/-- Information is represented by the subspace of observed L² variables.
Conditional means are characterized by their orthogonal projection property.
At time n append the private type itself to account for the residual. -/
structure Information (θ : X) (n : ℕ) where
  H : ℕ → Submodule ℝ X
  nested : Monotone H
  m : ℕ → X
  know : ∀ k, m k ∈ H k
  project : ∀ k y, y ∈ H k → ⟪y,θ-m k⟫ = 0
  balanced : m 0 = 0
  final : m n = θ

variable {θ : X} (h : Information θ n)
def Information.incr (i : Fin n) := h.m (i.val+1) - h.m i.val

theorem Information.total : θ = ∑ i, h.incr i := by
  have e := Fin.sum_univ_eq_sum_range (fun k => h.m (k+1)-h.m k) n
  rw [Finset.sum_range_sub,h.final,h.balanced,sub_zero] at e
  exact e.symm

theorem Information.observed (i : Fin n) {k : ℕ} (l : i.val < k) :
    h.incr i ∈ h.H k :=
  (h.H k).sub_mem (h.nested l (h.know _)) (h.nested l.le (h.know _))

theorem Information.future (i : Fin n) {k : ℕ} (l : k ≤ i.val) (a : X) (ha : a ∈ h.H k) :
    ⟪a,h.incr i⟫ = 0 := by
  have u := h.project i.val a (h.nested l ha)
  have v := h.project (i.val+1) a (h.nested (by omega : k ≤ i.val+1) ha)
  unfold Information.incr
  rw [inner_sub_right] at u v ⊢
  linarith

theorem Information.orth (i j : Fin n) (ne : i ≠ j) : ⟪h.incr i,h.incr j⟫ = 0 := by
  rcases lt_or_gt_of_ne ne with l | l
  · exact h.future _ le_rfl _ (h.observed _ l)
  · rw [real_inner_comm]; exact h.future _ le_rfl _ (h.observed _ l)

theorem Information.variance : ∑ i, ‖h.incr i‖^2 = ‖θ‖^2 := by
  conv_rhs => rw [← real_inner_self_eq_norm_sq,h.total,sum_inner]
  apply sum_congr rfl
  intro i _
  rw [inner_sum,sum_eq_single i,real_inner_self_eq_norm_sq]
  · exact fun j _ ne => h.orth i j ne.symm
  · simp

variable {K : Type} [Fintype K]

/-- Pick observation time k for P2 and k+1 for P1. The same formula
gives the sharp projection bound and an adapted attaining tracker. -/
theorem Information.optimal (clock : K → ℕ) (b : K → ℝ) (r : ℝ) (hr : 0 < r) :
    let seen := fun k (i : Fin n) => i.val < clock k
    IsLeast (energy r b θ '' {a | ∀ k, a k ∈ h.H (clock k)})
      (∑ i, r / denom seen b r i * ‖h.incr i‖^2) := by
  let seen := fun k (i : Fin n) => i.val < clock k
  have lower := optimum h.incr seen b r hr h.orth θ h.total
  constructor
  · let w := track h.incr seen b r
    have ad (k : K) : w k ∈ h.H (clock k) := by
      apply Submodule.sum_mem
      intro i _
      by_cases a : seen k i
      · exact (h.H _).smul_mem _ (h.observed i a)
      · simp [coeff,a]
    have best : energy r b θ w = ∑ i, r / denom seen b r i * ‖h.incr i‖^2 := by
      have E := h.total.trans (identity h.incr seen b r hr)
      let R := residual h.incr seen b r
      have e : θ = R + ∑ k, b k • w k := E
      have v : ⟪θ,R⟫ = ∑ i, r / denom seen b r i * ‖h.incr i‖^2 := by
        conv_lhs => rw [h.total,sum_inner]
        apply sum_congr rfl
        intro i _
        simp only [R,residual,inner_sum,real_inner_smul_right]
        rw [sum_eq_single i,real_inner_self_eq_norm_sq]
        · exact fun j _ ne => by rw [h.orth _ _ ne.symm,mul_zero]
        · simp
      have a := normal h.incr seen b r (feasible h.incr seen b r h.orth)
      simp only [real_inner_self_eq_norm_sq] at a
      rw [← v,energy]
      conv_lhs => lhs; lhs; arg 1; lhs; rw [e]
      conv_rhs => lhs; rw [e]
      rw [add_sub_cancel_right,inner_add_left,real_inner_self_eq_norm_sq]
      rw [a]
    exact ⟨w,ad,best⟩
  · rintro _ ⟨a,ha,rfl⟩
    exact lower.2 ⟨a,fun k i hi => h.future _ (le_of_not_gt hi) _ (ha k),rfl⟩
end Signaling.Tracking
