import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Costs are minimized by the informed player. IsGLB and IsLUB avoid any
convention for an empty or unbounded set of deviations. -/
namespace Signaling
open Set

noncomputable def exploit (B L : ℝ) : ℝ := (B-L)/2

theorem gap_identity (J L B : ℝ) :
    (J-L)+(B-J) = B-L ∧ ((J-L)+(B-J))/2 = exploit B L := by
  unfold exploit
  constructor <;> ring

/-- Section 8.1. The two searches need only return feasible deviations. -/
theorem approximate_exploitability {A D : Set ℝ} {L B l b : ℝ}
    (hL : IsGLB A L) (hB : IsLUB D B) (hl : l ∈ A) (hb : b ∈ D) :
    exploit b l ≤ exploit B L ∧
    exploit B L - exploit b l = ((B-b)+(l-L))/2 := by
  unfold exploit
  constructor
  · linarith [hL.1 hl, hB.1 hb]
  · ring

theorem numerical_P1 {A : Set ℝ} {L l : ℝ}
    (hL : IsGLB A L) (hl : l ∈ A) (B : ℝ) : exploit B l ≤ exploit B L := by
  unfold exploit
  linarith [hL.1 hl]

/-- Theorem 6.1 in normal form. P2's primal strategies may condition on
the current draw. 'ignore' embeds the simultaneous strategies by discarding
that extra information. The lower strategy is fixed across P1 deviations. -/
theorem strategy_gap {P Q R : Type*} (pay : P → Q → ℝ) (ordered : P → R → ℝ)
    (ignore : Q → R) (agree : ∀ p q, ordered p (ignore q) = pay p q)
    (pi : P) (rho : Q) (worst : P → ℝ) (U L B cap : ℝ)
    (response : ∀ p, IsLUB (range (ordered p)) (worst p))
    (value : IsGLB (range worst) U)
    (lower : IsGLB (range (fun p => pay p rho)) L)
    (upper : ∀ r, ordered pi r ≤ cap)
    (sim : IsLUB (range (pay pi)) B) :
    L ≤ U ∧ U ≤ cap ∧
    (pay pi rho - L) + (B - pay pi rho) ≤ cap - L ∧
    (∀ p, pay pi rho - pay p rho ≤ cap - L) ∧
    (∀ q, pay pi q - pay pi rho ≤ cap - L) := by
  have lo (p : P) : L ≤ pay p rho := lower.1 ⟨p, rfl⟩
  have hi (q : Q) : pay pi q ≤ cap := by
    rw [← agree]; exact upper _
  refine ⟨value.2 ?_, (value.1 ⟨pi, rfl⟩).trans ((response pi).2 ?_), ?_, ?_, ?_⟩
  · rintro _ ⟨p, rfl⟩
    exact (lo p).trans ((response p).1 ⟨ignore rho, agree p rho⟩)
  · rintro _ ⟨r, rfl⟩; exact upper r
  · have hb : B ≤ cap := by
      apply sim.2
      rintro _ ⟨q, rfl⟩; exact hi q
    linarith
  · intro p; exact sub_le_sub (hi rho) (lo p)
  · intro q; exact sub_le_sub (hi q) (lo pi)
end Signaling
