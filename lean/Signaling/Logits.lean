import Signaling.Uniform
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Signaling.Logits
open Real Set
variable {I J A : Type} [Fintype I] [Fintype J] [Fintype A] [Nonempty A]
    {C : ℝ}

def soft (z : A → ℝ) (i : A) := exp (z i) / (∑ j, exp (z j))
def retention (C : ℝ) (n : ℕ) := 1 - (n-1:ℝ)/(exp (2*C)+n-1)
def logits (C : ℝ) (p : Row A) (i : A) := log (1+(exp (2*C)-1)*p.p i)-C

theorem sum_pos (z : A → ℝ) : 0 < ∑ j, exp (z j) :=
  Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty

def softRow (z : A → ℝ) : Row A where
  p := soft z
  nonneg := fun i => (div_pos (exp_pos _) (sum_pos z)).le
  total := by unfold soft; rw [← Finset.sum_div, div_self (sum_pos z).ne']

theorem probability_floor (z : A → ℝ) (b : ∀ i, |z i| ≤ C) (i : A) :
    exp (-2*C) / Fintype.card A ≤ soft z i := by
  have card : (0:ℝ) < Fintype.card A := by exact_mod_cast Fintype.card_pos
  have ub : ∑ j, exp (z j) ≤ (Fintype.card A : ℝ)*exp C := by
    simpa using Finset.sum_le_card_nsmul Finset.univ (fun j => exp (z j)) (exp C)
      (fun j _ => exp_le_exp.mpr (abs_le.mp (b j)).2)
  unfold soft
  rw [div_le_div_iff₀ card (sum_pos z)]
  apply (mul_le_mul_of_nonneg_left ub (exp_pos _).le).trans
  rw [← mul_assoc,mul_right_comm,← exp_add,show -2*C+C = -C by ring]
  exact mul_le_mul_of_nonneg_right (exp_le_exp.mpr (abs_le.mp (b i)).1) card.le

theorem smooth_row (hc : 0 < C) (p : Row A) (i : A) :
    |logits C p i| ≤ C ∧
    retention C (Fintype.card A) * p.p i ≤ soft (logits C p) i := by
  let z := exp (2*C)
  have ge : 1 ≤ z := one_le_exp_iff.mpr (by positivity)
  have h (j : A) : 1 ≤ 1+(z-1)*p.p j :=
    le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr ge) (p.nonneg _))
  have le : p.p i ≤ 1 :=
    (Finset.single_le_sum (f := p.p) (fun a _ => p.nonneg a) (Finset.mem_univ i)).trans_eq p.total
  have pos (j : A) := one_pos.trans_le (h j)
  constructor
  · unfold logits
    have a := log_nonneg (h i)
    have b : log (1+(z-1)*p.p i) ≤ 2*C := by
      rw [log_le_iff_le_exp (pos i)]
      change _ ≤ z
      nlinarith
    rw [abs_le]; exact ⟨by linarith,by linarith⟩
  have e (j : A) : exp (logits C p j) = (1+(z-1)*p.p j)/exp C := by
    unfold logits
    rw [exp_sub,exp_log (pos j)]
  have d : ∑ j, exp (logits C p j) = (z+Fintype.card A-1)/exp C := by
    simp_rw [e]
    rw [← Finset.sum_div,Finset.sum_add_distrib,← Finset.mul_sum,p.total]
    simp; ring
  have card : (0:ℝ) < Fintype.card A := by exact_mod_cast Fintype.card_pos
  have dd : 0 < z+Fintype.card A-1 := by linarith
  unfold soft
  rw [d,e,div_div_div_cancel_right₀ (exp_pos _).ne']
  change (1-((Fintype.card A:ℝ)-1)/(z+Fintype.card A-1))*_ ≤ _
  field_simp
  linarith

theorem retained_nonneg (hc : 0 < C) (A : Type) [Fintype A] [Nonempty A] :
    0 ≤ retention C (Fintype.card A) := by
  have card : (0:ℝ) < Fintype.card A := by exact_mod_cast Fintype.card_pos
  have ge : 1 ≤ exp (2*C) := one_le_exp_iff.mpr (by positivity)
  unfold retention
  rw [sub_nonneg,div_le_iff₀ (by linarith)]
  linarith

/-- A path is indexed by j (including its type). The history and action
tables may depend on the full path; they are fixed before smoothing. -/
def mass (n : ℕ) (p : J → ℝ) (row : J → Fin n → I) (act : J → Fin n → A)
    (law : I → Row A) (j : J) := p j * ∏ k, (law (row j k)).p (act j k)

omit [Fintype I] [Fintype J] in
theorem overlap (n : ℕ) (p : J → ℝ) (hp : ∀ j, 0 ≤ p j)
    (row : J → Fin n → I) (act : J → Fin n → A) (law : I → Row A)
    (hc : 0 < C) (j : J) :
    (retention C (Fintype.card A))^n * mass n p row act law j ≤
      mass n p row act (fun i => softRow (logits C (law i))) j := by
  unfold mass
  rw [mul_left_comm]
  apply mul_le_mul_of_nonneg_left _ (hp j)
  have h := Finset.prod_le_prod₀ (s := Finset.univ)
    (fun k _ => mul_nonneg (retained_nonneg hc A) ((law (row j k)).nonneg (act j k)))
    (fun k _ => (smooth_row hc (law (row j k)) (act j k)).2)
  rw [Finset.prod_mul_distrib,Finset.prod_const,Finset.card_univ,Fintype.card_fin] at h
  exact h

theorem variation_bound (a b : J → ℝ) (ha : ∑ j, a j = 1) (hb : ∑ j, b j = 1)
    (na : ∀ j, 0 ≤ a j) (r : ℝ) (le : r ≤ 1) (h : ∀ j, r * a j ≤ b j) :
    ∑ j, |a j - b j| ≤ 2*(1-r) := by
  have one (j) : |a j - b j| ≤ (a j - r*a j)+(b j - r*a j) := by
    have l := mul_le_of_le_one_left (na j) le
    exact abs_le.mpr ⟨by linarith [h j],by linarith [h j]⟩
  apply (Finset.sum_le_sum (fun j _ => one j)).trans
  rw [Finset.sum_add_distrib,Finset.sum_sub_distrib,Finset.sum_sub_distrib,
    ← Finset.mul_sum,ha,hb]
  linarith
end Signaling.Logits
