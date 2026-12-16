import Signaling.Tracking
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Signaling.Hexner
open Finset

/-- m counts remaining moves, including the current one. The term with
odd numerator 2k+1 is the influence of move 9-k on terminal position. -/
def B (m : ℕ) := (m:ℝ)*(4*(m:ℝ)^2-1)/120000

theorem squared_influence (m : ℕ) :
    ∑ k ∈ range m, (((2*(k:ℝ)+1)/200)^2) = B m := by
  induction m with
  | zero => simp [B]
  | succ m ih =>
    rw [sum_range_succ,ih]
    unfold B
    push_cast; ring

def D (r : ℝ) (m : ℕ) := r/(r+B m)
def gap (s : Fin 10) := D (1/400) (10-s.val) - D (1/100) (9-s.val)

theorem reveal_time :
    gap 5 = -2880/6413 ∧ ∀ s : Fin 10, s ≠ 5 → gap 5 < gap s := by
  constructor
  · norm_num [gap,D,B]
  intro s
  fin_cases s <;> norm_num [gap,D,B]

theorem limits (s : Fin 10) :
    2*((19-2*(s.val:ℝ))/200)/(1/100+B (10-s.val)) < 7 ∧
    (s.val ≥ 5 → (19-2*(s.val:ℝ))/200/(1/400+B 5) < 14) := by
  fin_cases s <;> norm_num [B]

/-- Includes a final residual with delay cost difference zero. -/
theorem innovation_floor (p : Fin 10 → ℝ) (nonnegative : ∀ s, 0 ≤ p s)
    (total : ∑ s, p s ≤ 1) : -2880/6413 ≤ ∑ s, p s * gap s := by
  rw [← reveal_time.1]
  calc
    _ ≤ (∑ s, p s) * gap 5 := by
      simpa using mul_le_mul_of_nonpos_right total
        (show gap 5 ≤ 0 by rw [reveal_time.1]; norm_num)
    _ = _ := Finset.sum_mul ..
    _ ≤ _ := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by
      by_cases h : i = 5
      · rw [h]
      exact (reveal_time.2 i h).le) (nonnegative i)

theorem continuous_min {a b c q : ℝ} (pa : 0 < a) (pb : a < b)
    (pc : 0 < c) (hc : c^2 = a*b) (hq : 0 ≤ q) :
    a/(a+c)-b/(b+c) ≤ a/(a+q)-b/(b+q) := by
  have bp := pa.trans pb
  have id : (a*(b+q)-b*(a+q)) * ((a+c)*(b+c)) -
      (a*(b+c)-b*(a+c)) * ((a+q)*(b+q)) = (b-a)*c*(q-c)^2 := by
    linarith only [congrArg (fun t => (b-a)*(q-c)*t) hc]
  have nonneg := mul_nonneg (mul_nonneg (sub_nonneg.mpr pb.le) pc.le) (sq_nonneg (q-c))
  rw [div_sub_div _ _ (by positivity) (by positivity),
    div_sub_div _ _ (by positivity) (by positivity),div_le_div_iff₀ (by positivity) (by positivity)]
  linarith
end Signaling.Hexner
