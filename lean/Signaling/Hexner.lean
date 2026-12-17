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

/-- Discrete summation by parts with bounded posterior means. -/
theorem partial_response (m a : ℕ → ℝ) (bound : ∀ k, |m k| ≤ 1)
    (pos : 0 ≤ a 0) (inc : Monotone a) (k : ℕ) :
    |∑ i ∈ range k, a i * (m (i+1) - m i)| ≤ 2 * a k := by
  have e (n : ℕ) :
      |(∑ i ∈ range n, a i * (m (i+1) - m i)) - a n*m n| ≤ a n := by
    induction n with
    | zero =>
      simp only [range_zero,sum_empty,zero_sub,abs_neg,abs_mul,abs_of_nonneg pos]
      exact mul_le_of_le_one_right pos (bound 0)
    | succ n ih =>
      have le := inc (Nat.le_succ n)
      rw [sum_range_succ,show ∀ s : ℝ, s+a n*(m (n+1)-m n)-a (n+1)*m (n+1) =
        (s-a n*m n) - (a (n+1)-a n)*m (n+1) by intro; ring]
      apply (abs_sub _ _).trans
      rw [abs_mul,abs_of_nonneg (sub_nonneg.mpr le)]
      linarith [mul_le_of_le_one_right (sub_nonneg.mpr le) (bound (n+1))]
  have le := pos.trans (inc (Nat.zero_le k))
  have h := abs_le.mp (e k)
  have r := mul_le_of_le_one_right le (bound k)
  have t : |a k*m k| ≤ a k := by rwa [abs_mul,abs_of_nonneg le]
  exact abs_le.mpr ⟨by linarith [(abs_le.mp t).1],by linarith [(abs_le.mp t).2]⟩

theorem B_mono : Monotone B := by
  apply monotone_nat_of_le_succ
  intro m
  rw [← squared_influence,← squared_influence,sum_range_succ]
  exact le_add_of_nonneg_right (sq_nonneg _)

theorem posterior_bound (m : ℕ → ℝ) (bound : ∀ k, |m k| ≤ 1) (k : Fin 10) :
    |∑ i ∈ range k.val, ((19-2*(k.val:ℝ))/200)/(1/100+B (9-i)) *
      (m (i+1) - m i)| < 7 := by
  let b := (19-2*(k.val:ℝ))/200
  have p : 0 ≤ b := by
    have h : (k.val:ℝ) ≤ 9 := by exact_mod_cast (show k.val ≤ 9 by omega)
    unfold b; linarith
  have d (n : ℕ) : 0 < 1/100 + B n := by
    have h := B_mono (Nat.zero_le n)
    simp [B] at h ⊢
    linarith
  let a := fun i : ℕ => b / (1/100 + B (10-i))
  have inc : Monotone a := fun i j h => div_le_div_of_nonneg_left p (d _)
    (add_le_add_right (B_mono (Nat.sub_le_sub_left h 10)) _)
  let a' := fun i => a (i+1)
  have aux (s : ℕ) : |∑ i ∈ range s, a' i * (m (i+1) - m i)| ≤ 2 * a s := by
    cases s with
    | zero => simpa using (show 0 ≤ a 0 from div_nonneg p (d _).le)
    | succ n =>
      let cap := fun i => a (min (i+1) (n+1))
      have q := partial_response m cap bound (div_nonneg p (d _).le)
        (fun i j h => inc (min_le_min (Nat.succ_le_succ h) le_rfl)) (n+1)
      have eq : (∑ i ∈ range (n+1), cap i * (m (i+1) - m i)) =
          ∑ i ∈ range (n+1), a' i * (m (i+1) - m i) := by
        apply sum_congr rfl
        intro i hi
        simp only [cap,a',min_eq_left (show i+1 ≤ n+1 from mem_range.mp hi)]
      rw [eq] at q
      simpa [cap] using q
  have h := aux k.val
  simp only [a',a,b,show ∀ i : ℕ, 10-(i+1) = 9-i by intro; omega] at h
  exact h.trans_lt (by rw [← mul_div_assoc]; exact (limits k).1)
end Signaling.Hexner
