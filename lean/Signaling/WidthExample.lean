import Signaling.Width
import Mathlib.Tactic.FinCases

/-! The three-label obstruction for fixed signaling probabilities.
Here m is a posterior mean in [-1,1], z is its curvature contribution,
and r is the nonnegative cost of the first informed control. -/

noncomputable section
namespace Signaling.Width.Example
open Finset
variable {A : Type} [Fintype A]

def D (m : ℝ) : ℝ := 1 - m^2/4
def z (m : ℝ) : ℝ := m^2 / D m
def excess (m : ℝ) : ℝ := m^2 * (1 - m^2) / (3 * D m)

private theorem denom {m : ℝ} (lo : -1 ≤ m) (hi : m ≤ 1) : 0 < D m := by
  unfold D
  nlinarith [mul_nonneg (sub_nonneg.mpr hi) (show 0 ≤ 1+m by linarith)]

private theorem excess_nn {m : ℝ} (lo : -1 ≤ m) (hi : m ≤ 1) :
    0 ≤ excess m := by
  have unit : 0 ≤ 1-m^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hi) (show 0 ≤ 1+m by linarith)]
  exact div_nonneg (mul_nonneg (sq_nonneg _) unit)
    (mul_pos (by norm_num) (denom lo hi)).le

private theorem support {m : ℝ} (lo : -1 ≤ m) (hi : m ≤ 1) (h : excess m = 0) :
    m = -1 ∨ m = 0 ∨ m = 1 := by
  have hz : m^2 * (1-m^2) = 0 :=
    (div_eq_zero_iff.mp h).resolve_right (mul_ne_zero (by norm_num) (denom lo hi).ne')
  rcases mul_eq_zero.mp hz with hm | hm
  · exact Or.inr (Or.inl (by nlinarith))
  · have t : (m+1)*(m-1) = 0 := by linarith
    rcases mul_eq_zero.mp t with ht|ht
    · exact Or.inl (by linarith)
    · exact Or.inr (Or.inr (by linarith))

/-- Identity isolating the last-stage disclosure penalty. -/
theorem last_edge {m : ℝ} (lo : -1 ≤ m) (hi : m ≤ 1) (a b : ℝ) :
    m^2*(4/3 - 1 / D m) + a*(z m - 2/3) + b*m - a^2 / D m =
    excess m + a*(z m - 2/3) + b*m - a^2 * (1 + z m/4) := by
  have hd := denom lo hi
  unfold excess z
  field_simp
  unfold D
  ring

def payoff (r h t a b : ℝ) := r + a*(t-2/3) + b*h - (6+t)/4*a^2 - b^2/2
def opt (r h t : ℝ) := r + h^2/2 + (t-2/3)^2/(6+t)

/-- The first response can enforce the displayed cost and cannot improve
on it. Its two components are 2(t-2/3)/(6+t) and h. -/
theorem optimize (r h t : ℝ) (ht : 0 ≤ t) :
    IsGreatest (Set.range (fun p : ℝ × ℝ => payoff r h t p.1 p.2)) (opt r h t) := by
  have pos : 0 < 6+t := by linarith
  have eq (a b : ℝ) :
      opt r h t - payoff r h t a b =
        (6+t)/4 * (a-2*(t-2/3)/(6+t))^2 + (b-h)^2/2 := by
    unfold payoff opt
    field_simp
    ring
  constructor
  · refine ⟨(2*(t-2/3)/(6+t), h), ?_⟩
    exact (sub_eq_zero.mp (by simpa using eq (2*(t-2/3)/(6+t)) h)).symm
  · rintro y ⟨⟨a,b⟩,rfl⟩
    apply sub_nonneg.mp
    rw [eq]
    positivity

def value (r : ℝ) (w m : A → ℝ) :=
  opt (r + ∑ i, w i * excess (m i)) (∑ i, w i * m i) (∑ i, w i * z (m i))

def mass (w m : A → ℝ) (a : ℝ) := ∑ i, if m i = a then w i else 0

/-- Any zero-cost distribution must put positive mass on all three
posterior means. This holds with arbitrary finite support and zero weights. -/
theorem forced_masses {r : ℝ} (hr : 0 ≤ r) (w m : A → ℝ)
    (nn : ∀ i, 0 ≤ w i) (unit : ∑ i, w i = 1)
    (lo : ∀ i, -1 ≤ m i) (hi : ∀ i, m i ≤ 1) (zero : value r w m = 0) :
    r = 0 ∧ mass w m (-1) = 1/4 ∧ mass w m 0 = 1/2 ∧ mass w m 1 = 1/4 := by
  have hn (i : A) (_ : i ∈ univ) : 0 ≤ w i * excess (m i) :=
    mul_nonneg (nn i) (excess_nn (lo i) (hi i))
  have tn : 0 ≤ ∑ i, w i * z (m i) := sum_nonneg fun i _ =>
    mul_nonneg (nn i) (div_nonneg (sq_nonneg _) (denom (lo i) (hi i)).le)
  have dn : 0 < 6 + ∑ i, w i * z (m i) := by linarith
  have sq : 0 ≤ (∑ i, w i * m i)^2 / 2 := by positivity
  have tz := div_nonneg (sq_nonneg ((∑ i, w i * z (m i)) - 2/3)) dn.le
  unfold value opt at zero
  have hn' := sum_nonneg hn
  have er : ∑ i, w i * excess (m i) = 0 := by linarith
  have mh : ∑ i, w i * m i = 0 := by nlinarith
  have zt : ((∑ i, w i * z (m i)) - 2/3)^2 / (6 + ∑ i, w i * z (m i)) = 0 := by
    linarith
  have tz' : ∑ i, w i * z (m i) = 2/3 := by
    have := (div_eq_zero_iff.mp zt).resolve_right dn.ne'
    nlinarith
  have decomp (a b c : ℝ) :
      a * mass w m (-1) + b * mass w m 0 + c * mass w m 1 =
        b + (c-a)/2 * 0 + (3*(a+c-2*b)/8) * (2/3) := by
    calc
      _ = ∑ i, (b * w i + (c-a)/2 * (w i * m i) +
          (3*(a+c-2*b)/8) * (w i * z (m i))) := by
        unfold mass
        simp only [mul_sum,← sum_add_distrib]
        apply sum_congr rfl
        intro i h
        rcases mul_eq_zero.mp ((sum_eq_zero_iff_of_nonneg hn).mp er i h) with he|he
        · simp [he]
        rcases support (lo i) (hi i) he with hm|hm|hm <;> norm_num [hm,z,D] <;> ring
      _ = _ := by rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum,
        unit,mh,tz',mul_one]
  exact ⟨by linarith, by linarith [decomp 1 0 0], by linarith [decomp 0 1 0],
    by linarith [decomp 0 0 1]⟩

theorem three_labels {r : ℝ} (hr : 0 ≤ r) (w m : A → ℝ)
    (nn : ∀ i, 0 ≤ w i) (unit : ∑ i, w i = 1)
    (lo : ∀ i, -1 ≤ m i) (hi : ∀ i, m i ≤ 1) (zero : value r w m = 0) :
    3 ≤ (active w).card := by
  obtain ⟨_,hl,hm,hu⟩ := forced_masses hr w m nn unit lo hi zero
  have witness (a : ℝ) (h : 0 < mass w m a) : a ∈ (active w).image m := by
    by_contra out
    apply h.not_ge
    unfold mass
    apply sum_nonpos
    intro i _
    split
    next he =>
      exact le_of_not_gt fun hi => out (mem_image.mpr ⟨i,(mem_active w i).mpr hi,he⟩)
    exact le_rfl
  have hs : ({-1,0,1} : Finset ℝ) ⊆ (active w).image m := by
    intro a ha
    simp only [mem_insert, mem_singleton] at ha
    rcases ha with rfl|rfl|rfl
    · exact witness _ (by linarith)
    · exact witness _ (by linarith)
    · exact witness _ (by linarith)
  have h := (card_le_card hs).trans card_image_le
  norm_num at h
  exact h

/-- Pooling with probability one half and revealing otherwise attains
zero. These three posterior means preserve the equally weighted prior. -/
theorem three_attain :
    ∃ w m : Fin 3 → ℝ, (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1 ∧
      (∀ i, -1 ≤ m i ∧ m i ≤ 1) ∧ ∑ i, w i * m i = 0 ∧ value 0 w m = 0 := by
  let w : Fin 3 → ℝ := fun i => if i = 1 then 1/2 else 1/4
  let m : Fin 3 → ℝ := fun i => (i.val : ℝ) - 1
  refine ⟨w,m,?_,?_,?_,?_,?_⟩
  · intro i
    fin_cases i <;> norm_num [w]
  · norm_num [w, Fin.sum_univ_succ]
  · intro i
    fin_cases i <;> norm_num [m]
  · norm_num [w,m, Fin.sum_univ_succ]
  · norm_num [value,opt,z,D,excess,w,m,Fin.sum_univ_succ]

end Signaling.Width.Example
