import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Analysis.Convex.Integral

noncomputable section
namespace Signaling.Example

theorem no_correction (d b : ℝ) (hb : 0 ≤ b) :
    ¬ ((d-1)^2-1/2+b ≤ 0 ∧ (d+1)^2-1/2+b ≤ 0) := by
  rintro ⟨h,k⟩
  nlinarith [sq_nonneg d]

def two (t x y a b : ℝ) := x^2+(y-t*a)^2-a^2/2-b^2

theorem zero_saddle (t x y a b : ℝ) :
    two t 0 (t*a) a b ≤ 0 ∧ 0 ≤ two t x y 0 0 := by
  unfold two
  constructor <;> nlinarith [sq_nonneg x,sq_nonneg y,sq_nonneg a,sq_nonneg b]

def J (t x y z w b a d h : ℝ) :=
  x^2+t*(x+a)+y^2+w^2-b^2-d^2+(z-t*a)^2-a^2/2-(h-t)^2

theorem from_running (t x y z w b a d h : ℝ) (ht : t^2 = 1) :
    x^2+y^2+z^2+w^2-(b^2+a^2+d^2+h^2) +
      (t*(x+a+2*h)-2*t*a*z+3*a^2/2-1) = J t x y z w b a d h := by
  unfold J
  linarith [congrArg (fun r => r*a^2) ht]

theorem known_type (t x y z w b a d h : ℝ) :
    J t x y z w b a d h =
      (x+t/2)^2 - t^2/4 + t^2/2 - (a-t)^2/2 +
      y^2+w^2-b^2-d^2+(z-t*a)^2-(h-t)^2 := by
  unfold J; ring

def clamp (x : ℝ) := max (-1) (min 1 x)
def prob (x : ℝ) := (1-clamp x)/2

theorem clamp_mem (x : ℝ) : -1 ≤ clamp x ∧ clamp x ≤ 1 :=
  ⟨le_max_left ..,max_le (by norm_num) (min_le_left ..)⟩

theorem prob_mem (x : ℝ) : 0 ≤ prob x ∧ 0 ≤ 1-prob x := by
  unfold prob
  constructor <;> linarith [(clamp_mem x).1,(clamp_mem x).2]

theorem baseline (t x : ℝ) (ht : t = 1 ∨ t = -1) :
    0 ≤ x^2 + t*(x-clamp x) := by
  unfold clamp
  rcases ht with rfl | rfl <;> cases le_total x 1 with
  | inl h =>
    rw [min_eq_right h]
    rcases le_total x (-1) with l | l
    · rw [max_eq_left l]; nlinarith [sq_nonneg (x+1),sq_nonneg (x-1)]
    · rw [max_eq_right l]; nlinarith [sq_nonneg x]
  | inr h =>
    rw [min_eq_left h,max_eq_right (by norm_num : (-1:ℝ) ≤ 1)]
    nlinarith [sq_nonneg (x-1)]

/-- The two continuation controls can depend on the coin and, in lower
play, even on the last announced action. -/
theorem mix (t x yp zp wp hp ym zm wm hm ε : ℝ) (ht : t = 1 ∨ t = -1)
    (plus : (hp-t)^2 ≤ (zp-t)^2+ε) (minus : (hm-t)^2 ≤ (-zm-t)^2+ε) :
    -1/2-ε ≤ prob x * J t x yp zp wp 0 1 0 hp +
      (1-prob x) * J t x ym zm wm 0 (-1) 0 hm := by
  have a : x^2+t*(x+1)-1/2-ε ≤ J t x yp zp wp 0 1 0 hp := by
    unfold J; nlinarith [sq_nonneg yp,sq_nonneg wp]
  have b : x^2+t*(x-1)-1/2-ε ≤ J t x ym zm wm 0 (-1) 0 hm := by
    unfold J; nlinarith [sq_nonneg ym,sq_nonneg wm]
  apply le_trans _ (add_le_add (mul_le_mul_of_nonneg_left a (prob_mem x).1)
    (mul_le_mul_of_nonneg_left b (prob_mem x).2))
  unfold prob
  linarith [baseline t x ht]

theorem two_atoms (t x yp zp wp ym zm wm : ℝ) (ht : t = 1 ∨ t = -1) :
    -1/2 ≤ prob x * J t x yp zp wp 0 1 0 zp +
      (1-prob x) * J t x ym zm wm 0 (-1) 0 (-zm) := by
  simpa using mix t x yp zp wp zp ym zm wm (-zm) 0 ht (by simp) (by simp)

theorem pooling (b a d h : ℝ) :
    (J 1 0 0 0 0 b a d h + J (-1) 0 0 0 0 b a d h)/2 =
      a^2/2-1-b^2-d^2-h^2 := by unfold J; ring

theorem reveal (a b d hp hm zp zm ε : ℝ) (ep : (zp-a)^2 ≤ ε)
    (em : (zm+a)^2 ≤ ε) :
    (J 1 0 0 zp 0 b a d hp + J (-1) 0 0 zm 0 b a d hm)/2 ≤ -a^2/2+ε := by
  unfold J
  linarith [sq_nonneg b,sq_nonneg d,sq_nonneg (hp-1),sq_nonneg (hm+1)]

/-- Along u₁ = 0, an arbitrary deterministic policy is fully described
by these four functions of the earlier inputs, with no type argument. -/
structure Reply where
  b : ℝ
  a : ℝ → ℝ
  d : ℝ → ℝ
  h : ℝ → ℝ → ℝ

def pay (r : Reply) (t x z : ℝ) := J t x 0 z 0 r.b (r.a x) (r.d x) (r.h x z)
def threshold (a : ℝ) := if |a| ≤ 1 then 0 else a

theorem p1_upper (r : Reply) :
    (pay r 1 0 (threshold (r.a 0)) + pay r (-1) 0 (-threshold (r.a 0)))/2 ≤ -1/2 := by
  unfold threshold pay
  split
  next h =>
    rw [neg_zero,pooling]
    obtain ⟨l,u⟩ := abs_le.mp h
    nlinarith [sq_nonneg r.b,sq_nonneg (r.d 0),sq_nonneg (r.h 0 0)]
  next h =>
    apply le_trans (reveal _ _ _ _ _ _ _ 0 (by simp) (by simp))
    rcases lt_abs.mp (lt_of_not_ge h) with a | a <;> nlinarith

theorem deterministic_gap (r : Reply) :
    ∃ xp zp xm zm, (pay r 1 xp zp + pay r (-1) xm zm)/2 ≤ -211/400 := by
  by_cases h : |r.a 0| ≤ 9/10
  · refine ⟨0,0,0,0,?_⟩
    unfold pay
    rw [pooling]
    obtain ⟨l,u⟩ := abs_le.mp h
    nlinarith [sq_nonneg r.b,sq_nonneg (r.d 0),sq_nonneg (r.h 0 0)]
  have upper (t x : ℝ) : pay r t x (t*r.a x) ≤ x^2+t*(x+r.a x)-(r.a x)^2/2 := by
    unfold pay J
    nlinarith [sq_nonneg r.b,sq_nonneg (r.d x),sq_nonneg (r.h x (t*r.a x)-t)]
  rcases lt_abs.mp (lt_of_not_ge h) with a | a
  · refine ⟨-1/2,1*r.a (-1/2),0,(-1)*r.a 0,?_⟩
    nlinarith [upper 1 (-1/2),upper (-1) 0,sq_nonneg (r.a (-1/2)-1)]
  · refine ⟨0,1*r.a 0,1/2,(-1)*r.a (1/2),?_⟩
    nlinarith [upper 1 0,upper (-1) (1/2),sq_nonneg (r.a (1/2)+1)]
end Signaling.Example
