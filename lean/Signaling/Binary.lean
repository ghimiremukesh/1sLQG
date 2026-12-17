import Mathlib.Analysis.Convex.Integral
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Signaling.Binary
open Set
abbrev means := Icc (-1 : ℝ) 1

structure Poly where
  a : ℝ
  b : ℝ
  h : ℝ

def Poly.val (q : Poly) (x : ℝ) := q.a + q.b*x + q.h*x^2/2
def Poly.slope (q : Poly) (x : ℝ) := q.b + q.h*x
def Poly.env (q : Poly) : Poly := ⟨q.a + min q.h 0 / 2,q.b,max q.h 0⟩

def avg (m l r : ℝ) := (1-m)/2*l + (1+m)/2*r

theorem avg_le {m l r x y : ℝ} (hm : m ∈ means) (a : l ≤ x) (b : r ≤ y) :
    avg m l r ≤ avg m x y := by
  exact add_le_add (mul_le_mul_of_nonneg_left a (by linarith [hm.2]))
    (mul_le_mul_of_nonneg_left b (by linarith [hm.1]))

theorem avg_const (m x : ℝ) : avg m x x = x := by unfold avg; ring

theorem expansion (q : Poly) (m d : ℝ) :
    q.val (m+d) = q.val m + q.slope m*d + q.h*d^2/2 := by
  unfold Poly.val Poly.slope; ring

theorem support (q : Poly) (h : 0 ≤ q.h) (m s : ℝ) :
    q.val m + q.slope m*(s-m) ≤ q.val s := by
  have a := expansion q m (s-m)
  rw [add_sub_cancel] at a
  linarith [mul_nonneg h (sq_nonneg (s-m))]

theorem convex_poly (q : Poly) (h : 0 ≤ q.h) : ConvexOn ℝ means q.val := by
  refine ⟨convex_Icc _ _,?_⟩
  intro x _ y _ a b ha hb hab
  simp only [smul_eq_mul]
  have d := mul_nonneg (mul_nonneg (mul_nonneg h ha) hb) (sq_nonneg (x-y))
  have e : b = 1-a := by linarith
  rw [e] at d ⊢
  unfold Poly.val
  linarith only [d]

theorem chord (q : Poly) (h : q.h ≤ 0) (m : ℝ) :
    q.env.val m = avg m (q.val (-1)) (q.val 1) := by
  simp only [Poly.env,Poly.val,min_eq_left h,max_eq_right h,avg]
  ring

theorem retained (q : Poly) (h : 0 ≤ q.h) : q.env = q := by
  simp [Poly.env,min_eq_right h,max_eq_left h]

theorem minorant (q : Poly) {m : ℝ} (hm : m ∈ means) : q.env.val m ≤ q.val m := by
  rcases le_total 0 q.h with l | l
  · rw [retained q l]
  rw [chord q l]
  have a : m^2 ≤ 1 := by nlinarith [hm.1,hm.2]
  unfold avg Poly.val
  linarith [mul_le_mul_of_nonpos_left a l]

/-- Order on the closed mean interval only. -/
theorem envelope (q : Poly) (f : ℝ → ℝ) (cf : ConvexOn ℝ means f)
    (le : ∀ m ∈ means, f m ≤ q.val m) (m : ℝ) (hm : m ∈ means) :
    f m ≤ q.env.val m := by
  rcases le_total 0 q.h with l | l
  · rw [retained q l]; exact le _ hm
  rw [chord q l]
  have a : (-1:ℝ) ∈ means := by norm_num [means]
  have b : (1:ℝ) ∈ means := by norm_num [means]
  apply le_trans _ (avg_le hm (le _ a) (le _ b))
  have t := cf.2 a b (show 0 ≤ (1-m)/2 by linarith [hm.2])
    (show 0 ≤ (1+m)/2 by linarith [hm.1]) (by ring)
  simp only [smul_eq_mul,show (1-m)/2*(-1) + (1+m)/2*1 = m by ring] at t
  exact t

theorem directional (a b : ℝ)
    (h : ∀ t : ℝ, 0 < t → t ≤ 1 → 0 ≤ a*t+b*t^2/2) : 0 ≤ a := by
  by_contra! neg
  let t := min 1 (-a/(|b|+1))
  have p : 0 < t := lt_min one_pos (div_pos (neg_pos.mpr neg) (by positivity))
  have l : t ≤ 1 := min_le_left ..
  have e : t*(|b|+1) ≤ -a := (le_div_iff₀ (by positivity)).mp (min_le_right ..)
  have s : a+b*t/2 < 0 := by nlinarith [mul_le_mul_of_nonneg_right (le_abs_self b) p.le]
  nlinarith [mul_neg_of_neg_of_pos s p,h t p l]

theorem along (q : Poly) (m y t : ℝ) :
    q.val (m+t*(y-m)) = q.val m + q.slope m*(y-m)*t + (q.h*(y-m)^2)*t^2/2 := by
  rw [expansion]; ring

/-- Tangency follows directly from the max identity. No differentiability
of the optimizer or interiority of the supporting mean is required. -/
theorem carry (L C : Poly) (hc : 0 ≤ C.h) (l r : ℝ) (m : ℝ) (hm : m ∈ means)
    (dom : ∀ s, C.val s ≤ L.val s) (touch : C.val m = L.val m)
    (best : ∀ s ∈ means, avg s l r - L.val s ≤ avg m l r - L.val m)
    (s : ℝ) (hs : s ∈ means) :
    avg s l r - C.val s ≤ avg m l r - L.val m := by
  have interval (t : ℝ) (p : 0 < t) (u : t ≤ 1) : m+t*(s-m) ∈ means := by
    rw [show m+t*(s-m) = (1-t) • m + t • s by simp only [smul_eq_mul]; ring]
    exact (convex_Icc _ _) hm hs (by linarith) p.le (by ring)
  have diff : C.slope m*(s-m) = L.slope m*(s-m) := by
    have a (y : ℝ) : 0 ≤ L.slope m*(y-m) - C.slope m*(y-m) := by
      apply directional _ ((L.h-C.h)*(y-m)^2)
      intro t ht hu
      have d := dom (m+t*(y-m))
      rw [along,along,touch] at d
      linarith
    have b := a (2*m-s)
    linarith [a s]
  have a : 0 ≤ L.slope m*(s-m) - (avg s l r - avg m l r) := by
    apply directional _ (L.h*(s-m)^2)
    intro t ht hu
    have b := best _ (interval t ht hu)
    rw [along] at b
    unfold avg at *
    linarith
  linarith [support C hc m s]
end Signaling.Binary
