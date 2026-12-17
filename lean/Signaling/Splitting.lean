import Signaling.Uniform

noncomputable section
namespace Signaling.Splitting
open scoped RealInnerProductSpace
open Set

/-- The covariance identity is valid for indefinite inverse pivots. -/
theorem dispersion {W : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (T : W →ₗ[ℝ] W) (p : ℝ) (x y : W) :
    let z := p • x + (1-p) • y
    (p*⟪x,T x⟫ + (1-p)*⟪y,T y⟫ - ⟪z,T z⟫)/2 =
      p*(1-p)*(⟪x-y,T (x-y)⟫/2) := by
  simp only [map_add,map_smul,map_sub,inner_add_left,inner_add_right,inner_sub_left,
    inner_sub_right,real_inner_smul_left,real_inner_smul_right]
  ring

def var (p : ℝ) := p*(1-p)
theorem nonneg {p : ℝ} (h : p ∈ Icc (0:ℝ) 1) : 0 ≤ var p :=
  mul_nonneg h.1 (sub_nonneg.mpr h.2)

theorem fraction (p s : ℝ) :
    p * var ((1-s)*p+s) + (1-p)*var ((1-s)*p) = (1-s^2)*var p := by
  unfold var; ring

structure Split (p : ℝ) where
  mass : ℝ
  b : ℝ
  c : ℝ
  weight : mass ∈ Icc (0:ℝ) 1
  left : b ∈ Icc (0:ℝ) 1
  right : c ∈ Icc (0:ℝ) 1
  prior : mass*b + (1-mass)*c = p

variable {p : ℝ}

theorem variance (s : Split p) :
    s.mass*var s.b+(1-s.mass)*var s.c ≤ var p := by
  have a : 0 ≤ var s.mass * (s.b-s.c)^2 := mul_nonneg (nonneg s.weight) (sq_nonneg _)
  have h := s.prior
  conv_rhs => rw [← h]
  unfold var at *
  linarith

/-- Excess over the complete-information average. Every branch can
select its own future tree after seeing the posterior. -/
inductive Excess : List ℝ → ℝ → ℝ → Prop
  | leaf (p : ℝ) : Excess [] p 0
  | node {tail : List ℝ} {p x y : ℝ} (s : Split p) (d : ℝ)
      (l : Excess tail s.b x) (r : Excess tail s.c y) :
      Excess (d::tail) p
        (s.mass*(x+var s.b*d) + (1-s.mass)*(y+var s.c*d))

def coeff : List ℝ → ℝ
  | [] => 0
  | d::tail => min 0 (coeff tail + d)

def pool (hp : p ∈ Icc (0:ℝ) 1) : Split p :=
  ⟨1/2,p,p,by norm_num,hp,hp,by ring⟩

def reveal (hp : p ∈ Icc (0:ℝ) 1) : Split p :=
  ⟨p,1,0,hp,by norm_num,by norm_num,by ring⟩

theorem optimal (ds : List ℝ) (hp : p ∈ Icc (0:ℝ) 1) :
    IsLeast {x | Excess ds p x} (var p * coeff ds) := by
  induction ds generalizing p with
  | nil =>
    constructor
    · simp only [coeff,mul_zero]; exact .leaf _
    · intro x h; cases h; simp [coeff]
  | cons d tail ih =>
    rw [coeff]
    constructor
    · rcases le_total (coeff tail+d) 0 with h | h
      · rw [min_eq_right h]
        have a := Excess.node (pool hp) d (ih hp).1 (ih hp).1
        unfold pool at a
        dsimp only at a
        change Excess (d::tail) p _
        convert a using 1
        ring
      · rw [min_eq_left h,mul_zero]
        have a := Excess.node (reveal hp) d (ih (by norm_num : (1:ℝ) ∈ Icc 0 1)).1
          (ih (by norm_num : (0:ℝ) ∈ Icc 0 1)).1
        simpa [reveal,var] using a
    · intro x hx
      cases hx with
      | @node _ _ u v s _ hu hv =>
        have a := mul_le_mul_of_nonneg_left ((ih s.left).2 hu) s.weight.1
        have b := mul_le_mul_of_nonneg_left ((ih s.right).2 hv) (sub_nonneg.mpr s.weight.2)
        rcases le_total (coeff tail+d) 0 with k | k
        · rw [min_eq_right k]
          linarith [mul_le_mul_of_nonpos_right (variance s) k]
        · rw [min_eq_left k,mul_zero]
          have l := mul_nonneg (nonneg s.left) k
          have r := mul_nonneg (nonneg s.right) k
          linarith [mul_nonneg s.weight.1 l,mul_nonneg (sub_nonneg.mpr s.weight.2) r]
end Signaling.Splitting
