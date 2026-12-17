import Signaling.Causality
import Signaling.Closure
import Mathlib.Tactic.Module

noncomputable section
namespace Signaling
open MeasureTheory
open scoped RealInnerProductSpace

variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y]

theorem corrected_concave (q : Quad X) (T : Y →ₗ[ℝ] X)
    (neg : ∀ d, ⟪T d,q.P (T d)⟫ ≤ 0) (w : X) :
    ConcaveOn ℝ Set.univ (fun v => q.val (w + T v)) := by
  refine ⟨convex_univ,?_⟩
  intro x _ y _ a b ha hb hab
  have nonpos := mul_nonpos_of_nonneg_of_nonpos (mul_nonneg ha hb) (neg (x-y))
  have eq : w + T (a • x + b • y) = a • (w + T x) + b • (w + T y) := by
    rw [map_add,map_smul,map_smul,smul_add,smul_add]
    calc
      _ = (a+b) • w + (a • T x + b • T y) := by rw [hab, one_smul]
      _ = _ := by rw [add_smul]; abel
  change a * q.val (w + T x) + b * q.val (w + T y) ≤ q.val _
  rw [eq]
  have diff : T (x-y) = (w+T x) - (w+T y) := by rw [map_sub]; abel
  rw [diff] at nonpos
  have bh : b = 1-a := by linarith
  rw [bh] at nonpos ⊢
  simp only [Quad.val, cost, map_sub, inner_sub_left, inner_sub_right, map_add,
    map_smul, inner_add_left, inner_add_right, real_inner_smul_left,
    real_inner_smul_right] at nonpos ⊢
  linarith only [nonpos]

variable {n : ℕ} {A B Ω I : Type*}
    [NormedAddCommGroup A] [NormedSpace ℝ A] [FiniteDimensional ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ B]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B]
    [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    [FiniteDimensional ℝ X]

/-- The random policy receives the physical input string, never W or the type.
The two integrability conditions are precisely those needed to take means of
controls and quadratic costs under the fixed-plan test. -/
theorem common_correction
    (D : Seq n B →ₗ[ℝ] Seq n A) (hd : Causal D)
    (R : Ω → Seq n A → Seq n B)
    (hr : ∀ ω, Causal (R ω)) (hm : Measurable (Function.uncurry R))
    (U : Seq n A →ₗ[ℝ] X) (V : Seq n B →ₗ[ℝ] X)
    (q : I → Quad X) (floor : I → ℝ)
    (neg : ∀ i d, ⟪U (D d)+V d,(q i).P (U (D d)+V d)⟫ ≤ 0)
    (hi : ∀ w, Integrable (fun ω => closeLoop (R ω) D w) μ)
    (hj : ∀ i w, Integrable (fun ω =>
      let v := closeLoop (R ω) D w
      (q i).val (U (w + D v) + V v)) μ)
    (secure : ∀ i w, floor i ≤ ∫ ω,
      (q i).val (U (w + D (closeLoop (R ω) D w)) + V (closeLoop (R ω) D w)) ∂μ) :
    ∃ f : Seq n A → Seq n B, Measurable f ∧ Causal f ∧
      ∀ i u, floor i ≤ (q i).val (U u + V (f u)) := by
  let T := U.comp D + V
  let draw := fun w ω => closeLoop (R ω) D w
  let avg := fun w => ∫ ω, draw w ω ∂μ
  have hc : Causal avg :=
    mean_causal (R := fun ω => closeLoop (R ω) D) (fun ω => close_causal (hr ω) hd) hi
  have mdraw : Measurable (Function.uncurry draw) :=
    close_measurable hm D.continuous_of_finiteDimensional.measurable
  have mavg : Measurable avg :=
    (StronglyMeasurable.integral_prod_right (ν := μ) (f := draw)
      mdraw.stronglyMeasurable).measurable
  let back := fun v => -(D v)
  have hb : Causal back := by
    intro x y i h
    simp only [back, Pi.neg_apply, hd x y i h]
  have mb : Measurable back := D.continuous_of_finiteDimensional.neg.measurable
  have mf : Measurable (closeLoop avg back) := by
    have mc := close_measurable (Ω := Unit) (f := fun _ => avg)
      (mavg.comp measurable_snd) mb
    exact mc.comp (measurable_id.prodMk (measurable_const (a := ())))
  refine ⟨closeLoop avg back,mf,close_causal hc hb,?_⟩
  intro i u
  let v := closeLoop avg back u
  let w := u + back v
  have hv : v = avg w := close_eq hc hb u
  let g := fun y => (q i).val (U w + T y)
  have identity (y) : g y = (q i).val (U (w + D y) + V y) := by
    simp only [g,T,LinearMap.add_apply,LinearMap.comp_apply,map_add,add_assoc]
  have cg : Continuous g := by
    have c := T.continuous_of_finiteDimensional
    have p := (q i).P.continuous_of_finiteDimensional
    unfold g Quad.val cost
    fun_prop
  have ig : Integrable (g ∘ draw w) μ := by
    simp only [Function.comp_def,identity]
    exact hj i w
  have jensen : (∫ ω, g (draw w ω) ∂μ) ≤ g (avg w) :=
    (corrected_concave (q i) T (neg i) (U w)).le_map_integral cg.continuousOn
      isClosed_univ (Filter.Eventually.of_forall fun _ => Set.mem_univ _) (hi w) ig
  rw [← hv, identity, show w + D v = u by simp [w,back]] at jensen
  simp only [identity] at jensen
  exact (secure i w).trans jensen

/-- A pathwise guarantee survives any compatible adaptive deviation. -/
theorem integrate_guarantee {J : Ω → ℝ} {c : ℝ}
    (hi : Integrable J μ) (bound : ∀ ω, c ≤ J ω) : c ≤ ∫ ω, J ω ∂μ := by
  simpa using integral_mono (integrable_const c) hi (show (fun _ => c) ≤ J from bound)
end Signaling
