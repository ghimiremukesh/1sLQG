import Signaling.Attainment
import Mathlib.MeasureTheory.Function.L2Space

noncomputable section
namespace Signaling
open MeasureTheory
open scoped RealInnerProductSpace

variable {Ω X Y Z : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [FiniteDimensional ℝ Y]
    [NormedAddCommGroup Z] [NormedSpace ℝ Z] [FiniteDimensional ℝ Z]

theorem quadratic_integrable (q : Quad X) {x : Ω → X} (hx : MemLp x 2 μ) :
    Integrable (fun ω => q.val (x ω)) μ := by
  have hp : MemLp (fun ω => q.P (x ω)) 2 μ :=
    hx.continuousLinearMap_comp q.P.toContinuousLinearMap
  have hi : Integrable (fun ω => ⟪x ω,q.P (x ω)⟫) μ :=
    (hx.norm.integrable_mul hp.norm).mono'
      (hx.aestronglyMeasurable.inner hp.aestronglyMeasurable)
      (Filter.Eventually.of_forall fun ω => norm_inner_le_norm _ _)
  exact ((hi.div_const 2).add ((hx.integrable (by norm_num)).inner_const q.r)).add
    (integrable_const q.c)

variable [MeasurableSpace Y] [BorelSpace Y] [MeasurableSpace Z] [BorelSpace Z]

/-- A measurable response meeting the floor under strict curvature
takes square-integrable inputs to square-integrable outputs. -/
theorem floor_moment (q : Quad X) (U : Z →ₗ[ℝ] X) (T : Y →ₗ[ℝ] X)
    (neg : ∀ d ≠ 0, ⟪T d,q.P (T d)⟫ < 0)
    (f : Z → Y) (hm : Measurable f) (c : ℝ)
    (secure : ∀ w, c ≤ q.val (U w + T (f w)))
    {w : Ω → Z} (hw : MemLp w 2 μ) : MemLp (f ∘ w) 2 μ := by
  obtain ⟨a,G,ha,_,bound,b,t,form⟩ := coercive q T neg
  have hu : MemLp (U ∘ w) 2 μ := hw.continuousLinearMap_comp U.toContinuousLinearMap
  have hp : MemLp (fun ω => q.P (U (w ω)) + q.r) 2 μ :=
    (hu.continuousLinearMap_comp q.P.toContinuousLinearMap).add (memLp_const q.r)
  have hn := hp.norm.const_mul b
  have hi : Integrable (fun ω => G (U (w ω))) μ := by
    simp only [form,pow_two]
    exact (quadratic_integrable q hu).add ((hn.integrable_mul hn).div_const t)
  have hm' := (hm.comp_aemeasurable hw.aestronglyMeasurable.aemeasurable).aestronglyMeasurable
  apply (memLp_two_iff_integrable_sq_norm hm').mpr
  apply ((hi.sub (integrable_const c)).div_const a).mono' (by simp only [pow_two]; exact hm'.norm.mul hm'.norm)
  apply Filter.Eventually.of_forall
  intro ω
  simp only [Function.comp_apply,Real.norm_eq_abs,abs_of_nonneg (sq_nonneg ‖f (w ω)‖),Pi.sub_apply]
  rw [le_div_iff₀ ha]
  linarith [secure (w ω),bound (U (w ω)) (f (w ω))]

variable {n : ℕ}

omit [MeasurableSpace Y] [BorelSpace Y] [MeasurableSpace Z] [BorelSpace Z]
    [FiniteDimensional ℝ Y] [FiniteDimensional ℝ Z] in
theorem loop_moment (f : Seq n Z → Seq n Y)
    (D : Seq n Y →L[ℝ] Seq n Z)
    (hf : ∀ x : Ω → Seq n Z, MemLp x 2 μ → MemLp (f ∘ x) 2 μ)
    (u : Ω → Seq n Z) (hu : MemLp u 2 μ) :
    MemLp (closeLoop f D ∘ u) 2 μ := by
  have step (k : ℕ) : MemLp (fun ω => drive f D (u ω) k) 2 μ := by
    induction k with
    | zero => exact memLp_const 0
    | succ k ih => exact hf _ (hu.add (ih.continuousLinearMap_comp D))
  exact step n
end Signaling
