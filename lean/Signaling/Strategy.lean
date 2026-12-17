import Signaling.Certificate

noncomputable section
namespace Signaling
open MeasureTheory
open scoped RealInnerProductSpace
variable {X W A B Y I Ω : Type} {n : ℕ}
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [FiniteDimensional ℝ Y]
    [NormedAddCommGroup A] [NormedSpace ℝ A] [FiniteDimensional ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ B]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B]
    (U : Seq n A →ₗ[ℝ] Y) (V : Seq n B →ₗ[ℝ] Y) (q : I → Quad Y)

/-- Weak transfer under exactly the fixed-plan second-moment test. -/
theorem weak_transfer [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (D : Seq n B →ₗ[ℝ] Seq n A) (hd : Causal D)
    (neg : ∀ i v, ⟪U (D v)+V v,(q i).P (U (D v)+V v)⟫ ≤ 0)
    (R : Ω → Seq n A → Seq n B) (hr : ∀ ω, Causal (R ω))
    (hm : Measurable (Function.uncurry R))
    (hi : ∀ w, MemLp (fun ω => closeLoop (R ω) D w) 2 μ)
    (c : I → ℝ)
    (safe : ∀ i w, c i ≤ ∫ ω,
      let v := closeLoop (R ω) D w
      (q i).val (U (w + D v) + V v) ∂μ) :
    ∃ f : Seq n A → Seq n B, Measurable f ∧ Causal f ∧
      ∀ i u, c i ≤ (q i).val (U u + V (f u)) := by
  apply common_correction (μ := μ) D hd R hr hm U V q c neg
    (fun w => (hi w).integrable (by norm_num)) _ safe
  intro i w
  have u := (memLp_const w).add ((hi w).continuousLinearMap_comp D.toContinuousLinearMap)
  exact quadratic_integrable (q i) ((u.continuousLinearMap_comp U.toContinuousLinearMap).add
    ((hi w).continuousLinearMap_comp V.toContinuousLinearMap))

/-- Uniform comparison implies a measurable deterministic security
optimizer. Neither curvature in stacked coordinates nor existence of
any initial security guarantee appears as a hypothesis. -/
theorem uniform_one_atomic [Fintype I] [Nonempty I]
    {s : Players W} {l h : Stage X W} (t : Tower s l h n)
    (c : Channels A B W) (d : Channels B A W)
    (cu : c.e = d.j) (cv : c.j = d.e)
    (rc : LinearMap.range c.j = s.V) (rd : LinearMap.range d.j = s.U)
    (sameA : l.A = h.A) (sameB : l.B = h.B)
    (Q : I → X →ₗ[ℝ] X) (R : I → W →ₗ[ℝ] W)
    (ql : ∀ i, Below (t.a 0).P (Q i)) (qh : ∀ i, Below (Q i) (t.b 0).P)
    (rl : ∀ i, Below l.D (R i)) (rh : ∀ i, Below (R i) h.D)
    (stack : ∀ u v, ∃ x : ℕ → X, x 0 = 0 ∧
      (∀ k : Fin n, x (k.val+1) = h.A (x k.val) + h.B (joint c u v k)) ∧
      ∀ i, ⟪U u + V v,(q i).P (U u + V v)⟫ = variation (Q i) (R i) (joint c u v) x)
    (p : I → ℝ) (hp : ∀ i, 0 < p i) :
    ∃ (D : Seq n B →ₗ[ℝ] Seq n A) (b : I → ℝ) (f : Seq n A → Seq n B),
      Causal D ∧ Measurable f ∧ Causal f ∧
      (∀ u i, b i ≤ (q i).val (U u + V (f u))) ∧
      (∀ (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
        (u : Ω → Seq n A), MemLp u 2 μ → MemLp (f ∘ u) 2 μ) ∧
      IsGreatest {l | Tested D U V q l p} (prior p b) := by
  obtain ⟨⟨D,cd,neg⟩,⟨E,ce,pos⟩⟩ := comparison_directions t c d cu cv rc rd sameA sameB
    U V q Q R ql qh rl rh stack
  obtain ⟨b,f,m,causal,guarantee,moments,optimal⟩ :=
    one_atomic D U V q cd neg p hp (finite_floor D U V q p hp E ce cd pos)
  exact ⟨D,b,f,cd,m,causal,guarantee,moments,optimal⟩
end Signaling
