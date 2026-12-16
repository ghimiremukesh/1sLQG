import Signaling.Moments

noncomputable section
namespace Signaling
open MeasureTheory Set
open scoped RealInnerProductSpace
variable {I Z : Type} [Fintype I]

/-- Even if a type could run its cost to minus infinity, a finite
joint guarantee against all type-dependent tests rules that out. -/
theorem split_floor [Zero Z] (p : I → ℝ) (hp : ∀ i, 0 < p i)
    (F : I → Z → ℝ) (l : ℝ)
    (safe : ∀ w : I → Z, l ≤ prior p (fun i => F i (w i))) :
    ∃ c, l ≤ prior p c ∧ ∀ i z, c i ≤ F i z := by
  classical
  let c := fun i => sInf (range (F i))
  have glb (i : I) : IsGLB (range (F i)) (c i) := by
    refine isGLB_csInf (range_nonempty _) ?_
    let a := ∑ j ∈ Finset.univ.erase i, p j * F j 0
    refine ⟨(l-a)/p i,?_⟩
    rintro _ ⟨z,rfl⟩
    have h := safe (Function.update (0 : I → Z) i z)
    simp only [prior] at h
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Function.update_self] at h
    have e : (∑ j ∈ Finset.univ.erase i, p j * F j (Function.update (0 : I → Z) i z j)) = a := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [Function.update_of_ne (Finset.mem_erase.mp hj).1]; rfl
    rw [e] at h
    rw [div_le_iff₀ (hp i),mul_comm]
    linarith
  have aux (s : Finset I) (w : I → Z) :
      l ≤ prior p (fun i => if i ∈ s then c i else F i (w i)) := by
    induction s using Finset.induction_on generalizing w with
    | empty => simpa using safe w
    | @insert i s hi ih =>
      let a := ∑ j ∈ Finset.univ.erase i, p j * (if j ∈ s then c j else F j (w j))
      have step : (l-a)/p i ≤ c i := by
        apply (glb i).2
        rintro _ ⟨z,rfl⟩
        have h := ih (Function.update w i z)
        simp only [prior] at h
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i),ite_eq_right hi,Function.update_self] at h
        have e : (∑ j ∈ Finset.univ.erase i, p j *
            (if j ∈ s then c j else F j (Function.update w i z j))) = a := by
          apply Finset.sum_congr rfl
          intro j hj
          rw [Function.update_of_ne (Finset.mem_erase.mp hj).1]
        rw [e] at h
        rw [div_le_iff₀ (hp i),mul_comm]; linarith
      simp only [prior]
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i),ite_eq_left (Finset.mem_insert_self ..)]
      have e : (∑ j ∈ Finset.univ.erase i, p j *
          (if j ∈ insert i s then c j else F j (w j))) = a := by
        apply Finset.sum_congr rfl
        intro j hj
        simp [(Finset.mem_erase.mp hj).1]
      rw [e]
      rw [div_le_iff₀ (hp i)] at step
      linarith
  exact ⟨c,by simpa using aux Finset.univ 0,fun i z => (glb i).1 (mem_range_self _)⟩

variable {n : ℕ} {A B X : Type}
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup A] [NormedSpace ℝ A] [FiniteDimensional ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ B]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B]
    (D : Seq n B →ₗ[ℝ] Seq n A) (U : Seq n A →ₗ[ℝ] X) (V : Seq n B →ₗ[ℝ] X)
    (q : I → Quad X)

/-- Necessary tests of a randomized strategy. The underlying seed
space and distribution can differ between strategies. -/
def Tested (l : ℝ) (p : I → ℝ) : Prop :=
  ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ)
    (R : Ω → Seq n A → Seq n B),
    (∀ ω, Causal (R ω)) ∧ Measurable (Function.uncurry R) ∧
    (∀ w, MemLp (fun ω => closeLoop (R ω) D w) 2 μ) ∧
    ∀ w : I → Seq n A, l ≤ prior p (fun i => ∫ ω,
      let v := closeLoop (R ω) D (w i)
      (q i).val (U (w i + D v) + V v) ∂μ)

theorem test_viable (hd : Causal D)
    (neg : ∀ i d, ⟪U (D d)+V d,(q i).P (U (D d)+V d)⟫ ≤ 0)
    (p : I → ℝ) (hp : ∀ i, 0 < p i) {l : ℝ} (h : Tested D U V q l p) :
    ∃ c : I → ℝ, l ≤ prior p c ∧
      Viable (fun c w v => ∀ i, c i ≤ (q i).val (U w + (U.comp D + V) v)) c := by
  obtain ⟨Ω,m,μ,prob,R,hr,hm,hi,safe⟩ := h
  let F := fun i w => ∫ ω,
    (q i).val (U (w + D (closeLoop (R ω) D w)) + V (closeLoop (R ω) D w)) ∂μ
  obtain ⟨c,hc,hf⟩ := split_floor p hp F l safe
  obtain ⟨f,_,cf,sec⟩ := common_correction (μ := μ) D hd R hr hm U V q c neg
    (fun w => (hi w).integrable (by norm_num))
    (fun i w => quadratic_integrable (q i)
      ((((memLp_const w).add ((hi w).continuousLinearMap_comp D.toContinuousLinearMap)).continuousLinearMap_comp U.toContinuousLinearMap).add
        ((hi w).continuousLinearMap_comp V.toContinuousLinearMap))) hf
  refine ⟨c,hc,closeLoop f D,close_causal cf hd,fun w i => ?_⟩
  have b := sec i (w + D (closeLoop f D w))
  rw [← close_eq cf hd w,map_add,add_assoc] at b
  exact b

/-- Strict part of Theorem 8.1. The upper bound even applies to policies
tested only against fixed corrected plans. The selected physical feedback
works pathwise against every input and preserves second moments. -/
theorem one_atomic [Nonempty I] (hd : Causal D)
    (neg : ∀ i d, d ≠ 0 → ⟪U (D d)+V d,(q i).P (U (D d)+V d)⟫ < 0)
    (p : I → ℝ) (hp : ∀ i, 0 < p i)
    (ne : ∃ l, Tested D U V q l p) :
    ∃ (c : I → ℝ) (f : Seq n A → Seq n B), Measurable f ∧ Causal f ∧
      (∀ u i, c i ≤ (q i).val (U u + V (f u))) ∧
      (∀ (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
        (u : Ω → Seq n A), MemLp u 2 μ → MemLp (f ∘ u) 2 μ) ∧
      IsGreatest {l | Tested D U V q l p} (prior p c) := by
  let T := U.comp D + V
  have weak (i : I) (d : Seq n B) : ⟪U (D d)+V d,(q i).P (U (D d)+V d)⟫ ≤ 0 := by
    by_cases e : d = 0
    · simp [e]
    exact (neg i d e).le
  obtain ⟨l,h⟩ := ne
  obtain ⟨c₀,_,h₀⟩ := test_viable D U V q hd weak p hp h
  obtain ⟨c,g,mg,cg,sec,opt⟩ := attain U T q p hp neg ⟨c₀,h₀⟩
  let back := -D.toContinuousLinearMap
  have cb : Causal back := by
    intro x y i h
    change -(D x i) = -(D y i)
    rw [hd x y i h]
  let f := closeLoop g back
  have mf : Measurable f := by
    have mc := close_measurable (Ω := Unit) (f := fun _ => g)
      (mg.comp measurable_snd) back.continuous.measurable
    exact mc.comp (measurable_id.prodMk (measurable_const (a := ())))
  have cf : Causal f := close_causal cg cb
  have physical (u) (i) : c i ≤ (q i).val (U u + V (f u)) := by
    have eq : f u = g (u + back (f u)) := close_eq cg cb u
    have hh := sec (u + back (f u)) i
    rw [← eq] at hh
    have e : back (f u) = -(D (f u)) := rfl
    simp only [T,e,LinearMap.add_apply,LinearMap.comp_apply,map_add,map_neg] at hh
    rwa [show U u + -U (D (f u)) + (U (D (f u)) + V (f u)) = U u + V (f u)
      by abel] at hh
  refine ⟨c,f,mf,cf,physical,?_,?_,?_⟩
  · intro Ω m μ prob u hu
    let i := Classical.arbitrary I
    exact loop_moment g back (fun _ hw =>
      floor_moment (q i) U T (neg i) g mg (c i) (fun w => sec w i) hw) u hu
  · refine ⟨Unit,inferInstance,Measure.dirac (),inferInstance,fun _ => f,
      fun _ => cf,mf.comp measurable_snd,fun w => memLp_const _,fun w => ?_⟩
    apply Finset.sum_le_sum
    intro i _
    apply mul_le_mul_of_nonneg_left _ (hp i).le
    simp only [integral_const,probReal_univ,one_smul]
    have a := physical (w i + D (closeLoop f D (w i))) i
    rw [← close_eq cf hd (w i)] at a
    exact a
  · intro b hb
    obtain ⟨d,le,v⟩ := test_viable D U V q hd weak p hp hb
    exact le.trans (opt d v)

omit [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B] in
/-- Expected payoff for arbitrary compatible adaptive inputs. -/
theorem adaptive_floor {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (p : I → ℝ) (hp : ∀ i, 0 ≤ p i) (c : I → ℝ)
    (f : Seq n A → Seq n B) (secure : ∀ u i, c i ≤ (q i).val (U u + V (f u)))
    (u : I → Ω → Seq n A) (hu : ∀ i, MemLp (u i) 2 μ)
    (hv : ∀ i, MemLp (f ∘ u i) 2 μ) :
    prior p c ≤ prior p (fun i => ∫ ω, (q i).val (U (u i ω) + V (f (u i ω))) ∂μ) := by
  apply Finset.sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (hp i)
  exact integrate_guarantee (quadratic_integrable (q i)
    (((hu i).continuousLinearMap_comp U.toContinuousLinearMap).add
      ((hv i).continuousLinearMap_comp V.toContinuousLinearMap))) (fun ω => secure (u i ω) i)
end Signaling
