import Signaling.Elimination
import Signaling.CrossTree

noncomputable section
namespace Signaling.Binary
open Set MeasureTheory
open scoped RealInnerProductSpace
variable {X W U V Ω : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [MeasurableSpace X] [BorelSpace X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [MeasurableSpace W] [BorelSpace W]

/-- The supporting mean is chosen jointly in the public state and both
components of the remaining guarantee, including all endpoint ties. -/
theorem select_mean (q : Quad X) (e : X) :
    ∃ m : X × ℝ × ℝ → ℝ, Measurable m ∧ ∀ x l r,
      m (x,l,r) ∈ means ∧ ∀ s ∈ means,
        avg s l r - (line q e x).val s ≤
          avg (m (x,l,r)) l r - (line q e x).val (m (x,l,r)) := by
  let F := fun (p : X × ℝ × ℝ) s => avg s p.2.1 p.2.2 - q.val (p.1 + s • e)
  let R := fun p s => s ∈ means ∧ ∀ y ∈ means, F p y ≤ F p s
  have pc := q.P.continuous_of_finiteDimensional
  have c : IsClosed {z : (X × ℝ × ℝ) × ℝ | R z.1 z.2} := by
    simp only [R,ofPred_and,ofPred_forall]
    apply IsClosed.inter (isClosed_Icc.preimage continuous_snd)
    apply isClosed_iInter
    intro y
    apply isClosed_iInter
    intro _
    unfold F avg Quad.val cost
    apply isClosed_le <;> fun_prop
  have ne (p) : ∃ s, R p s := by
    have cont : Continuous (F p) := by unfold F avg Quad.val cost; fun_prop
    obtain ⟨s,hs,h⟩ := (isCompact_Icc (a := (-1:ℝ)) (b := 1)).exists_isMaxOn
      ⟨0,by norm_num⟩ cont.continuousOn
    exact ⟨s,hs,fun _ h' => h h'⟩
  obtain ⟨m,mm,h⟩ := closed_selection c ne
  refine ⟨m,mm,fun x l r => ⟨(h _).1,fun s hs => ?_⟩⟩
  rw [line_val,line_val]
  exact (h (x,l,r)).2 s hs

/-- Measurability of either affine control elimination. -/
theorem action {s : Players W} (g : Stage X W) (q : Quad X)
    (st : Strict s (g.H q)) : Measurable (Logits.feedback g q st) := by
  apply Continuous.measurable
  exact ((solver (g.symH q) st).toLinearMap.continuous_of_finiteDimensional.comp
    ((g.F q).continuous_of_finiteDimensional.add continuous_const)).neg

variable {e : X}

theorem executable {s : Players W} (g : Stage X W) (q : Quad X) (st : Strict s (g.H q))
    (e : X) (m : X × ℝ × ℝ → ℝ) (hm : Measurable m) :
    Measurable (fun p : X × ℝ × ℝ => Logits.feedback g q st (p.1 + m p • e)) :=
  (action g q st).comp (measurable_fst.add (hm.smul measurable_const))

theorem informative_response {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V]
    (u : Lift X W e) (v : Lift X V e) (q : Quad X)
    (st : Strict (minPlayer W) (u.toStage.H q)) (t : ℝ) :
    let h := ⟪e,(u.toStage.reduce q st).P e⟫
    Measurable (fun p : X × V × ℝ => Logits.feedback u.toStage q st
      (v.go p.1 p.2.1 + (if h < 0 then t else p.2.2) • e)) := by
  have m : Measurable (fun p : X × V × ℝ => v.go p.1 p.2.1) :=
    (v.A.continuous_of_finiteDimensional.measurable.comp measurable_fst).add
      (v.B.continuous_of_finiteDimensional.measurable.comp measurable_snd.fst)
  apply (action _ _ st).comp
  apply m.add
  apply Measurable.smul _ measurable_const
  by_cases a : ⟪e,(u.toStage.reduce q st).P e⟫ < 0
  · simp only [a,ite_true]; exact measurable_const
  · simp only [a,ite_false]; exact measurable_snd.snd

variable [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {P Q : Type} {J K : P → Q → ℝ} {L : Poly}

/-- Both timings against compatible private seeds. The upper pair observes
the announcement, whereas the lower strategy does not need a fresh u. -/
theorem randomized (game : Rec J K L) (m : ℝ) (hm : m ∈ means) (μ : Measure Ω)
    [IsProbabilityMeasure μ] :
    (∃ p r : P, ∀ g : Ω → Q, Integrable (fun ω => avg m (J p (g ω)) (K r (g ω))) μ →
      (∫ ω, avg m (J p (g ω)) (K r (g ω)) ∂μ) ≤ L.val m) ∧
    (∃ g : Q, ∀ p r : Ω → P, Integrable (fun ω => avg m (J (p ω) g) (K (r ω) g)) μ →
      L.val m ≤ ∫ ω, avg m (J (p ω) g) (K (r ω) g) ∂μ) := by
  obtain ⟨⟨p,r,up⟩,⟨g,lo⟩⟩ := binary_value game m hm
  refine ⟨⟨p,r,fun y h => ?_⟩,⟨g,fun a b h => integrate_guarantee h (fun ω => lo _ _)⟩⟩
  simpa using integral_mono h (integrable_const (L.val m)) (fun ω => up (y ω))

variable [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
    [MeasurableSpace V] [BorelSpace V] (u : Lift X W e) (v : Lift X V e) (q : Quad X)
    (pos : Strict (minPlayer W) (u.toStage.H q))
    (neg : Strict (maxPlayer V) (v.toStage.H (convexify (u.toStage.reduce q pos) e)))

omit [MeasurableSpace X] [BorelSpace X] [MeasurableSpace W] [BorelSpace W]
    [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V] in
theorem explicit_min (x : X) (b : V) (m : ℝ) :
    let a := Logits.feedback u.toStage q pos (v.go x b + m • e)
    v.run b + u.run a + (line q e (u.go (v.go x b) a)).val m =
      ((line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)).val m := by
  intro a
  rw [add_assoc,← commute,bump_val,line_val]
  exact congrArg (v.run b + ·) (u.toStage.edge q pos _).2

omit [MeasurableSpace X] [BorelSpace X] [MeasurableSpace W] [BorelSpace W]
    [MeasurableSpace V] [BorelSpace V] in
theorem explicit_max (he : ⟪e,e⟫ = 1) (x : X) (hx : ⟪e,x⟫ = 0) (m : ℝ) :
    let c := convexify (u.toStage.reduce q pos) e
    let b := Logits.feedback v.toStage c neg (x + m • e)
    ((line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)).env.val m =
      (line (v.toStage.reduce c neg) e x).val m := by
  intro c b
  rw [bump_env,← convexify_val _ he (show ⟪e,v.go x b⟫ = 0 from v.disjoint x hx b),
    line_val]
  have a := (v.toStage.edge c neg (x + m • e)).2
  rw [commute,line_val] at a
  exact a

omit [MeasurableSpace W] [BorelSpace W] in
theorem guarantee_action (he : ⟪e,e⟫ = 1) :
    let c := convexify (u.toStage.reduce q pos) e
    let Q := v.toStage.reduce c neg
    ∃ f : X × ℝ × ℝ → V, Measurable f ∧ ∀ x, ⟪e,x⟫ = 0 → ∀ l r,
      (∀ s ∈ means, avg s l r ≤ (line Q e x).val s) →
      ∀ a s, s ∈ means →
        let b := f (x,l,r)
        avg s (l - (v.run b + u.run a)) (r - (v.run b + u.run a)) ≤
          (line q e (u.go (v.go x b) a)).val s := by
  intro c Q
  obtain ⟨mean,mm,best⟩ := select_mean Q e
  refine ⟨_,executable v.toStage c neg e mean mm,?_⟩
  intro x hx l r safe a s hs b
  let m := mean (x,l,r)
  let H := (line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)
  have dom (t) : H.env.val t ≤ (line Q e x).val t :=
    (max_step u v q pos neg he x hx t).2 (mem_range_self b)
  have touch : H.env.val m = (line Q e x).val m :=
    explicit_max u v q pos neg he x hx m
  obtain ⟨hm,bm⟩ := best x l r
  have key := carry (line Q e x) H.env (le_max_right ..) l r m hm dom touch bm s hs
  have low : H.env.val s ≤ v.run b + u.run a + (line q e (u.go (v.go x b) a)).val s :=
    (minorant _ hs).trans ((min_step u v q pos x s b).2 (mem_range_self a))
  have upper := safe m hm
  unfold avg at key upper ⊢
  linarith
end Signaling.Binary
