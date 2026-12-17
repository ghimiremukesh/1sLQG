import Signaling.Timings

noncomputable section
namespace Signaling.Timing
open MeasureTheory
open scoped RealInnerProductSpace
variable {n : ℕ} {A B I Y : Type} [NormedAddCommGroup A] [NormedSpace ℝ A]
  [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ A]
  [FiniteDimensional ℝ B] [MeasurableSpace A] [BorelSpace A]
  [MeasurableSpace B] [BorelSpace B]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [FiniteDimensional ℝ Y]
  {o : Order} {D : Seq n B →ₗ[ℝ] Seq n A}

omit [FiniteDimensional ℝ A] [FiniteDimensional ℝ B] [BorelSpace A] [BorelSpace B] in
theorem unique (p : Informed o I A B n) (q : Uninformed D) (i : I) (ω : p.Ω × q.Ω)
    (a : Seq n A) (b : Seq n B) (ha : a = p.act i ω.1 b) (hb : b = q.act ω.2 a) :
    a = u p q i ω ∧ b = v p q i ω := by
  have h := feedback_causal (q.causal ω.2) (p.adapted i ω.1)
  have same (k : ℕ) : Past k b (v p q i ω) := by
    induction k with
    | zero => intro j hj; omega
    | succ k ih =>
      have eq := h.prefix ih
      rw [Function.comp_apply,Function.comp_apply,← ha,← hb] at eq
      exact fun j hj => (eq j hj).trans (congrFun (consistent p q i ω).symm j)
  exact ⟨by rw [ha,(same n).all]; rfl,(same n).all⟩

omit [FiniteDimensional ℝ A] [FiniteDimensional ℝ B] [BorelSpace A] [BorelSpace B] in
theorem play_measurable (p : Informed o I A B n) (q : Uninformed D) (i : I) :
    Measurable (u p q i) ∧ Measurable (v p q i) := by
  have m (k : ℕ) : Measurable (fun ω : p.Ω × q.Ω => (q.act ω.2 ∘ p.act i ω.1)^[k] 0) := by
    induction k with
    | zero => exact measurable_const
    | succ k ih =>
      simp only [Function.iterate_succ_apply',Function.comp_apply]
      exact q.meas.comp (measurable_snd.prodMk ((p.meas i).comp (measurable_fst.prodMk ih)))
  exact ⟨(p.meas i).comp (measurable_fst.prodMk (m n)),m n⟩

variable (U : Seq n A →ₗ[ℝ] Y) (V : Seq n B →ₗ[ℝ] Y) (q : I → Quad Y)

def payoff (p : Informed o I A B n) (r : Uninformed D) (i : I) :=
  ∫ ω, (q i).val (U (u p r i ω) + V (v p r i ω)) ∂p.μ.prod r.μ

theorem test_payoff (o : Order) (cd : Causal D) (w : I → Seq n A)
    (r : Uninformed D) (i : I) :
    payoff U V q (test o D cd w) r i = ∫ ω,
      let b := closeLoop (r.act ω) D (w i)
      (q i).val (U (w i + D b) + V b) ∂r.μ := by
  let f := fun ω => (q i).val (U (w i + D (closeLoop (r.act ω) D (w i))) +
    V (closeLoop (r.act ω) D (w i)))
  have hi := r.fixed (w i)
  have hu := (memLp_const (w i)).add (hi.continuousLinearMap_comp D.toContinuousLinearMap)
  have int : Integrable f r.μ := quadratic_integrable (q i)
    ((hu.continuousLinearMap_comp U.toContinuousLinearMap).add
      (hi.continuousLinearMap_comp V.toContinuousLinearMap))
  have e : payoff U V q (test o D cd w) r i =
      ∫ s, f s.2 ∂(test o D cd w).μ.prod r.μ := by
    unfold payoff
    apply integral_congr_ae
    filter_upwards with s
    simp only [u,test_v]
    rfl
  rw [e,integral_prod _ (int.comp_snd _)]
  change (∫ _ : (test o D cd w).Ω, (∫ ω, f ω ∂r.μ) ∂(test o D cd w).μ) = ∫ ω, f ω ∂r.μ
  rw [integral_const,probReal_univ,one_smul]

/-- Weak curvature. Typewise security against all compatible policies
passes to one deterministic policy, in both information patterns. -/
theorem transfer (o : Order) (cd : Causal D)
    (neg : ∀ i b, ⟪U (D b)+V b,(q i).P (U (D b)+V b)⟫ ≤ 0)
    (r : Uninformed D) (c : I → ℝ)
    (h : ∀ p : Informed o I A B n, Compatible p r → ∀ i, c i ≤ payoff U V q p r i) :
    ∃ (f : Seq n A → Seq n B) (m : Measurable f) (a : Causal f),
      ∀ (o' : Order) (p : Informed o' I A B n), Compatible p (pure D f m a) →
        ∀ i, c i ≤ payoff U V q p (pure D f m a) i := by
  have safe i w := h (test o D cd (fun _ => w)) (test_compatible r o cd _) i
  simp_rw [test_payoff] at safe
  obtain ⟨f,m,a,sec⟩ := weak_transfer U V q D cd neg r.act r.causal r.meas r.fixed c safe
  refine ⟨f,m,a,?_⟩
  intro o' p hp i
  obtain ⟨hu,hv⟩ := hp i
  apply integrate_guarantee (quadratic_integrable (q i)
    ((hu.continuousLinearMap_comp U.toContinuousLinearMap).add
      (hv.continuousLinearMap_comp V.toContinuousLinearMap)))
  intro ω
  simp only [Pi.add_apply]
  rw [consistent]
  exact sec i _


/-- Proposition C.2, including the case of typewise security minus
infinity. Encode every valid (type, finite floor) pair as an index.
The one replacement must preserve all of them simultaneously. -/
theorem all_floors (o : Order) (cd : Causal D)
    (neg : ∀ i b, ⟪U (D b)+V b,(q i).P (U (D b)+V b)⟫ ≤ 0)
    (r : Uninformed D) :
    ∃ (f : Seq n A → Seq n B) (m : Measurable f) (a : Causal f),
      ∀ (i : I) (c : ℝ),
        (∀ p : Informed o I A B n, Compatible p r → c ≤ payoff U V q p r i) →
        ∀ (o' : Order) (p : Informed o' I A B n), Compatible p (pure D f m a) →
          c ≤ payoff U V q p (pure D f m a) i := by
  let T := {t : I × ℝ // ∀ p : Informed o I A B n, Compatible p r →
    t.2 ≤ payoff U V q p r t.1}
  let Q := fun t : T => q t.val.1
  have safe (t : T) w := t.property (test o D cd (fun _ => w)) (test_compatible r o cd _)
  simp_rw [test_payoff] at safe
  obtain ⟨f,m,a,sec⟩ := weak_transfer U V Q D cd (fun t => neg t.val.1)
    r.act r.causal r.meas r.fixed (fun t => t.val.2) safe
  refine ⟨f,m,a,?_⟩
  intro i c h o' p hp
  obtain ⟨hu,hv⟩ := hp i
  apply integrate_guarantee (quadratic_integrable (q i)
    ((hu.continuousLinearMap_comp U.toContinuousLinearMap).add
      (hv.continuousLinearMap_comp V.toContinuousLinearMap)))
  intro ω
  simp only [Pi.add_apply]
  rw [consistent]
  exact sec ⟨(i,c),h⟩ _

/-- With strict curvature for one protected type, a deterministic
policy with that type's finite guarantee maps every square-integrable
input to a square-integrable response. -/
theorem strict_moments (cd : Causal D) (o : Order) (i : I)
    (neg : ∀ b ≠ 0, ⟪U (D b)+V b,(q i).P (U (D b)+V b)⟫ < 0)
    (f : Seq n A → Seq n B) (m : Measurable f) (a : Causal f)
    (c : ℝ) (floor : ∀ p : Informed o I A B n, Compatible p (pure D f m a) →
      c ≤ payoff U V q p (pure D f m a) i)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (x : Ω → Seq n A) (hx : MemLp x 2 μ) : MemLp (f ∘ x) 2 μ := by
  let g := closeLoop f D
  let T := U.comp D + V
  have mg : Measurable g := by
    have h := close_measurable (Ω := Unit) (f := fun _ => f)
      (m.comp measurable_snd) D.continuous_of_finiteDimensional.measurable
    exact h.comp (measurable_id.prodMk (measurable_const (a := ())))
  have sec (w) : c ≤ (q i).val (U w + T (g w)) := by
    have h := floor (test o D cd (fun _ => w)) (test_compatible _ _ cd _)
    rw [test_payoff] at h
    change c ≤ ∫ _ : Unit, (q i).val (U (w + D (g w)) + V (g w)) ∂Measure.dirac () at h
    rw [integral_dirac,map_add,add_assoc] at h
    exact h
  let back := -D.toContinuousLinearMap
  have cb : Causal back := by
    intro x y j h
    change -(D x j) = -(D y j)
    rw [cd x y j h]
  have eq : f = closeLoop g back := by
    funext u
    apply close_unique (close_causal a cd) cb
    apply close_unique a cd
    change f u = f (u + -(D (f u)) + D (f u))
    rw [add_assoc,neg_add_cancel,add_zero]
  rw [eq]
  exact loop_moment g back (fun _ hw => floor_moment (q i) U T neg g mg c sec hw) x hx

variable [Fintype I] (p₀ : I → ℝ)

def protects (o : Order) (r : Uninformed D) (b : ℝ) : Prop :=
  ∀ p : Informed o I A B n, Compatible p r → b ≤ prior p₀ (payoff U V q p r)

def security (o : Order) (D : Seq n B →ₗ[ℝ] Seq n A) :=
  {b | ∃ r : Uninformed D, protects U V q p₀ o r b}

theorem necessary (o : Order) (cd : Causal D) {b : ℝ}
    (hb : b ∈ security U V q p₀ o D) : Tested D U V q b p₀ := by
  obtain ⟨r,pr⟩ := hb
  refine ⟨r.Ω,r.m,r.μ,r.pr,r.act,r.causal,r.meas,r.fixed,?_⟩
  intro w
  have h := pr (test o D cd w) (test_compatible r o cd w)
  unfold prior at *
  simp_rw [test_payoff] at h
  exact h


/-- The pathwise guarantee and the upper comparison with fixed plans
jointly identify the maximin over the full compatible strategy classes. -/
theorem from_tests (cd : Causal D) (hp : ∀ i, 0 < p₀ i)
    (c : I → ℝ) (f : Seq n A → Seq n B) (m : Measurable f) (a : Causal f)
    (floor : ∀ x i, c i ≤ (q i).val (U x + V (f x)))
    (optimal : IsGreatest {b | Tested D U V q b p₀} (prior p₀ c)) (o : Order) :
    protects U V q p₀ o (pure D f m a) (prior p₀ c) ∧
    IsGreatest (security U V q p₀ o D) (prior p₀ c) := by
  have safe : protects U V q p₀ o (pure D f m a) (prior p₀ c) := by
    intro p h
    apply Finset.sum_le_sum
    intro i _
    apply mul_le_mul_of_nonneg_left _ (hp i).le
    obtain ⟨hu,hv⟩ := h i
    apply integrate_guarantee (quadratic_integrable (q i)
      ((hu.continuousLinearMap_comp U.toContinuousLinearMap).add
        (hv.continuousLinearMap_comp V.toContinuousLinearMap)))
    intro ω
    simp only [Pi.add_apply]
    rw [consistent]
    exact floor _ i
  exact ⟨safe,⟨_,safe⟩,fun _ h => optimal.2 (necessary U V q p₀ o cd h)⟩

/-- One and the same policy is optimal whether P1 observes the current
P2 control or only completed moves. A finite guarantee in one timing
suffices. This does not assert a minimax equality. -/
theorem optimal [Nonempty I] (cd : Causal D) (hp : ∀ i, 0 < p₀ i)
    (neg : ∀ i b, b ≠ 0 → ⟪U (D b)+V b,(q i).P (U (D b)+V b)⟫ < 0)
    (feasible : ∃ o b, b ∈ security U V q p₀ o D) :
    ∃ (f : Seq n A → Seq n B) (m : Measurable f) (a : Causal f) (L : ℝ), ∀ o,
      protects U V q p₀ o (pure D f m a) L ∧ IsGreatest (security U V q p₀ o D) L := by
  obtain ⟨o,b,h⟩ := feasible
  obtain ⟨c,f,m,a,lo,_,best⟩ := one_atomic D U V q cd neg p₀ hp
    ⟨b,necessary U V q p₀ o cd h⟩
  exact ⟨f,m,a,_,from_tests U V q p₀ cd hp c f m a lo best⟩

variable {X W : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]

/-- Uniform comparison gives one common correction and an attaining
deterministic policy for both orders, without a prior security estimate. -/
theorem uniform_optimal [Nonempty I]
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
    (hp : ∀ i, 0 < p₀ i) :
    ∃ (D : Seq n B →ₗ[ℝ] Seq n A) (f : Seq n A → Seq n B)
      (m : Measurable f) (a : Causal f) (L : ℝ), Causal D ∧
      (∀ (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
        (u : Ω → Seq n A), MemLp u 2 μ → MemLp (f ∘ u) 2 μ) ∧
      ∀ o, protects U V q p₀ o (pure D f m a) L ∧ IsGreatest (security U V q p₀ o D) L := by
  obtain ⟨D,b,f,cd,m,a,lo,mom,best⟩ := uniform_one_atomic U V q t c d cu cv rc rd sameA sameB
    Q R ql qh rl rh stack p₀ hp
  exact ⟨D,f,m,a,_,cd,mom,from_tests U V q p₀ cd hp b f m a lo best⟩
end Signaling.Timing
