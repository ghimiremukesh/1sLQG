import Signaling.Strategy

/-! Explicit policy and observation classes for simultaneous and lower play.
With a fixed private seed a player knows its own previous commands. The
opponent's prefix therefore suffices to reconstruct the public history. -/
noncomputable section
namespace Signaling.Timing
open MeasureTheory

variable {n : ℕ} {A B I : Type} [NormedAddCommGroup A] [NormedSpace ℝ A]
  [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ A]
  [FiniteDimensional ℝ B] [MeasurableSpace A] [BorelSpace A]
  [MeasurableSpace B] [BorelSpace B]

inductive Order where
  | simultaneous
  | lower

def observes (o : Order) (f : Seq n B → Seq n A) : Prop :=
  ∀ x y (i : Fin n), Past (i.val + match o with | .simultaneous => 0 | .lower => 1) x y →
    f x i = f y i

omit [NormedAddCommGroup A] [NormedSpace ℝ A] [FiniteDimensional ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ B]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B] in
theorem feedback_causal {o : Order} {f : Seq n B → Seq n A} {r : Seq n A → Seq n B}
    (hr : Causal r) (hf : observes o f) : Causal (r ∘ f) := by
  intro x y i h
  apply hr
  intro j hj
  exact hf x y j (h.restrict (by cases o <;> simp <;> omega))

structure Informed (o : Order) (I A B : Type) (n : ℕ) [MeasurableSpace A] [MeasurableSpace B] where
  Ω : Type
  [m : MeasurableSpace Ω]
  μ : Measure Ω
  [pr : IsProbabilityMeasure μ]
  act : I → Ω → Seq n B → Seq n A
  adapted : ∀ i ω, observes o (act i ω)
  meas : ∀ i, Measurable (Function.uncurry (act i))

structure Uninformed (D : Seq n B →ₗ[ℝ] Seq n A) where
  Ω : Type
  [m : MeasurableSpace Ω]
  μ : Measure Ω
  [pr : IsProbabilityMeasure μ]
  act : Ω → Seq n A → Seq n B
  causal : ∀ ω, Causal (act ω)
  meas : Measurable (Function.uncurry act)
  fixed : ∀ w, MemLp (fun ω => closeLoop (act ω) D w) 2 μ

attribute [instance] Informed.m Informed.pr Uninformed.m Uninformed.pr

variable {o : Order} {D : Seq n B →ₗ[ℝ] Seq n A}
    (p : Informed o I A B n) (q : Uninformed D)

def v (i : I) (ω : p.Ω × q.Ω) :=
  (q.act ω.2 ∘ p.act i ω.1)^[n] 0

def u (i : I) (ω : p.Ω × q.Ω) := p.act i ω.1 (v p q i ω)

omit [FiniteDimensional ℝ A] [FiniteDimensional ℝ B] [BorelSpace A] [BorelSpace B] in
theorem consistent (i : I) (ω : p.Ω × q.Ω) :
    v p q i ω = q.act ω.2 (u p q i ω) := by
  have hc := feedback_causal (q.causal ω.2) (p.adapted i ω.1)
  let f := q.act ω.2 ∘ p.act i ω.1
  have a (k : ℕ) : Past k (f^[k] 0) (f^[k+1] 0) := by
    induction k with
    | zero => intro j hj; omega
    | succ k ih =>
      rw [Function.iterate_succ_apply' f k 0,Function.iterate_succ_apply' f (k+1)]
      exact hc.prefix ih
  have eq := (a n).all
  rw [Function.iterate_succ_apply'] at eq
  exact eq

def Compatible : Prop :=
  ∀ i, MemLp (u p q i) 2 (p.μ.prod q.μ) ∧ MemLp (v p q i) 2 (p.μ.prod q.μ)

/-- Corrected open-loop inputs are available in both timings. -/
def test (o : Order) (D : Seq n B →ₗ[ℝ] Seq n A) (cd : Causal D) (w : I → Seq n A) :
    Informed o I A B n where
  Ω := Unit
  μ := Measure.dirac ()
  act i _ y := w i + D y
  adapted := by
    intro i ω x y j h
    simp only [Pi.add_apply,cd x y j (h.restrict (Nat.le_add_right _ _))]
  meas _ := measurable_const.add (D.continuous_of_finiteDimensional.measurable.comp measurable_snd)

variable (o : Order) (cd : Causal D) (w : I → Seq n A)

theorem test_v (i : I) (ω : (test o D cd w).Ω × q.Ω) :
    v (test o D cd w) q i ω = closeLoop (q.act ω.2) D (w i) :=
  close_unique (q.causal ω.2) cd (w i) (consistent _ _ i ω)

theorem test_compatible : Compatible (test o D cd w) q := by
  intro i
  have hv : MemLp (v (test o D cd w) q i) 2 ((test o D cd w).μ.prod q.μ) := by
    rw [funext (test_v q o cd w i)]
    exact (q.fixed _).comp_snd _
  exact ⟨(memLp_const (w i)).add (hv.continuousLinearMap_comp D.toContinuousLinearMap),hv⟩

def pure (D : Seq n B →ₗ[ℝ] Seq n A) (f : Seq n A → Seq n B)
    (m : Measurable f) (c : Causal f) : Uninformed D where
  Ω := Unit
  μ := Measure.dirac ()
  act _ := f
  causal _ := c
  meas := m.comp measurable_snd
  fixed _ := memLp_const _

end Signaling.Timing
