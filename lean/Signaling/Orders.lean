import Signaling.Value

/-! A single payoff relation represents compatible pairs. Missing entries
are excluded in both orders of optimization. Only the rows and columns
used by the two proposed strategies and the finite tests enter the proof. -/
noncomputable section
namespace Signaling.Example
open MeasureTheory Set

structure RowLaw where
  Ω : Type
  [m : MeasurableSpace Ω]
  μ : Measure Ω
  [probability : IsProbabilityMeasure μ]
  fp : Ω → Input
  fm : Ω → Input
  hp : P1Tests fp μ
  hm : P1Tests fm μ

structure ColLaw where
  Ω : Type
  [m : MeasurableSpace Ω]
  μ : Measure Ω
  [probability : IsProbabilityMeasure μ]
  r : Ω → Reply
  test : P2Tests r μ

attribute [instance] RowLaw.m RowLaw.probability ColLaw.m ColLaw.probability

def RowLaw.cost (p : RowLaw) (b : ℝ → ℝ) :=
  ((∫ ω, against 1 (p.fp ω) b ∂p.μ) +
    (∫ ω, against (-1) (p.fm ω) b ∂p.μ))/2

def ColLaw.cost (q : ColLaw) := ∫ ω, thresholdCost (q.r ω) ∂q.μ

variable {P Q : Type*} (G : P → Q → ℝ → Prop)

def lowerGuarantees := {l : ℝ | ∃ q, ∀ p j, G p q j → l ≤ j}
def upperGuarantees := {u : ℝ | ∃ p, ∀ q j, G p q j → j ≤ u}

/-- Restriction to the histories on which the policies are evaluated.
There are no assumptions on scores of other strategy pairs. In particular
the two attaining policies need not be compatible with every opponent. -/
structure Restrictions (p : P → RowLaw) (q : Q → ColLaw) (pool : P) (mixing : Q) : Prop where
  rounded : ∀ a δ, 0 < δ → ∃ b, G a b ((p a).cost (shot δ))
  truncated : ∀ b δ, 0 < δ → ∀ M : ℕ, ∃ a, G a b
    (∫ ω, vsMenu δ M ((q b).r ω) ∂(q b).μ)
  onPool : ∀ b j, G pool b j →
    Integrable (fun ω => thresholdCost ((q b).r ω)) (q b).μ ∧ j = (q b).cost
  onMix : ∀ a j, G a mixing j →
    Integrable (fun ω => against 1 ((p a).fp ω) id) (p a).μ ∧
    Integrable (fun ω => against (-1) ((p a).fm ω) id) (p a).μ ∧
    j = (p a).cost id

theorem value {p : P → RowLaw} {q : Q → ColLaw} {pool : P} {mixing : Q}
    (law : Restrictions G p q pool mixing) :
    IsGreatest (lowerGuarantees G) (-1/2) ∧ IsLeast (upperGuarantees G) (-1/2) := by
  refine ⟨⟨⟨mixing,?_⟩,?_⟩,⟨⟨pool,?_⟩,?_⟩⟩
  · intro a j h
    obtain ⟨hp,hm,rfl⟩ := law.onMix a j h
    have floor (t : ℝ) (ht : t = 1 ∨ t = -1) (f : Input) : -1/2 ≤ against t f id :=
      two_atoms _ _ _ _ _ _ _ _ ht
    have u := integrate_guarantee hp (fun ω => floor _ (Or.inl rfl) ((p a).fp ω))
    have v := integrate_guarantee hm (fun ω => floor _ (Or.inr rfl) ((p a).fm ω))
    unfold RowLaw.cost
    linarith
  · rintro l ⟨b,safe⟩
    apply maximin_le (q b).test
    intro δ hd M
    obtain ⟨a,h⟩ := law.truncated b δ hd M
    exact safe a _ h
  · intro b j h
    obtain ⟨hr,rfl⟩ := law.onPool b j h
    have u := integral_mono hr (integrable_const (-1/2)) (fun ω => p1_upper ((q b).r ω))
    simpa [ColLaw.cost] using u
  · rintro u ⟨a,cap⟩
    apply minimax_ge (p a).hp (p a).hm
    intro δ hd
    obtain ⟨b,h⟩ := law.rounded a δ hd
    exact cap b _ h
end Signaling.Example
