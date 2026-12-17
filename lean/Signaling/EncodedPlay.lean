import Signaling.ControlBook
import Signaling.Security

/-! Fixing a private P2 seed and an initial state leaves one finite
response table. Its entries are indexed by the distinct observed controls.
A child table is selected after the response and can be different at each
public history. Zero-mass edges may be pruned before tabulation. -/
noncomputable section
namespace Signaling.Execution
open Logits MeasureTheory Set
open scoped RealInnerProductSpace

variable {X W I A : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] [Fintype A]
    {s : Players W} {d : Parts s}

structure Node (d : Parts s) (X I A : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [Fintype I] [Fintype A] where
  p : Row I
  α : I → Row A
  mass : Row A
  post : A → Row I
  bayes : ∀ t i, p.p t * (α t).p i = mass.p i * (post i).p t
  g : A → Stage X W
  q : A → Quad X
  act : ∀ i, Command d (g i) (q i)
  inj : ∀ x, Function.Injective (fun i => (act i).act x)
  run : I → W → ℝ
  mean : ∀ i w, (∑ t, (post i).p t * run t w) = ⟪w,(g i).D w⟫/2

namespace Node
variable (b : Node d X I A) {R : A → Type}
    (tail : ∀ i, X → R i → I → ℝ)
abbrev Table (s : Players W) (R : A → Type) := (i : A) → s.V × R i

def nextState (x : X) (i : A) (v : s.V) :=
  (b.g i).A x + (b.g i).B ((b.act i).actual x v)

def play (x : X) (π : Table s R) (t : I) :=
  ∑ i, (b.α t).p i * (b.run t ((b.act i).actual x (π i).1) +
    tail i (b.nextState x i (π i).1) (π i).2 t)

def reduced (i : A) := (b.g i).reduce (b.q i) (b.act i).st

def allowance (E : A → ℝ) := ∑ i, b.mass.p i * ((b.act i).costBound + E i)

theorem evaluate (x : X) (π : Table s R) :
    prior b.p.p (b.play tail x π) =
      ∑ i, b.mass.p i * (⟪(b.act i).actual x (π i).1,
        (b.g i).D ((b.act i).actual x (π i).1)⟫/2 +
        prior (b.post i).p (tail i (b.nextState x i (π i).1) (π i).2)) := by
  simp only [prior,play,Finset.mul_sum,← mul_assoc,b.bayes]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [mul_assoc,← Finset.mul_sum,mul_add,Finset.sum_add_distrib,b.mean]

theorem table_decoded [MeasurableSpace W] [BorelSpace W] (x : X) (π : Table s R) :
    ∃ f : s.U → s.V, Measurable f ∧ ∀ i, f ((b.act i).act x) = (π i).1 :=
  observable _ (b.inj x) (fun i => (π i).1) 0

theorem lower (x : X)
    (ih : ∀ i y, ∃ r, (b.q i).val y ≤ prior (b.post i).p (tail i y r)) :
    ∃ π, (average b.mass.p b.reduced).val x ≤ prior b.p.p (b.play tail x π) := by
  let v := fun i => (b.act i).reference x
  choose r hr using fun i => ih i (b.nextState x i (v i))
  refine ⟨fun i => (v i,r i),?_⟩
  rw [avg_val,b.evaluate]
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
    (((b.act i).lower x).trans (add_le_add_right (hr i) _)) (b.mass.nonneg i)

theorem upper (E : A → ℝ) (x : X) (π : Table s R)
    (ih : ∀ i y r, prior (b.post i).p (tail i y r) ≤ (b.q i).val y + E i) :
    prior b.p.p (b.play tail x π) ≤ (average b.mass.p b.reduced).val x + b.allowance E := by
  rw [b.evaluate,avg_val,allowance,← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_add,← add_assoc]
  apply mul_le_mul_of_nonneg_left _ (b.mass.nonneg i)
  apply (add_le_add_right (ih i _ _) _).trans
  rw [← add_assoc]
  exact add_le_add_left ((b.act i).upper x _) _
end Node

/-- A tree specifies the underlying costs, type-conditional signaling
law and actual controls. It contains no optimal responses or suprema. -/
inductive Executed (d : Parts s) (cap : ℝ) : {R : Type} → ℕ → Row I → Quad X →
    ℝ → (X → R → I → ℝ) → Prop
  | leaf (p : Row I) (q : I → Quad X) :
      Executed d cap 0 p (average p.p q) 0 (fun x (_ : Unit) i => (q i).val x)
  | node {A : Type} [Fintype A] {R : A → Type} {k : ℕ} (b : Node d X I A)
      (E : A → ℝ) (tail : ∀ i, X → R i → I → ℝ)
      (sub : ∀ i, Executed d cap k (b.post i) (b.q i) (E i) (tail i))
      (bound : ∀ i, (b.act i).costBound ≤ cap) :
      Executed d cap (k+1) b.p (average b.mass.p b.reduced) (b.allowance E) (b.play tail)

variable {R : Type} {cap E : ℝ} {k : ℕ} {p : Row I} {q : Quad X}
    {J : X → R → I → ℝ}

theorem Executed.pure (tree : Executed d cap k p q E J) (x : X) :
    (∃ r, q.val x ≤ prior p.p (J x r)) ∧
    (∀ r, prior p.p (J x r) ≤ q.val x + E) ∧ E ≤ k*cap := by
  induction tree generalizing x with
  | leaf p q =>
    simp only [avg_val,prior,add_zero,Nat.cast_zero,zero_mul]
    exact ⟨⟨(),le_rfl⟩,fun _ => le_rfl,le_rfl⟩
  | @node A _ R k b E tail sub bound ih =>
    refine ⟨b.lower tail x (fun i y => (ih i y).1),
      fun r => b.upper tail E x r (fun i y => (ih i y).2.1),?_⟩
    calc
      _ ≤ ∑ i, b.mass.p i * (cap + k*cap) := Finset.sum_le_sum
        fun i _ => mul_le_mul_of_nonneg_left (add_le_add (bound i) (ih i x).2.2)
          (b.mass.nonneg i)
      _ = _ := by rw [← Finset.sum_mul,b.mass.total]; push_cast; ring

/-- A random strategy is a law on response tables. For the upper
bound it suffices that its resulting prior-weighted cost is integrable. -/
def responses (p : Row I) (J : X → R → I → ℝ) (x : X) : Set ℝ :=
  {v | ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ)
     (π : Ω → R), Integrable (fun ω => prior p.p (J x (π ω))) μ ∧
     v = ∫ ω, prior p.p (J x (π ω)) ∂μ}

theorem Executed.worst_response (tree : Executed d cap k p q E J) (x : X) :
    ∃ B, IsLUB (responses p J x) B ∧ q.val x ≤ B ∧ B ≤ q.val x + E ∧ E ≤ k*cap := by
  obtain ⟨⟨r,lo⟩,hi,err⟩ := tree.pure x
  have mem : prior p.p (J x r) ∈ responses p J x := by
    exact ⟨Unit,inferInstance,Measure.dirac (),inferInstance,fun _ => r,
      integrable_const _,by simp⟩
  have u : q.val x + E ∈ upperBounds (responses p J x) := by
    rintro _ ⟨Ω,m,μ,pr,π,h,rfl⟩
    simpa using integral_mono h (integrable_const (q.val x + E)) (fun ω => hi (π ω))
  have best := isLUB_csSup (show (responses p J x).Nonempty from ⟨_,mem⟩) ⟨_,u⟩
  exact ⟨_,best,lo.trans (best.1 mem),best.2 u,err⟩
end Signaling.Execution
