import Signaling.EncodedPlay
import Signaling.PublicResponse

/-! Upper bounds for the primal Bellman recursion. We work with finite
upper costs and allow arbitrarily small positive slack at an infimum.
An infinite supremum has no finite upper cost. The lower comparison only
needs the law of total posterior probability. -/
noncomputable section
namespace Signaling.Primal
open MeasureTheory Set
open scoped RealInnerProductSpace
variable {W X I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] {s : Players W}

structure Plant (s : Players W) (X I : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X] where
  A : X →ₗ[ℝ] X
  B : W →ₗ[ℝ] X
  run : I → W → ℝ
  term : I → Quad X

variable (g : Plant s X I)
def Plant.next (x : X) (u : s.U) (v : s.V) := g.A x + g.B (u.val+v.val)
def Plant.cost (p : Row I) (u : s.U) (v : s.V) :=
  prior p.p (fun i => g.run i (u.val+v.val))

/-- The first rule at a nonterminal node is a finite, fully decoded
action distribution. The second handles general laws. The posterior
must be determined by the action. The majorant z is chosen before
requiring the inequality for every single common response v. -/
inductive Upper : ℕ → X → Row I → ℝ → Prop
  | leaf (x : X) (p : Row I) :
      Upper 0 x p (prior p.p fun i => (g.term i).val x)
  | finite {k : ℕ} {x : X} {p : Row I} {A : Type} [Fintype A] (m : Row A) (u : A → s.U)
      (inj : Function.Injective u) (post : A → Row I)
      (bayes : ∀ i, ∑ a, m.p a * (post a).p i = p.p i)
      (z : A → ℝ)
      (sub : ∀ a v, Upper k (g.next x (u a) v) (post a)
        (z a - g.cost (post a) (u a) v)) :
      Upper (k+1) x p (∑ a, m.p a * z a)
  | law {k : ℕ} {x : X} {p : Row I} {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
      (u : Ω → s.U) (moments : MemLp u 2 μ) (post : s.U → Row I)
      (bayes : ∀ i, Integrable (fun a => (post (u a)).p i) μ ∧
        (∫ a, (post (u a)).p i ∂μ) = p.p i)
      (z : Ω → ℝ) (int : Integrable z μ) (support : Ω → Prop)
      (full : ∀ᵐ a ∂μ, support a)
      (sub : ∀ a, support a → ∀ v, Upper k (g.next x (u a) v) (post (u a))
        (z a - g.cost (post (u a)) (u a) v)) :
      Upper (k+1) x p (∫ a, z a ∂μ)
  | mono {k x p a b} (sub : Upper k x p a) (le : a ≤ b) : Upper k x p b
  | limit {k x p b} (near : ∀ ε : ℝ, 0 < ε → Upper k x p (b+ε)) : Upper k x p b

/-- A common public response, used before seeing the current action. -/
inductive Floor : ℕ → (I → Quad X) → Prop
  | leaf : Floor 0 g.term
  | step {k} {r q : I → Quad X} (v : X → s.V) (tail : Floor k q)
      (lower : ∀ i x (u : s.U), (r i).val x ≤ g.run i (u.val+(v x).val) +
        (q i).val (g.next x u (v x))) : Floor (k+1) r

def mean (p : Row I) (q : I → Quad X) (x : X) :=
  prior p.p fun i => (q i).val x

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem one_step {p : Row I} {r q : I → Quad X} {x : X} {v : s.V} {u : s.U} {z : ℝ}
    (lower : ∀ i, (r i).val x ≤ g.run i (u.val+v.val) + (q i).val (g.next x u v))
    (sub : mean p q (g.next x u v) ≤ z - g.cost p u v) :
    mean p r x ≤ z := by
  have a : mean p r x ≤ g.cost p u v + mean p q (g.next x u v) := by
    unfold mean Plant.cost prior
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => by
      rw [← mul_add]; exact mul_le_mul_of_nonneg_left (lower i) (p.nonneg i)
  exact a.trans (by linarith)

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem bracket_lower {k : ℕ} {x : X} {p : Row I} {z : ℝ} {q : I → Quad X}
    (h : Upper g k x p z) (low : Floor g k q) : mean p q x ≤ z := by
  induction h generalizing q with
  | leaf => cases low; exact le_rfl
  | mono _ le ih => exact (ih low).trans le
  | @limit k x p b _ ih =>
    by_contra! bad
    have a := ih ((mean p q x-b)/2) (by linarith) low
    linarith
  | @finite k x p A _ m u inj post bayes z _ ih =>
    cases low with
    | step v tail lower =>
      calc
        _ = ∑ a, m.p a * mean (post a) q x := by
          unfold mean prior
          simp only [Finset.mul_sum,← mul_assoc]
          conv_rhs => rw [Finset.sum_comm]
          simp_rw [← Finset.sum_mul,bayes]
        _ ≤ _ := Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left
          (one_step g (fun i => lower i x (u a)) (ih a (v x) tail)) (m.nonneg a)
  | @law k x p Ω _ μ _ u _ post bayes z int support full _ ih =>
    cases low with
    | step v tail lower =>
      have ii (i : I) := (bayes i).1.mul_const ((q i).val x)
      calc
        _ = ∫ a, mean (post (u a)) q x ∂μ := by
          unfold mean prior
          rw [integral_finsetSum _ (fun i _ => ii i)]
          simp_rw [integral_mul_const,fun i => (bayes i).2]
        _ ≤ _ := integral_mono_ae (integrable_finsetSum _ (fun i _ => ii i)) int (by
          filter_upwards [full] with a ha
          exact one_step g (fun i => lower i x (u a)) (ih a ha (v x) tail))

end Signaling.Primal
