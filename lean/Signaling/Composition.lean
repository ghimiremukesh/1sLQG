import Signaling.Smooth

noncomputable section
namespace Signaling.Smooth
open Logits
open scoped RealInnerProductSpace
variable {Z X W I A : Type} [NormedAddCommGroup Z] [NormedSpace ℝ Z]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [Fintype I] [Fintype A] [Nonempty A] {z : Z}

structure Coeff (X : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X] where
  P : X →L[ℝ] X
  r : X
  c : ℝ

structure Regular (q : Z → Coeff X) (z : Z) : Prop where
  P : ContDiffAt ℝ 2 (fun x => (q x).P) z
  r : ContDiffAt ℝ 2 (fun x => (q x).r) z
  c : ContDiffAt ℝ 2 (fun x => (q x).c) z

def mix (p : I → ℝ) (q : I → Coeff X) : Coeff X :=
  ⟨∑ i, p i • (q i).P,∑ i, p i • (q i).r,∑ i, p i • (q i).c⟩

theorem mix_regular {p : Z → I → ℝ} {q : I → Z → Coeff X}
    (dp : ∀ i, ContDiffAt ℝ 2 (fun x => p x i) z) (dq : ∀ i, Regular (q i) z) :
    Regular (fun x => mix (p x) (fun i => q i x)) z :=
  ⟨average dp (fun i => (dq i).P),average dp (fun i => (dq i).r),
    average dp (fun i => (dq i).c)⟩

structure Belief (p : Z → I → ℝ) (z : Z) : Prop where
  nonneg : ∀ i, 0 ≤ p z i
  total : ∑ i, p z i = 1
  smooth : ∀ i, ContDiffAt ℝ 2 (fun x => p x i) z

def mass (p : I → ℝ) (φ : I → A → ℝ) (a : A) := ∑ i, p i * soft (φ i) a
def bayes (p : I → ℝ) (φ : I → A → ℝ) (a : A) (i : I) :=
  p i * soft (φ i) a / mass p φ a

theorem belief_step {p : Z → I → ℝ} {φ : Z → I → A → ℝ} (prior : Belief p z)
    (logit : ∀ i a, ContDiffAt ℝ 2 (fun x => φ x i a) z) (a : A) :
    ContDiffAt ℝ 2 (fun x => mass (p x) (φ x) a) z ∧
      Belief (fun x => bayes (p x) (φ x) a) z := by
  have pa (i) : 0 < soft (φ z i) a := div_pos (Real.exp_pos _) (sum_pos _)
  have pos : 0 < mass (p z) (φ z) a := by
    by_contra! h
    have zero (i) : p z i = 0 := by
      have l := Finset.single_le_sum (s := Finset.univ) (f := fun j => p z j * soft (φ z j) a)
        (fun j _ => mul_nonneg (prior.nonneg j) (pa j).le) (Finset.mem_univ i)
      exact le_antisymm (nonpos_of_mul_nonpos_left (l.trans h) (pa i)) (prior.nonneg i)
    have t := prior.total
    simp [zero] at t
  have di (i) := (prior.smooth i).mul (row (logit i) a)
  have dm : ContDiffAt ℝ 2 (fun x => mass (p x) (φ x) a) z := ContDiffAt.sum fun i _ => di i
  refine ⟨dm,fun i => div_nonneg (mul_nonneg (prior.nonneg i) (pa i).le) pos.le,
    ?_,fun i => (di i).div dm pos.ne'⟩
  unfold bayes
  rw [← Finset.sum_div]
  exact div_self pos.ne'

structure Data (X W I : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] where
  A : X →L[ℝ] X
  Ad : X →L[ℝ] X
  B : W →L[ℝ] X
  Bd : X →L[ℝ] W
  D : I → W →L[ℝ] W

variable (g : Data X W I)
def Data.H (g : Data X W I) (p : I → ℝ) (q : Coeff X) :=
  (∑ i, p i • g.D i) + g.Bd.comp (q.P.comp g.B)

def Data.update (g : Data X W I) (p : I → ℝ) (q : Coeff X) : Coeff X :=
  let H := g.H p q
  let F := g.Bd.comp (q.P.comp g.A)
  let Ft := g.Ad.comp (q.P.comp g.B)
  let b := g.Bd q.r
  ⟨g.Ad.comp (q.P.comp g.A) - Ft.comp (H.inverse.comp F),
    g.Ad q.r - Ft (H.inverse b),q.c - ⟪b,H.inverse b⟫/2⟩

/-- An explicit forward Bayes and backward coefficient computation.
The pivot condition is local to the evaluation point. -/
inductive Computed (A : Type) [Fintype A] (s : Players W) (z : Z) :
    (Z → I → ℝ) → (Z → Coeff X) → Prop
  | leaf (p : Z → I → ℝ) (term : I → Coeff X) :
      Computed A s z p (fun x => mix (p x) term)
  | branch (p : Z → I → ℝ) (φ : Z → I → A → ℝ)
      (smooth : ∀ i a, ContDiffAt ℝ 2 (fun x => φ x i a) z)
      (q : A → Z → Coeff X) (g : Data X W I)
      (child : ∀ a, Computed A s z (fun x => bayes (p x) (φ x) a) (q a))
      (sym : ∀ a, Sym (g.H (bayes (p z) (φ z) a) (q a z)).toLinearMap)
      (strict : ∀ a, Strict s (g.H (bayes (p z) (φ z) a) (q a z)).toLinearMap) :
      Computed A s z p (fun x => mix (mass (p x) (φ x))
        (fun a => g.update (bayes (p x) (φ x) a) (q a x)))

theorem computed_regular {s : Players W} {p : Z → I → ℝ} {q : Z → Coeff X}
    (tree : Computed A s z p q) (h : Belief p z) : Regular q z := by
  induction tree with
  | leaf p term =>
    exact mix_regular (q := fun i _ => term i) h.smooth
      (fun _ => ⟨contDiffAt_const,contDiffAt_const,contDiffAt_const⟩)
  | branch p φ sm q data child sym strict ih =>
    have b := belief_step h sm
    refine mix_regular (p := fun x => mass (p x) (φ x))
      (q := fun a x => data.update (bayes (p x) (φ x) a) (q a x))
      (fun a => (b a).1) (fun a => ?_)
    have t := ih a (b a).2
    have d := average (a := fun i _ => data.D i) (b a).2.smooth (fun _ => contDiffAt_const)
    obtain ⟨dp,dr,dc⟩ := reduction data.A data.Ad data.B data.Bd t.P d t.r t.c (sym a) (strict a)
    exact ⟨dp,dr,dc⟩

theorem root_regular {s : Players W} (p : Row I) {q : Z → Coeff X}
    (tree : Computed A s z (fun _ => p.p) q) (x : X) :
    ContDiffAt ℝ 2 (fun a => ⟪x,(q a).P x⟫/2 + ⟪x,(q a).r⟫ + (q a).c) z := by
  have h := computed_regular tree ⟨p.nonneg,p.total,fun _ => contDiffAt_const⟩
  exact evaluate x h.P h.r h.c
end Signaling.Smooth
