import Signaling.Approximation
import Signaling.Smooth

noncomputable section
namespace Signaling.Logits
open scoped RealInnerProductSpace
variable {X W I J : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] [Fintype I] [Fintype J] {s : Players W}

def combine (p : Row I) (a : I → J → ℝ) (k : I × J) := p.p k.1 * a k.1 k.2

def feedback (g : Stage X W) (q : Quad X) (st : Strict s (g.H q)) (x : X) :=
  -(solver (g.symH q) st (g.F q x + g.h q))

/-- Traverse the two nominal trees on the same history, taking P1 from
the right tree and P2 from the left. Leaves carry the same actual cost.
A zero-weight subtree can be filled by any strict completion. -/
inductive Cross (I : Type) [Fintype I] (s : Players W) :
    {J : Type} → [Fintype J] → (J → ℝ) → (J → ℝ) → (J → ℝ) →
      X → Quad X → Quad X → Prop
  | leaf {T : Type} [Fintype T] (p r : Row T) (q : T → Quad X) (x : X) :
      Cross I s p.p r.p (fun i => (q i).val x) x (average p.p q) (average r.p q)
  | node {J : Type} [Fintype J] (p r : Row I) (a b cost run : I → J → ℝ)
      (g h : I → Stage X W) (q t : I → Quad X)
      (st : ∀ i, Strict s ((g i).H (q i))) (su : ∀ i, Strict s ((h i).H (t i)))
      (x : X) (w : I → W)
      (da : ∀ i, w i - feedback (g i) (q i) (st i) x ∈ s.U)
      (db : ∀ i, w i - feedback (h i) (t i) (su i) x ∈ s.V)
      (A : ∀ i, (g i).A = (h i).A) (B : ∀ i, (g i).B = (h i).B)
      (ra : ∀ i, (∑ j, a i j * run i j) = ⟪w i,(g i).D (w i)⟫/2)
      (rb : ∀ i, (∑ j, b i j * run i j) = ⟪w i,(h i).D (w i)⟫/2)
      (child : ∀ i, Cross I s (a i) (b i) (cost i)
        ((g i).A x + (g i).B (w i)) (q i) (t i)) :
      Cross I s (combine p a) (combine r b) (fun k => run k.1 k.2 + cost k.1 k.2) x
        (average p.p (fun i => (g i).reduce (q i) (st i)))
        (average r.p (fun i => (h i).reduce (t i) (su i)))

theorem Cross.sandwich {a b cost : J → ℝ} {x : X} {q t : Quad X}
    (tree : Cross I s a b cost x q t) :
    (∑ i, a i = 1) ∧ (∑ i, b i = 1) ∧
    q.val x ≤ (∑ i, a i * cost i) ∧ (∑ i, b i * cost i) ≤ t.val x := by
  induction tree with
  | leaf p r q x => exact ⟨p.total,r.total,(avg_val ..).le,(avg_val ..).ge⟩
  | @node J _ p r a b cost run g h q t st su x w da db A B ra rb child ih =>
    have flatten (m : Row I) (d : I → J → ℝ) (u : I → J → ℝ) :
        ∑ k, combine m d k * u k.1 k.2 = ∑ i, m.p i * ∑ j, d i j * u i j := by
      rw [Fintype.sum_prod_type]
      simp only [combine,Finset.mul_sum,mul_assoc]
    have norm (m : Row I) (d : I → J → ℝ) (e : ∀ i, ∑ j, d i j = 1) :
        ∑ k, combine m d k = 1 := by
      rw [Fintype.sum_prod_type]
      simp only [combine,← Finset.mul_sum,e,mul_one,m.total]
    refine ⟨norm p a (fun i => (ih i).1),norm r b (fun i => (ih i).2.1),?_,?_⟩
    · rw [avg_val,flatten p a (fun i j => run i j + cost i j)]
      apply Finset.sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_left _ (p.nonneg i)
      simp only [mul_add,Finset.sum_add_distrib,ra]
      obtain ⟨⟨sat,_⟩,val⟩ := (g i).edge (q i) (st i) x
      have step := sat.1 _ (da i)
      unfold feedback at step
      rw [add_sub_cancel] at step
      exact val.ge.trans (step.trans (add_le_add_right (ih i).2.2.1 _))
    · rw [avg_val,flatten r b (fun i j => run i j + cost i j)]
      apply Finset.sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_left _ (r.nonneg i)
      simp only [mul_add,Finset.sum_add_distrib,rb]
      obtain ⟨⟨sat,_⟩,val⟩ := (h i).edge (t i) (su i) x
      have step := sat.2 _ (db i)
      unfold feedback at step
      rw [add_sub_cancel,Stage.stageCost,← A i,← B i] at step
      exact (add_le_add_right (ih i).2.2.2 _).trans (step.trans val.le)

theorem Cross.lipschitz {a b cost : J → ℝ} {x : X} {q t : Quad X}
    (tree : Cross I s a b cost x q t) (M : ℝ) (bound : ∀ j, |cost j| ≤ M) :
    q.val x - t.val x ≤ M * ∑ j, |a j-b j| := by
  obtain ⟨_,_,lo,hi⟩ := tree.sandwich
  apply (sub_le_sub lo hi).trans
  rw [← Finset.sum_sub_distrib,Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  rw [← sub_mul,mul_comm M]
  apply (le_abs_self _).trans
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (bound j) (abs_nonneg _)

omit [FiniteDimensional ℝ X] in
/-- Treat the posterior and branch rows as independent simplex parameters.
The resulting product is compact even for trees with unused branches. -/
theorem compact_feedback {Z : Type} [NormedAddCommGroup Z] [NormedSpace ℝ Z]
    {C : Set Z} (A : X →L[ℝ] X) (B : W →L[ℝ] X) (Bd : X →L[ℝ] W)
    (pick : W →L[ℝ] W) (P : Z → X →L[ℝ] X) (D : Z → W →L[ℝ] W) (r : Z → X)
    (dp : ∀ z ∈ C, ContDiffAt ℝ 2 P z) (dd : ∀ z ∈ C, ContDiffAt ℝ 2 D z)
    (dr : ∀ z ∈ C, ContDiffAt ℝ 2 r z)
    (sym : ∀ z ∈ C, Sym (D z + Bd.comp ((P z).comp B)).toLinearMap)
    (strict : ∀ z ∈ C, Strict s (D z + Bd.comp ((P z).comp B)).toLinearMap) :
    let H := fun z => D z + Bd.comp ((P z).comp B)
    Continuous (fun a : C × X => pick (-((H a.1.val).inverse
      (Bd (P a.1.val (A a.2) + r a.1.val))))) := by
  intro H
  have ch : Continuous (fun z : C => (H z.val).inverse) := by
    apply continuous_iff_continuousAt.mpr
    intro z
    have d : ContDiffAt ℝ 2 H z.val :=
      (dd _ z.property).add (contDiffAt_const.clm_comp ((dp _ z.property).clm_comp contDiffAt_const))
    exact (Smooth.inv d (sym _ z.property) (strict _ z.property)).1.continuousAt.comp
      continuous_subtype_val.continuousAt
  have cp : Continuous (fun z : C => P z.val) :=
    continuous_iff_continuousAt.mpr fun z =>
      (dp _ z.property).continuousAt.comp continuous_subtype_val.continuousAt
  have cr : Continuous (fun z : C => r z.val) :=
    continuous_iff_continuousAt.mpr fun z =>
      (dr _ z.property).continuousAt.comp continuous_subtype_val.continuousAt
  exact pick.continuous.comp (((ch.comp continuous_fst).clm_apply
    (Bd.continuous.comp (((cp.comp continuous_fst).clm_apply
      (A.continuous.comp continuous_snd)).add (cr.comp continuous_fst)))).neg)
end Signaling.Logits
