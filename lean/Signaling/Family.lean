import Signaling.CrossTree

/-! Two different parameter settings on one common tree. The compact
parameters consist of all the posterior and transition rows. Independently
assigning unused rows allows continuous extension at zero-mass paths. -/
noncomputable section
namespace Signaling.Logits
open Set
open scoped RealInnerProductSpace
variable {X W I J C : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] [Fintype I] [Fintype J] [TopologicalSpace C]
    {s : Players W}

/-- Continuous projections onto the two control channels. -/
structure Parts (s : Players W) where
  one : W →L[ℝ] W
  two : W →L[ℝ] W
  left : ∀ z, one z ∈ s.U
  right : ∀ z, two z ∈ s.V
  add : ∀ z, one z + two z = z

def mixed (d : Parts s) (k : C → X → W) (p r : C) (x : X) :=
  d.one (k r x) + d.two (k p x)

/-- C indexes belief parameters. mass assigns a distribution to the
descendant paths. pay uses the first argument for P2 and the second for
P1. Neither player's feedback sees a hidden type. -/
inductive Family (C I : Type) [TopologicalSpace C] [Fintype I] (d : Parts s) :
    {J : Type} → [Fintype J] → (C → J → ℝ) → (C → Quad X) →
      (C → C → X → J → ℝ) → Prop
  | leaf {T : Type} [Fintype T] (p : C → Row T) (q : T → Quad X) :
      Family C I d (fun z => (p z).p) (fun z => average (p z).p q)
        (fun _ _ x i => (q i).val x)
  | node {J : Type} [Fintype J] (p : C → Row I)
      (a : I → C → J → ℝ) (q : I → C → Quad X) (pay : I → C → C → X → J → ℝ)
      (sub : ∀ i, Family C I d (a i) (q i) (pay i))
      (A : X →ₗ[ℝ] X) (B : W →ₗ[ℝ] X)
      (g : I → C → Stage X W) (ga : ∀ i z, (g i z).A = A) (gb : ∀ i z, (g i z).B = B)
      (run : I → J → W → ℝ) (cr : ∀ i j, Continuous (run i j))
      (mean : ∀ i z w, (∑ j, a i z j * run i j w) = ⟪w,(g i z).D w⟫/2)
      (st : ∀ i z, Strict s ((g i z).H (q i z)))
      (k : I → C → X → W) (eq : ∀ i z, k i z = feedback (g i z) (q i z) (st i z))
      (ck : ∀ i, Continuous (Function.uncurry (k i))) :
      Family C I d (fun z => combine (p z) (fun i => a i z))
        (fun z => average (p z).p (fun i => (g i z).reduce (q i z) (st i z)))
        (fun l r x ij =>
          let w := mixed d (k ij.1) l r x
          run ij.1 ij.2 w + pay ij.1 l r (A x+B w) ij.2)

variable {d : Parts s} {a : C → J → ℝ} {q : C → Quad X}
    {pay : C → C → X → J → ℝ}

theorem Family.cross (h : Family C I d a q pay) (l r : C) (x : X) :
    Cross I s (a l) (a r) (pay l r x) x (q l) (q r) := by
  induction h generalizing x with
  | leaf p q => exact .leaf (p l) (p r) q x
  | @node J _ p a q pay sub A B g ga gb run cr mean st k eq ck ih =>
    let w := fun i => mixed d (k i) l r x
    refine Cross.node (p l) (p r) (fun i => a i l) (fun i => a i r)
      (fun i => pay i l r (A x+B (w i))) (fun i j => run i j (w i))
      (fun i => g i l) (fun i => g i r) (fun i => q i l) (fun i => q i r)
      (fun i => st i l) (fun i => st i r) x w ?_ ?_
      (fun i => (ga i l).trans (ga i r).symm) (fun i => (gb i l).trans (gb i r).symm)
      (fun i => mean i l _) (fun i => mean i r _) ?_
    · intro i
      rw [← eq]
      have z : w i - k i l x = d.one (k i r x) - d.one (k i l x) := by
        unfold w mixed; nth_rw 2 [← d.add (k i l x)]; abel
      rw [z]
      exact s.U.sub_mem (d.left _) (d.left _)
    · intro i
      rw [← eq]
      have z : w i - k i r x = d.two (k i l x) - d.two (k i r x) := by
        unfold w mixed; nth_rw 2 [← d.add (k i r x)]; abel
      rw [z]
      exact s.V.sub_mem (d.right _) (d.right _)
    · intro i; rw [ga,gb]; exact ih i _

theorem Family.path (h : Family C I d a q pay) (j : J) :
    Continuous (fun z : C × C × X => pay z.1 z.2.1 z.2.2 j) := by
  induction h with
  | leaf p q =>
    have c := (q j).P.continuous_of_finiteDimensional
    unfold Quad.val cost; fun_prop
  | @node J _ p a q pay sub A B g ga gb run cr mean st k eq ck ih =>
    let w := fun z : C × C × X => mixed d (k j.1) z.1 z.2.1 z.2.2
    have cw : Continuous w :=
      (d.one.continuous.comp ((ck j.1).comp continuous_snd)).add
        (d.two.continuous.comp ((ck j.1).comp (continuous_fst.prodMk continuous_snd.snd)))
    have cx := (A.continuous_of_finiteDimensional.comp
      (show Continuous (fun z : C × C × X => z.2.2) from continuous_snd.snd)).add
      (B.continuous_of_finiteDimensional.comp cw)
    exact ((cr j.1 j.2).comp cw).add ((ih j.1 j.2).comp
      (continuous_fst.prodMk (continuous_snd.fst.prodMk cx)))

theorem Family.bound [CompactSpace C] (h : Family C I d a q pay) (x : X) :
    ∃ M : ℝ, 0 ≤ M ∧ (∀ l r j, |pay l r x j| ≤ M) ∧
      ∀ l r, (q l).val x - (q r).val x ≤ M * ∑ j, |a l j - a r j| := by
  have cont (j) : Continuous (fun z : C × C => pay z.1 z.2 x j) :=
    (h.path j).comp (continuous_fst.prodMk (continuous_snd.prodMk continuous_const))
  choose b hb using fun j => isCompact_univ.exists_bound_of_continuousOn (cont j).continuousOn
  let M := ∑ j, |b j|
  have top (l r j) : |pay l r x j| ≤ M := by
    have le := hb j (l,r) (mem_univ _)
    rw [Real.norm_eq_abs] at le
    exact le.trans ((le_abs_self _).trans (Finset.single_le_sum (f := fun i => |b i|)
      (fun _ _ => abs_nonneg _) (Finset.mem_univ j)))
  exact ⟨M,Finset.sum_nonneg fun _ _ => abs_nonneg _,top,
    fun l r => (h.cross l r x).lipschitz M (top l r)⟩

/-- Equal joint laws have equal values even when they use different
continuations at zero-mass histories. Thus the root factors through the
joint law and its Lipschitz estimate holds on the entire boundary. -/
theorem Family.factor [CompactSpace C] (h : Family C I d a q pay) (x : X) :
    ∃ (F : (J → ℝ) → ℝ) (M : ℝ), 0 ≤ M ∧ (∀ l r j, |pay l r x j| ≤ M) ∧
      (∀ z, F (a z) = (q z).val x) ∧ Stable F (range a) M := by
  classical
  obtain ⟨M,pos,bound,hL⟩ := h.bound x
  have uq (l r : C) (eq : a l = a r) : (q l).val x = (q r).val x := by
    have left := hL l r
    have right := hL r l
    simp [eq] at left right
    exact le_antisymm left right
  let F := fun y => if m : y ∈ range a then (q (Classical.choose m)).val x else 0
  have e (z) : F (a z) = (q z).val x := by
    unfold F
    rw [dite_eq_left (mem_range_self z)]
    exact uq _ _ (Classical.choose_spec (mem_range_self z))
  refine ⟨F,M,pos,bound,e,?_⟩
  rintro _ ⟨l,rfl⟩ _ ⟨r,rfl⟩
  rw [e,e]; exact hL l r

/-- The signaling table enumerates the reachable path laws of the
family. In particular neither normalization nor stability of its objective
needs to be assumed separately. -/
theorem Family.approximate [CompactSpace C] (h : Family C I d a q pay) (x : X)
    {A T : Type} [Fintype A] [Nonempty A]
    (n : ℕ) (p : J → ℝ) (hp : ∀ j, 0 ≤ p j)
    (rows : J → Fin n → T) (actions : J → Fin n → A)
    (table : range (mass n p rows actions) ⊆ range a) {R : ℝ} (hr : 0 < R) :
    ∃ (F : (J → ℝ) → ℝ) (M : ℝ), 0 ≤ M ∧ (∀ l r j, |pay l r x j| ≤ M) ∧
      (∀ z, F (a z) = (q z).val x) ∧
      ∃ u ∈ range (mass n p rows actions), ∃ v ∈ fromLogit n p rows actions '' box R T A,
        IsMinOn F (range (mass n p rows actions)) u ∧
        IsMinOn F (fromLogit n p rows actions '' box R T A) v ∧
        0 ≤ F v - F u ∧ F v - F u ≤ 2*M*(1-retention R (Fintype.card A)^n) := by
  obtain ⟨F,M,pos,bound,eq,lipschitz⟩ := h.factor x
  refine ⟨F,M,pos,bound,eq,approximation n p rows actions hp ?_
    (fun _ hu _ hv => lipschitz _ (table hu) _ (table hv)) pos hr⟩
  intro law
  obtain ⟨z,ez⟩ := table (mem_range_self law)
  rw [← ez]
  exact (h.cross z z x).sandwich.1
end Signaling.Logits
