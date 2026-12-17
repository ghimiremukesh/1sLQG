import Signaling.Posteriors

noncomputable section
namespace Signaling.Logits
open scoped RealInnerProductSpace
variable {C X W A I J : Type} [TopologicalSpace C]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [Fintype A] [Fintype I] [Fintype J] {s : Players W}

structure Regular (q : C → Quad X) : Prop where
  P : Continuous (fun z => (q z).P.toContinuousLinearMap)
  r : Continuous (fun z => (q z).r)
  c : Continuous (fun z => (q z).c)

theorem reg_average (p : C → Row I) (cp : ∀ i, Continuous (fun z => (p z).p i))
    {q : I → C → Quad X} (cq : ∀ i, Regular (q i)) :
    Regular (fun z => average (p z).p (fun i => q i z)) := by
  constructor
  · simp only [average,map_sum,map_smul]
    exact continuous_finsetSum _ fun i _ => (cp i).smul (cq i).P
  · exact continuous_finsetSum _ fun i _ => (cp i).smul (cq i).r
  · exact continuous_finsetSum _ fun i _ => (cp i).mul (cq i).c

set_option maxHeartbeats 1600000 in
theorem reg_reduce (g : C → Stage X W) (q : C → Quad X)
    (A : X →ₗ[ℝ] X) (B : W →ₗ[ℝ] X)
    (ga : ∀ z, (g z).A = A) (gb : ∀ z, (g z).B = B)
    (cd : Continuous (fun z => (g z).D.toContinuousLinearMap))
    (reg : Regular q) (st : ∀ z, Strict s ((g z).H (q z))) :
    Regular (fun z => (g z).reduce (q z) (st z)) ∧
    Continuous (fun a : C × X => feedback (g a.1) (q a.1) (st a.1) a.2) := by
  have ca : Continuous (fun z => (g z).A.toContinuousLinearMap) := by
    simp only [ga]; exact continuous_const
  have cb : Continuous (fun z => (g z).B.toContinuousLinearMap) := by
    simp only [gb]; exact continuous_const
  have cat : Continuous (fun z => (LinearMap.adjoint (g z).A).toContinuousLinearMap) := by
    simp only [ga]; exact continuous_const
  have cbt : Continuous (fun z => (LinearMap.adjoint (g z).B).toContinuousLinearMap) := by
    simp only [gb]; exact continuous_const
  have ch : Continuous (fun z => ((g z).H (q z)).toContinuousLinearMap) :=
    cd.add (cbt.clm_comp (reg.P.clm_comp cb))
  have cf : Continuous (fun z => ((g z).F (q z)).toContinuousLinearMap) :=
    cbt.clm_comp (reg.P.clm_comp ca)
  have cft : Continuous (fun z => (LinearMap.adjoint ((g z).F (q z))).toContinuousLinearMap) := by
    simp only [LinearMap.adjoint_toContinuousLinearMap]
    exact ContinuousLinearMap.adjoint.continuous.comp cf
  have cr : Continuous (fun z => (g z).h (q z)) := cbt.clm_apply reg.r
  have ci : Continuous (fun z =>
      (solver ((g z).symH (q z)) (st z)).toContinuousLinearEquiv.toContinuousLinearMap) := by
    let H := fun z => ((g z).H (q z)).toContinuousLinearMap
    have e (z) := Smooth.inv (H := fun a : W →L[ℝ] W => a) (z := H z)
      contDiffAt_id ((g z).symH (q z)) (st z)
    have eq : (fun z => (solver ((g z).symH (q z)) (st z)).toContinuousLinearEquiv.toContinuousLinearMap) =
        (fun z => (H z).inverse) := funext fun z => (e z).2.symm
    rw [eq]
    exact continuous_iff_continuousAt.mpr fun z => (e z).1.continuousAt.comp ch.continuousAt
  refine ⟨⟨?_,?_,?_⟩,?_⟩
  · exact (cat.clm_comp (reg.P.clm_comp ca)).sub (cft.clm_comp (ci.clm_comp cf))
  · exact (cat.clm_apply reg.r).sub (cft.clm_apply (ci.clm_apply cr))
  · exact reg.c.sub ((cr.inner (𝕜 := ℝ) (ci.clm_apply cr)).div_const 2)
  · exact ((ci.comp continuous_fst).clm_apply
      (((cf.comp continuous_fst).clm_apply continuous_snd).add (cr.comp continuous_fst))).neg

/-- An unsolved tree contains only model data and conditional probabilities.
The stage cost on each edge is its conditional mean over the descendant paths. -/
inductive Model (C A : Type) [TopologicalSpace C] [Fintype A]
    (l h : Stage X W) (a b : Quad X) :
    {J : Type} → [Fintype J] → ℕ → (C → J → ℝ) → Type 1
  | leaf {I : Type} [Fintype I] (p : C → Row I)
      (cp : ∀ i, Continuous (fun z => (p z).p i))
      (q : I → Quad X) (lo : ∀ i, Below a.P (q i).P) (hi : ∀ i, Below (q i).P b.P) :
      Model C A l h a b 0 (fun z => (p z).p)
  | node {J : Type} [Fintype J] {k : ℕ} (p : C → Row A)
      (cp : ∀ i, Continuous (fun z => (p z).p i))
      (mass : A → C → J → ℝ) (sub : ∀ i, Model C A l h a b k (mass i))
      (g : A → C → Stage X W) (ord : ∀ i z, Between (g i z) l h)
      (cd : ∀ i, Continuous (fun z => (g i z).D.toContinuousLinearMap))
      (run : A → J → W → ℝ) (cr : ∀ i j, Continuous (run i j))
      (mean : ∀ i z w, (∑ j, mass i z j * run i j w) = ⟪w,(g i z).D w⟫/2) :
      Model C A l h a b (k+1) (fun z => combine (p z) (fun i => mass i z))

variable {n : ℕ} {l h : Stage X W} (t : Tower s l h n) (d : Parts s)

structure Result (d : Parts s) (A : Type) [Fintype A] (m : C → J → ℝ)
    (low high : Quad X) where
  q : C → Quad X
  pay : C → C → X → J → ℝ
  family : Family C A d m q pay
  reg : Regular q
  bounds : ∀ z, Below low.P (q z).P ∧ Below (q z).P high.P

def Model.solve {k : ℕ} {m : C → J → ℝ} (kn : k ≤ n)
    (model : Model C A l h (t.a 0) (t.b 0) k m) :
    Result d A m (t.a k) (t.b k) := by
  induction model with
  | leaf p cp q lo hi =>
    refine ⟨_,_,.leaf p q,reg_average p cp (q := fun i _ => q i) (fun _ =>
      ⟨continuous_const,continuous_const,continuous_const⟩),?_⟩
    exact fun z => below_average (p z).p (p z).nonneg (p z).total lo hi
  | @node J _ k p cp mass sub g ord cd run cr mean ih =>
    have small : k < n := kn
    let q := fun i => (ih i small.le).q
    let pay := fun i => (ih i small.le).pay
    have family := fun i => (ih i small.le).family
    have reg := fun i => (ih i small.le).reg
    have bounds := fun i => (ih i small.le).bounds
    have lc i z := compare_step (s := s) (ord i z).al (ord i z).bl (ord i z).low (bounds i z).1
    have hc i z := compare_step (s := s) (ord i z).ah (ord i z).bh (ord i z).high (bounds i z).2
    have margin (i : A) (z : C) : Margin s ((g i z).H (q i z)) (t.γ k) :=
      ⟨fun x hx => ((t.low k small).pos x hx).trans ((lc i z).1 x),
       fun x hx => ((hc i z).1 x).trans ((t.high k small).neg x hx)⟩
    let st i z := (margin i z).strict (t.pos k small)
    have cont i := reg_reduce (g i) (q i) l.A l.B (fun z => (ord i z).al.symm)
      (fun z => (ord i z).bl.symm) (cd i) (reg i) (st i)
    refine ⟨_,_,.node p mass q pay family l.A l.B g (fun i z => (ord i z).al.symm)
      (fun i z => (ord i z).bl.symm) run cr mean st
      (fun i z => feedback (g i z) (q i z) (st i z)) (fun _ _ => rfl)
      (fun i => (cont i).2),reg_average p cp
      (q := fun i z => (g i z).reduce (q i z) (st i z)) (fun i => (cont i).1),?_⟩
    intro z
    rw [t.left k small,t.right k small]
    exact below_average (p z).p (p z).nonneg (p z).total
      (fun i => (lc i z).2 _ _) (fun i => (hc i z).2 _ _)

/-- Bounded-logit approximation from the comparison tower and unsolved
game data. Both the objective and the path costs refer to this model's
recursively calculated coefficients and controls. -/
theorem fromModel [Nonempty A] (p : Row I) (typeOf : J → I) (path : J → ℕ → A)
    (model : Model (compatible (A := A) p) A l h (t.a 0) (t.b 0) n
      (fun z j => jointMass z.val (typeOf j) (path j) n))
    (x : X) {R : ℝ} (hr : 0 < R) :
    let res := Model.solve t d le_rfl model
    let weight := fun j => p.p (typeOf j)
    let rows := fun j (k : Fin n) => (history (path j) k.val,typeOf j)
    let actions := fun j (k : Fin n) => path j k.val
    let a := fun z : compatible (A := A) p => fun j =>
      jointMass z.val (typeOf j) (path j) n
    let b := fromLogit n weight rows actions '' box R (List A × I) A
    ∃ (F : (J → ℝ) → ℝ) (M : ℝ), 0 ≤ M ∧ (∀ l r j, |res.pay l r x j| ≤ M) ∧
      (∀ z, F (a z) = (res.q z).val x) ∧
      ∃ u ∈ Set.range a, ∃ v ∈ b, IsMinOn F (Set.range a) u ∧ IsMinOn F b v ∧
        0 ≤ F v - F u ∧ F v - F u ≤ 2*M*(1-retention R (Fintype.card A)^n) :=
  finite_logits p n typeOf path (Model.solve t d le_rfl model).family x hr

end Signaling.Logits
