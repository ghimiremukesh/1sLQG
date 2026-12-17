import Signaling.Uniform

/-! Both sufficient conditions for the optimization theorem imply
an inductive domain for the Riccati recursion. -/
noncomputable section
namespace Signaling
open scoped RealInnerProductSpace
variable {X W I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] {s : Players W} {n : ℕ}

structure ModelData (X W I : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] where
  A : X →ₗ[ℝ] X
  B : W →ₗ[ℝ] X
  D : I → W →ₗ[ℝ] W
  sym : ∀ i, Sym (D i)
  terminal : I → Quad X

variable (g : ModelData X W I)

def ModelData.stage (p : I → ℝ) : Stage X W where
  A := g.A
  B := g.B
  D := ∑ i, p i • g.D i
  sym := by
    intro x y
    simp only [LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,real_inner_smul_right]
    exact Finset.sum_congr rfl (fun i _ => by rw [g.sym i])

structure Domain (s : Players W) (n : ℕ) where
  ok : ℕ → Quad X → Prop
  term : ∀ i, ok 0 (g.terminal i)
  avg : ∀ {A : Type} [Fintype A] (p : Row A) k (q : A → Quad X),
    (∀ i, ok k (q i)) → ok k (average p.p q)
  stage : ∀ k, k < n → ∀ (p : Row I) q, ok k q →
    ∃ st : Strict s ((g.stage p.p).H q), ok (k+1) ((g.stage p.p).reduce q st)

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem ModelData.between {lo hi : W →ₗ[ℝ] W}
    (l : ∀ i, Below lo (g.D i)) (h : ∀ i, Below (g.D i) hi) (p : Row I) :
    Below lo (g.stage p.p).D ∧ Below (g.stage p.p).D hi :=
  below_average (P := fun i => ⟨g.D i,0,0,g.sym i⟩) p.p p.nonneg p.total l h

def comparisonDomain {l h : Stage X W} (t : Tower s l h n)
    (al : l.A = g.A) (ah : g.A = h.A) (bl : l.B = g.B) (bh : g.B = h.B)
    (ql : ∀ i, Below (t.a 0).P (g.terminal i).P)
    (qh : ∀ i, Below (g.terminal i).P (t.b 0).P)
    (dl : ∀ i, Below l.D (g.D i)) (dh : ∀ i, Below (g.D i) h.D) :
    Domain g s n where
  ok k q := Below (t.a k).P q.P ∧ Below q.P (t.b k).P
  term i := ⟨ql i,qh i⟩
  avg p _ _ bounds := below_average p.p p.nonneg p.total (fun i => (bounds i).1)
    (fun i => (bounds i).2)
  stage := by
    intro k hk p q bounds
    obtain ⟨low,high⟩ := g.between dl dh p
    have a := compare_step (s := s) (g := l) (h := g.stage p.p) al bl low bounds.1
    have b := compare_step (s := s) (g := g.stage p.p) (h := h) ah bh high bounds.2
    have m : Margin s ((g.stage p.p).H q) (t.γ k) :=
      ⟨fun x hx => ((t.low k hk).pos x hx).trans (a.1 x),
       fun x hx => (b.1 x).trans ((t.high k hk).neg x hx)⟩
    refine ⟨m.strict (t.pos k hk),?_⟩
    rw [t.left k hk,t.right k hk]
    exact ⟨a.2 _ _,b.2 _ _⟩

structure Signed (r : Players X) (q : Quad X) : Prop where
  pos : ∀ x ∈ r.U, 0 ≤ ⟪x,q.P x⟫
  neg : ∀ x ∈ r.V, ⟪x,q.P x⟫ ≤ 0

variable {r : Players X}

omit [FiniteDimensional ℝ X] in
theorem signed_average (p : Row I) (q : I → Quad X) (h : ∀ i, Signed r (q i)) :
    Signed r (average p.p q) := by
  constructor <;> intro x hx <;>
    simp only [average,LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,real_inner_smul_right]
  · exact Finset.sum_nonneg (fun i _ => mul_nonneg (p.nonneg i) ((h i).pos x hx))
  · exact Finset.sum_nonpos (fun i _ => mul_nonpos_of_nonneg_of_nonpos (p.nonneg i) ((h i).neg x hx))

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem strict_average (hp : ∀ i, Strict s (g.D i)) (p : Row I) : Strict s (g.stage p.p).D := by
  have hit : ∃ i, 0 < p.p i := by
    by_contra! bad
    exact one_pos.not_ge (p.total ▸ Finset.sum_nonpos (s := Finset.univ) (fun i _ => bad i))
  obtain ⟨i,hi⟩ := hit
  constructor <;> intro x hx ne <;>
    simp only [ModelData.stage,LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,real_inner_smul_right]
  · exact Finset.sum_pos' (fun j _ => mul_nonneg (p.nonneg j) ((hp j).pos x hx ne).le)
      ⟨i,Finset.mem_univ _,mul_pos hi ((hp i).pos x hx ne)⟩
  · exact Finset.sum_neg' (fun j _ => mul_nonpos_of_nonneg_of_nonpos (p.nonneg j) ((hp j).neg x hx ne).le)
      ⟨i,Finset.mem_univ _,mul_neg_of_pos_of_neg hi ((hp i).neg x hx ne)⟩

/-- Only invariance of each state channel and the two diagonal signs
are needed for the pivots. Cross terms do not enter these tests. -/
def separableDomain (s : Players W) (r : Players X) (n : ℕ)
    (qa : ∀ i, Signed r (g.terminal i)) (da : ∀ i, Strict s (g.D i))
    (au : ∀ x ∈ r.U, g.A x ∈ r.U) (av : ∀ x ∈ r.V, g.A x ∈ r.V)
    (bu : ∀ w ∈ s.U, g.B w ∈ r.U) (bv : ∀ w ∈ s.V, g.B w ∈ r.V) :
    Domain g s n where
  ok _ := Signed r
  term := qa
  avg p _ q := signed_average p q
  stage := by
    intro k _ p q h
    have d := strict_average g da p
    have st : Strict s ((g.stage p.p).H q) := by
      constructor <;> intro w hw ne <;>
        simp only [Stage.H,LinearMap.add_apply,LinearMap.comp_apply,inner_add_right,
          LinearMap.adjoint_inner_right]
      · exact add_pos_of_pos_of_nonneg (d.pos w hw ne) (h.pos _ (bu w hw))
      · exact add_neg_of_neg_of_nonpos (d.neg w hw ne) (h.neg _ (bv w hw))
    refine ⟨st,?_⟩
    constructor <;> intro x hx <;>
      obtain ⟨z,sat,val⟩ := homogeneous (g.stage p.p) q st x <;>
      obtain ⟨u,hu,v,hv,rfl⟩ := s.split z
    · have a := sat.2 (-v) (s.V.neg_mem hv)
      rw [add_neg_cancel_right,val] at a
      have du : 0 ≤ ⟪u,(g.stage p.p).D u⟫ := by
        by_cases eq : u = 0
        · simp [eq]
        · exact (d.pos _ hu eq).le
      have qu := h.pos _ (r.U.add_mem (au x hx) (bu u hu))
      simp only [Stage.stageCost,bare,Quad.val,cost,inner_zero_right,add_zero] at a
      change 0 ≤ ⟪(g.stage p.p).A x + (g.stage p.p).B u,q.P
        ((g.stage p.p).A x + (g.stage p.p).B u)⟫ at qu
      linarith
    · have a := sat.1 (-u) (s.U.neg_mem hu)
      rw [add_comm u v,add_neg_cancel_right,add_comm v u,val] at a
      have dv : ⟪v,(g.stage p.p).D v⟫ ≤ 0 := by
        by_cases eq : v = 0
        · simp [eq]
        · exact (d.neg _ hv eq).le
      have qv := h.neg _ (r.V.add_mem (av x hx) (bv v hv))
      simp only [Stage.stageCost,bare,Quad.val,cost,inner_zero_right,add_zero] at a
      change ⟪(g.stage p.p).A x + (g.stage p.p).B v,q.P
        ((g.stage p.p).A x + (g.stage p.p).B v)⟫ ≤ 0 at qv
      linarith
end Signaling
