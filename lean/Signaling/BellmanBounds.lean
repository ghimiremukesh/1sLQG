import Signaling.Primal

noncomputable section
namespace Signaling.Primal
open Execution Logits Set
open scoped RealInnerProductSpace
variable {W X I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] {s : Players W}
    {g : Plant s X I} {d : Parts s} {cap E : ℝ} {n : ℕ}
    {p : Row I} {q : Quad X} {R : Type} {J : X → R → I → ℝ}

/-- The encoded strategy uses this plant's terminal costs, dynamics
and typewise stage costs at every history. -/
inductive Policy (g : Plant s X I) (d : Parts s) (cap : ℝ) : {R : Type} →
    ℕ → Row I → Quad X → ℝ → (X → R → I → ℝ) → Type 1
  | leaf (p : Row I) : Policy g d cap 0 p (average p.p g.term) 0
      (fun x (_ : Unit) i => (g.term i).val x)
  | node {A : Type} [Fintype A] {R : A → Type} {k : ℕ} (b : Node d X I A)
      (E : A → ℝ) (tail : ∀ i, X → R i → I → ℝ)
      (Aeq : ∀ i, (b.g i).A = g.A) (Beq : ∀ i, (b.g i).B = g.B)
      (run : b.run = g.run)
      (sub : ∀ i, Policy g d cap k (b.post i) (b.q i) (E i) (tail i))
      (bound : ∀ i, (b.act i).costBound ≤ cap) :
      Policy g d cap (k+1) b.p (average b.mass.p b.reduced) (b.allowance E) (b.play tail)

theorem Policy.executed (tree : Policy g d cap n p q E J) :
    Executed d cap n p q E J := by
  induction tree with
  | leaf => exact .leaf _ _
  | node b E tail _ _ _ _ bound ih => exact .node b E tail ih bound

theorem Policy.upper (tree : Policy g d cap n p q E J) (x : X) :
    Upper g n x p (q.val x + E) := by
  induction tree generalizing x with
  | leaf p =>
    rw [avg_val,add_zero]
    exact .leaf _ _
  | node b E tail ae be run sub bound ih =>
    let z := fun i => (b.reduced i).val x + ((b.act i).costBound + E i)
    rw [avg_val,Node.allowance,← Finset.sum_add_distrib]
    simp_rw [← mul_add]
    refine Upper.finite b.mass (fun i => (b.act i).act x) (b.inj x) b.post ?_ z ?_
    · intro t
      simp_rw [← b.bayes,← Finset.mul_sum,(b.α t).total,mul_one]
    · intro i v
      apply Upper.mono (ih i _)
      have h := (b.act i).upper x v
      have mean := b.mean i ((b.act i).actual x v)
      rw [run] at mean
      change prior (b.post i).p (fun t => g.run t ((b.act i).actual x v)) = _ at mean
      change _ ≤ (b.reduced i).val x + _ at h
      rw [Stage.stageCost,ae,be,← mean] at h
      change _ + E i ≤ (b.reduced i).val x + ((b.act i).costBound + E i) -
        prior (b.post i).p (fun t => g.run t ((b.act i).actual x v))
      unfold Plant.next
      unfold Command.actual at *
      linarith

/-- Bracket the infimum of the auxiliary upper costs. The proof for
the Bellman equation itself is given in IntegralGame. -/
theorem value_bracket (tree : Policy g d cap n p q E J) {r : I → Quad X}
    (low : Floor g n r) (x : X) :
    ∃ U, IsGLB {z | Upper g n x p z} U ∧ mean p r x ≤ U ∧ U ≤ q.val x + E := by
  have mem : q.val x + E ∈ {z | Upper g n x p z} := tree.upper x
  have lb : mean p r x ∈ lowerBounds {z | Upper g n x p z} :=
    fun _ h => bracket_lower g h low
  have val := isGLB_csInf (Set.nonempty_of_mem mem) ⟨_,lb⟩
  exact ⟨_,val,val.2 lb,val.1 mem⟩

/-- Data for a fixed public affine opponent. The matching conditions
identify the physical dynamics and cost, without imposing any lower
bound on an informed response. -/
inductive Against (g : Plant s X I) (τ : ℝ) (e : I → Effort s.U s.V) :
    List (PublicStep X s.U s.V) → (I → Quad X) → Prop
  | leaf : Against g τ e [] g.term
  | step {tail q} (a : PublicStep X s.U s.V) (sub : Against g τ e tail q)
      (dynamics : ∀ i x u, (a.against τ (e i)).nextState x u = g.next x u (a.D x+a.d))
      (running : ∀ i x u, (a.against τ (e i)).running x u = g.run i (u.val+(a.D x+a.d).val))
      (pos : ∀ i, (a.against τ (e i)).Positive (q i)) :
      Against g τ e (a::tail) (fun i => (a.against τ (e i)).update (q i) (pos i))

variable {τ : ℝ} {e : I → Effort s.U s.V} {ρ : List (PublicStep X s.U s.V)}
    {r : I → Quad X}

omit [Fintype I] in
theorem Against.floor (h : Against g τ e ρ r) : Floor g ρ.length r := by
  induction h with
  | leaf => exact .leaf
  | @step tail q a _ dyn run pos ih =>
    refine .step (fun x => a.D x+a.d) ih ?_
    intro i x u
    rw [← dyn i,← run]
    exact ((a.against τ (e i)).optimal (q i) (pos i) x).2 (mem_range_self u)

omit [Fintype I] in
theorem Against.recursion (h : Against g τ e ρ r) (i : I) :
    Recursion (fixedOpponent ρ τ e i) (g.term i) (r i) := by
  induction h with
  | leaf => exact .terminal _
  | step a _ _ _ pos ih => exact .step _ (pos i) ih


/-- Auxiliary certificate for an abstract response set S.
The concrete construction is given in Paired. A simultaneous responder can ignore the current
command at every decoded node. Both response sets contain the pair's
cost j. No minimax identity between the two games is needed. -/
theorem certificate (tree : Policy g d cap ρ.length p q E J)
    (opp : Against g τ e ρ r) (x : X) (S : Set ℝ) (j : ℝ)
    (ignore : S ⊆ responses p J x) (pair : j ∈ S)
    (path : j ∈ mixedCosts p.p (fun i => outcomes (fixedOpponent ρ τ e i) (g.term i) x)) :
    ∃ U B, IsGLB {z | Upper g ρ.length x p z} U ∧ IsLUB S B ∧
      IsLeast (mixedCosts p.p (fun i => outcomes (fixedOpponent ρ τ e i) (g.term i) x))
        (mean p r x) ∧
      mean p r x ≤ U ∧ U ≤ q.val x + E ∧
      0 ≤ j - mean p r x ∧ 0 ≤ B - j ∧
      (j - mean p r x) + (B - j) ≤ (q.val x + E) - mean p r x := by
  obtain ⟨U,val,lo,hi⟩ := value_bracket tree opp.floor x
  obtain ⟨B,hB,_,cost,_⟩ := tree.executed.worst_response x
  have br := (shared_response ρ τ e p g.term r x opp.recursion).2
  have upper : B ∈ upperBounds S := fun _ hv => hB.1 (ignore hv)
  have best := isLUB_csSup (Set.nonempty_of_mem pair) ⟨_,upper⟩
  exact ⟨_,_,val,best,br,lo,hi,sub_nonneg.mpr (br.2 path),sub_nonneg.mpr (best.1 pair),
    by linarith [best.2 upper]⟩
end Signaling.Primal
