import Signaling.Paired

/-! The primal Bellman equation, written with finite real candidates.
An admissible law supplies a candidate when its response supremum is
finite almost everywhere and integrable. The proof establishes existence
of a finite infimum at every state of the encoded tree. -/
noncomputable section
namespace Signaling.Primal
open Execution Logits Set MeasureTheory
open scoped RealInnerProductSpace
variable {W X I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] {s : Players W}
    {g : Plant s X I} {d : Parts s} {cap E : ℝ} {n : ℕ}
    {p : Row I} {q : Quad X} {R : Type} {J : X → R → I → ℝ}
    {τ : ℝ} {e : I → Effort s.U s.V} {ρ : List (PublicStep X s.U s.V)}
    {r : I → Quad X}

/-- The posterior is fixed before maximizing over a single common v.
Require the continuation to be finite for every such v. -/
def AtAction (g : Plant s X I) (V : X → Row I → Option ℝ) (x : X)
    (u : s.U) (post : Row I) (z : ℝ) : Prop :=
  ∃ f : s.V → ℝ, (∀ v, V (g.next x u v) post = some (f v)) ∧
    IsLUB (range (fun v => g.cost post u v + f v)) z

/-- Integrate the pointwise supremum. For general distributions,
η i is the type-i law and μ is the public law on the Borel action
space. Bayes' identity holds on every measurable event. The finite
constructor writes the same
identity for distinct atoms and evaluates the integral as a sum. -/
inductive Costs (g : Plant s X I) (V : X → Row I → Option ℝ)
    (x : X) (p : Row I) : ℝ → Prop
  | finite {A : Type} [Fintype A] (m : Row A) (α : I → Row A) (u : A → s.U)
      (inj : Function.Injective u) (post : A → Row I)
      (bayes : ∀ i a, p.p i * (α i).p a = m.p a * (post a).p i)
      (z : A → ℝ) (sup : ∀ a, AtAction g V x (u a) (post a) (z a)) :
      Costs g V x p (∑ a, m.p a * z a)
  | law [MeasurableSpace s.U] [BorelSpace s.U]
      (μ : Measure s.U) [IsProbabilityMeasure μ]
      (η : I → Measure s.U) (pr : ∀ i, IsProbabilityMeasure (η i))
      (moments : MemLp (fun u : s.U => u) 2 μ) (post : s.U → Row I)
      (meas : ∀ i, Measurable (fun u => (post u).p i))
      (bayes : ∀ i, Integrable (fun u => (post u).p i) μ ∧
        ∀ e : Set s.U, MeasurableSet e →
          (∫ u in e, (post u).p i ∂μ) = p.p i * (η i).real e)
      (z : s.U → ℝ) (int : Integrable z μ)
      (sup : ∀ᵐ u ∂μ, AtAction g V x u (post u) (z u)) :
      Costs g V x p (∫ u, z u ∂μ)

/-- The event-wise Bayes identity implies that the public distribution
is the prior mixture of the type-conditional laws. -/
theorem public_law {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (η : I → Measure Ω) (m : Ω → Row I)
    (bayes : ∀ i, Integrable (fun a => (m a).p i) μ ∧
        ∀ e : Set Ω, MeasurableSet e → (∫ a in e, (m a).p i ∂μ) = p.p i * (η i).real e)
    (e : Set Ω) (he : MeasurableSet e) :
    μ.real e = ∑ i, p.p i * (η i).real e := by
  calc
    _ = ∫ a in e, ∑ i, (m a).p i ∂μ := by simp [(m _).total]
    _ = _ := by
      rw [integral_finsetSum _ (fun i _ => (bayes i).1.integrableOn)]
      simp_rw [fun i => (bayes i).2 e he]

open Classical in
def infValue (S : Set ℝ) : Option ℝ :=
  if S.Nonempty ∧ BddBelow S then some (sInf S) else none

def bellman (g : Plant s X I) : ℕ → X → Row I → Option ℝ
  | 0,x,p => some (mean p g.term x)
  | k+1,x,p => infValue {z | Costs g (bellman g k) x p z}

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem Costs.majorant {V : X → Row I → Option ℝ} {x : X} {b : ℝ}
    (h : Costs g V x p b)
    (embed : ∀ x p c, V x p = some c → Upper g n x p c) :
    Upper g (n+1) x p b := by
  have edge {u : s.U} {r : Row I} {z : ℝ} (hv : AtAction g V x u r z) (v : s.V) :
      Upper g n (g.next x u v) r (z - g.cost r u v) := by
    obtain ⟨f,eq,hs⟩ := hv
    have hi : g.cost r u v + f v ≤ z := hs.1 (mem_range_self v)
    exact .mono (embed _ _ _ (eq v)) (by linarith)
  cases h with
  | finite m α u inj post bayes z sup =>
    refine .finite m u inj post ?_ z (fun a => edge (sup a))
    intro i
    simp_rw [← bayes,← Finset.mul_sum,(α i).total,mul_one]
  | law μ η pr mom post meas bayes z int sup =>
    refine .law μ (fun u => u) mom post ?_ z int _ sup (fun _ h => edge h)
    intro i
    let _ := pr i
    exact ⟨(bayes i).1,by simpa using (bayes i).2 univ MeasurableSet.univ⟩

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem into_upper (k : ℕ) (x : X) (p : Row I) (c : ℝ)
    (eq : bellman g k x p = some c) : Upper g k x p c := by
  induction k generalizing x p c with
  | zero =>
    simp only [bellman,Option.some.injEq] at eq
    subst c
    exact .leaf x p
  | succ k ih =>
    rw [bellman,infValue] at eq
    split at eq
    · rename_i ok
      have best := isGLB_csInf ok.1 ok.2
      have h := Option.some.inj eq
      rw [h] at best
      apply Upper.limit
      intro ε pos
      have near : ∃ z, Costs g (bellman g k) x p z ∧ z ≤ c + ε := by
        by_contra! bad
        have more : c + ε ≤ c := best.2 fun z hz => (bad z hz).le
        linarith
      obtain ⟨z,cost,le⟩ := near
      exact .mono (cost.majorant ih) le
    · contradiction


/- Each candidate in the Bellman minimization is bounded below by
the value against the fixed public strategy, even away from the tree. -/
omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem bounded (low : Floor g (n+1) r) (x : X) (p : Row I) :
    mean p r x ∈ lowerBounds {z | Costs g (bellman g n) x p z} := by
  intro z hz
  exact bracket_lower g (Costs.majorant hz (into_upper n)) low

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] in
theorem no_finite_value (low : Floor g (n+1) r) (x : X) (p : Row I) :
    bellman g (n+1) x p = none ↔ ¬∃ z, Costs g (bellman g n) x p z := by
  have hb : BddBelow {z | Costs g (bellman g n) x p z} := ⟨_,bounded low x p⟩
  rw [bellman,infValue]
  split
  · rename_i h
    exact iff_of_false (by simp) (fun no => no h.1)
  · rename_i h
    exact iff_of_true rfl (fun ex => h ⟨ex,hb⟩)

/-- Direct induction for the infimum of expected suprema in Section 3.
No attainment of the response supremum or of the infimum is assumed. -/
theorem direct (tree : Policy g d cap n p q E J)
    (low : Floor g n r) (x : X) :
    ∃ c, bellman g n x p = some c ∧ mean p r x ≤ c ∧ c ≤ q.val x + E := by
  induction tree generalizing x r with
  | leaf p =>
    cases low
    rw [avg_val,add_zero]
    exact ⟨_,rfl,le_rfl,le_rfl⟩
  | @node A _ R k b E tail ae be run sub bound ih =>
    have lb := bounded low x b.p
    cases low with
    | @step _ r' r v tailLow lower =>
      let u := fun i => (b.act i).act x
      let z := fun i => (b.reduced i).val x + ((b.act i).costBound + E i)
      have each (i : A) : ∃ c, AtAction g (bellman g k) x (u i) (b.post i) c ∧ c ≤ z i := by
        choose f h using fun v => ih i tailLow (g.next x (u i) v)
        let F := fun v => g.cost (b.post i) (u i) v + f v
        have hi : z i ∈ upperBounds (range F) := by
          rintro _ ⟨w,rfl⟩
          have est := (b.act i).upper x w
          have he := b.mean i ((b.act i).actual x w)
          rw [run] at he
          change prior (b.post i).p (fun t => g.run t ((b.act i).actual x w)) = _ at he
          change _ ≤ (b.reduced i).val x + _ at est
          rw [Stage.stageCost,ae,be,← he] at est
          have hsub := (h w).2.2
          dsimp only [F,z,u,Plant.next,Plant.cost,Command.actual] at *
          linarith
        have best := isLUB_csSup (range_nonempty F) ⟨_,hi⟩
        exact ⟨_,⟨f,fun w => (h w).1,best⟩,best.2 hi⟩
      choose c hc using each
      have candidate : Costs g (bellman g k) x b.p (∑ i, b.mass.p i * c i) :=
        .finite b.mass b.α u (b.inj x) b.post b.bayes c (fun i => (hc i).1)
      have ok : {a | Costs g (bellman g k) x b.p a}.Nonempty ∧
          BddBelow {a | Costs g (bellman g k) x b.p a} :=
        ⟨⟨_,candidate⟩,⟨_,lb⟩⟩
      have val := isGLB_csInf ok.1 ok.2
      refine ⟨_,by rw [bellman,infValue,ite_eq_left ok],val.2 lb,(val.1 candidate).trans ?_⟩
      rw [avg_val,Node.allowance,← Finset.sum_add_distrib]
      simp_rw [← mul_add]
      exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hc i).2 (b.mass.nonneg i)

/-- Theorem 6.1. The ordered value is the Bellman recursion. Both
unilateral improvements use the same simultaneous policy pair. -/
theorem strategy_gap (tree : Policy g d cap ρ.length p q E J)
    (opp : Against g τ e ρ r) (x : X) :
    let j := prior p.p (J x (tree.playAffine ρ x))
    let L := mean p r x
    ∃ U B, bellman g ρ.length x p = some U ∧ IsLUB (tree.simultaneousCosts x) B ∧
      IsLeast (mixedCosts p.p (fun i => outcomes (fixedOpponent ρ τ e i) (g.term i) x)) L ∧
      L ≤ U ∧ U ≤ q.val x + E ∧
      0 ≤ j - L ∧ 0 ≤ B - j ∧ (j-L) + (B-j) ≤ q.val x + E - L := by
  intro j L
  obtain ⟨U,eq,lo,hi⟩ := direct tree opp.floor x
  obtain ⟨_,B,_,sup,br,_,_,gap⟩ := paired_certificate tree opp x
  exact ⟨U,B,eq,sup,br,lo,hi,gap⟩

end Signaling.Primal
