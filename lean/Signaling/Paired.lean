import Signaling.BellmanBounds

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

namespace Policy

/-- P2 must use the same action across current branches. Each branch
has its own continuation because the actions then become public. -/
def simultaneous (tree : Policy g d cap n p q E J) : R → Prop := by
  induction tree with
  | leaf => exact fun _ => True
  | node _ _ _ _ _ _ _ _ ih =>
    exact fun a => (∃ v, ∀ i, (a i).1 = v) ∧ ∀ i, ih i (a i).2

def command : List (PublicStep X s.U s.V) → X → s.V
  | [],_ => 0
  | a :: _,x => a.D x + a.d

def playAffine (tree : Policy g d cap n p q E J) :
    List (PublicStep X s.U s.V) → X → R := by
  induction tree with
  | leaf => exact fun _ _ => ()
  | node b _ _ _ _ _ _ _ ih =>
    exact fun l x i =>
      (command l x,ih i l.tail (b.nextState x i (command l x)))

theorem admissible (tree : Policy g d cap n p q E J) (l : List (PublicStep X s.U s.V)) (x : X) :
    tree.simultaneous (tree.playAffine l x) := by
  induction tree generalizing l x with
  | leaf => trivial
  | node b _ _ _ _ _ _ _ ih =>
    exact ⟨⟨command l x,fun _ => rfl⟩,fun i => ih i l.tail _⟩

theorem paired_lower (tree : Policy g d cap n p q E J) (opp : Against g τ e ρ r)
    (len : n = ρ.length) (x : X) (t : I) :
    (r t).val x ≤ J x (tree.playAffine ρ x) t := by
  induction tree generalizing ρ r x with
  | leaf p =>
    cases opp with
    | leaf => exact le_rfl
    | step => simp at len
  | @node A _ R k b E tail ae be run sub bound ih =>
    cases opp with
    | leaf => simp at len
    | @step l r a rec dyn stage pos =>
      have eq : k = l.length := Nat.succ.inj len
      let v := a.D x + a.d
      let y := fun i => b.nextState x i v
      let m := fun i => (b.act i).act x
      change _ ≤ ∑ i, (b.α t).p i *
        (b.run t ((m i).val + v.val) + tail i (y i) ((sub i).playAffine l (y i)) t)
      calc
        _ = ∑ i, (b.α t).p i * (((a.against τ (e t)).update (r t) (pos t)).val x) := by
          rw [← Finset.sum_mul,(b.α t).total,one_mul]
        _ ≤ _ := by
          apply Finset.sum_le_sum
          intro i _
          have h := ((a.against τ (e t)).optimal (r t) (pos t) x).2 (mem_range_self (m i))
          change _ ≤ (a.against τ (e t)).running x (m i) +
            (r t).val ((a.against τ (e t)).nextState x (m i)) at h
          rw [stage,dyn] at h
          have same : y i = g.next x (m i) v := by
            dsimp only [y,Node.nextState]
            rw [ae,be]
            rfl
          rw [run]
          refine mul_le_mul_of_nonneg_left (h.trans (add_le_add_right ?_ _)) ((b.α t).nonneg i)
          rw [← show y i = g.next x (m i) (a.D x+a.d) from same]
          exact ih i rec eq _

def simultaneousCosts (tree : Policy g d cap n p q E J) (x : X) : Set ℝ :=
  {b | ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ)
      (π : Ω → R), (∀ ω, tree.simultaneous (π ω)) ∧
      Integrable (fun ω => prior p.p (J x (π ω))) μ ∧
      b = ∫ ω, prior p.p (J x (π ω)) ∂μ}

theorem ignore_current (tree : Policy g d cap n p q E J) (x : X) :
    tree.simultaneousCosts x ⊆ responses p J x := by
  rintro _ ⟨Ω,m,μ,pr,π,_,int,rfl⟩
  exact ⟨Ω,m,μ,pr,π,int,rfl⟩

theorem contains_pair (tree : Policy g d cap n p q E J) (x : X) :
    prior p.p (J x (tree.playAffine ρ x)) ∈ tree.simultaneousCosts x :=
  ⟨Unit,inferInstance,Measure.dirac (),inferInstance,fun _ => tree.playAffine ρ x,
    fun _ => tree.admissible ρ x,integrable_const _,by simp⟩
end Policy

/-- Construct the pair, information restriction and unilateral
response classes from the same tree and opponent. -/
theorem paired_certificate (tree : Policy g d cap ρ.length p q E J)
    (opp : Against g τ e ρ r) (x : X) :
    let j := prior p.p (J x (tree.playAffine ρ x))
    let L := mean p r x
    ∃ U B, IsGLB {z | Upper g ρ.length x p z} U ∧ IsLUB (tree.simultaneousCosts x) B ∧
      IsLeast (mixedCosts p.p (fun i => outcomes (fixedOpponent ρ τ e i) (g.term i) x)) L ∧
      L ≤ U ∧ U ≤ q.val x + E ∧
      0 ≤ j - L ∧ 0 ≤ B - j ∧ (j-L) + (B-j) ≤ q.val x + E - L := by
  intro j L
  obtain ⟨U,val,lo,hi⟩ := value_bracket tree opp.floor x
  obtain ⟨B,hB,_,cost,_⟩ := tree.executed.worst_response x
  have br := (shared_response ρ τ e p g.term r x opp.recursion).2
  have upper : B ∈ upperBounds (tree.simultaneousCosts x) :=
    fun _ hv => hB.1 (tree.ignore_current x hv)
  have pair : j ∈ tree.simultaneousCosts x := tree.contains_pair x
  have best := isLUB_csSup (Set.nonempty_of_mem pair) ⟨_,upper⟩
  have jl : L ≤ j := Finset.sum_le_sum fun t _ =>
    mul_le_mul_of_nonneg_left (tree.paired_lower opp rfl x t) (p.nonneg t)
  exact ⟨_,_,val,best,br,lo,hi,sub_nonneg.mpr jl,sub_nonneg.mpr (best.1 pair),
    by linarith [best.2 upper]⟩
end Signaling.Primal
