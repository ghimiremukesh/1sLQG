import Signaling.Penalty
import Signaling.Family
import Signaling.Decode

noncomputable section
namespace Signaling.Execution
open Logits
open scoped RealInnerProductSpace

variable {X W : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] {s : Players W} {d : Parts s}
    {g : Stage X W} {q : Quad X}

def nominal (d : Parts s) (g : Stage X W) (q : Quad X) (st : Strict s (g.H q))
    (x : X) : s.U := ⟨d.one (feedback g q st x),d.left _⟩

/-- The codebook gives the actual public command. A spectral upper
bound for the Schur complement suffices for the penalty. -/
structure Command (d : Parts s) (g : Stage X W) (q : Quad X) where
  st : Strict s (g.H q)
  act : X → s.U
  b : ℝ
  dist : ∀ x, ‖act x - nominal d g q st x‖ ≤ b
  κ : ℝ
  pos : 0 ≤ κ
  spec : ∀ u ∈ s.U, schur (g.symH q) st u ≤ κ * ‖u‖^2

namespace Command
variable (a : Command d g q)
def costBound := a.κ * a.b^2/2
def actual (x : X) (v : s.V) : W := (a.act x).val + v.val
def reference (x : X) : s.V :=
  ⟨d.two (feedback g q a.st x),d.right _⟩

def edge (x : X) : Edge s where
  H := g.H q
  sym := g.symH q
  st := a.st
  d := (a.act x - nominal d g q a.st x).val
  hd := (a.act x - nominal d g q a.st x).property
  b := a.b
  dist := a.dist x
  κ := a.κ
  pos := a.pos
  maxeig := a.spec

theorem centered (x : X) (v : s.V) :
    g.stageCost q x (a.actual x v) =
      (g.reduce q a.st).val x + (a.edge x).inc (v-a.reference x) := by
  let z := feedback g q a.st x
  have hz : g.H q z = -(g.F q x + g.h q) := by simp [z,feedback]
  have split : a.actual x v = z + ((a.edge x).d + (v-a.reference x).val) := by
    change (a.act x).val + v.val = z + ((a.act x).val - d.one z + (v.val - d.two z))
    have e := d.add z
    calc
      _ = (d.one z + d.two z) + ((a.act x).val - d.one z + (v.val - d.two z)) := by abel
      _ = _ := by rw [e]
  have base : g.stageCost q x z = (g.reduce q a.st).val x := (g.edge q a.st x).2
  rw [split,g.expand,completion (g.symH q) _ _ _ hz,← base,g.expand]
  rfl

theorem upper (x : X) (v : s.V) :
    g.stageCost q x (a.actual x v) ≤ (g.reduce q a.st).val x + a.costBound := by
  rw [a.centered]
  exact add_le_add_right ((a.edge x).bounds.2 _) _

theorem lower (x : X) :
    (g.reduce q a.st).val x ≤ g.stageCost q x (a.actual x (a.reference x)) := by
  rw [a.centered,sub_self]
  exact le_add_of_nonneg_right (a.edge x).bounds.1

theorem uniform_bound {b κ : ℝ} (x : X) (hb : a.b ≤ b) (hk : a.κ ≤ κ) :
    a.costBound ≤ κ * b^2/2 := by
  have bpos := (norm_nonneg _).trans (a.dist x)
  unfold costBound
  gcongr
  exact a.pos.trans hk
end Command

/-- A P2 action table indexed by decoded branches is implementable
using only the public action. No private label is supplied to P2. -/
theorem observable {A U V : Type} [Fintype A] [MeasurableSpace U]
    [MeasurableSingletonClass U] [MeasurableSpace V]
    (act : A → U) (inj : Function.Injective act) (v : A → V) (fallback : V) :
    ∃ f : U → V, Measurable f ∧ ∀ i, f (act i) = v i := by
  classical
  let f := fun u => if h : ∃ a, act a = u then v h.choose else fallback
  have eq (i) : f (act i) = v i := by
    have h : ∃ a, act a = act i := ⟨i,rfl⟩
    simp [f,h,inj h.choose_spec]
  refine ⟨f,?_,eq⟩
  intro t _
  have finite : (Set.range act).Finite := Set.finite_range _
  by_cases h : fallback ∈ t
  · apply MeasurableSet.of_compl
    apply Set.Finite.measurableSet (finite.subset _)
    intro u hu
    by_contra bad
    exact hu (show f u ∈ t by simpa only [f,dite_eq_right (show ¬ ∃ a, act a = u from bad)] using h)
  · apply Set.Finite.measurableSet (finite.subset _)
    intro u hu
    by_contra bad
    exact h (by simpa only [Set.mem_preimage,f,dite_eq_right (show ¬ ∃ a, act a = u from bad)] using hu)

/-- Construct the whole codebook at a node from the nominal saddle
controls. The row radius is fixed by the zero-based prototype index. -/
theorem codebook [MeasurableSpace X] [BorelSpace X]
    [MeasurableSpace W] [BorelSpace W] {n : ℕ}
    (d : Parts s) (g : Fin n → Stage X W) (q : Fin n → Quad X)
    (st : ∀ i, Strict s ((g i).H (q i))) (κ : Fin n → ℝ) (pos : ∀ i, 0 ≤ κ i)
    (spec : ∀ i u, u ∈ s.U → schur ((g i).symH (q i)) (st i) u ≤ κ i * ‖u‖^2)
    {e : s.U} (he : ‖e‖ = 1) {δ : ℝ} (hd : 0 < δ) :
    ∃ a : ∀ i, Command d (g i) (q i),
      (∀ i, Measurable (a i).act) ∧
      (∀ x, Function.Injective (fun i => (a i).act x)) ∧
      (∀ i, (a i).b = 3*(i.val:ℝ)*δ ∧ (a i).κ = κ i) := by
  let u := fun x i => nominal d (g i) (q i) (st i) x
  have mu (i) : Measurable (fun x => u x i) := by
    have cf : Continuous (fun x => feedback (g i) (q i) (st i) x) :=
      ((solver ((g i).symH (q i)) (st i)).toContinuousLinearEquiv.continuous.comp
        (((g i).F (q i)).continuous_of_finiteDimensional.add continuous_const)).neg
    exact (d.one.continuous.comp cf).measurable.subtype_mk
  obtain ⟨y,my,sep,bnd⟩ := measurable_encoding he hd u mu
  exact ⟨fun i => ⟨st i,fun x => y x i,3*(i.val:ℝ)*δ,
    fun x => by rw [← dist_eq_norm]; exact bnd x i,κ i,pos i,spec i⟩,
    my,fun x => decode_unique (y x) hd (sep x),fun _ => ⟨rfl,rfl⟩⟩
end Signaling.Execution
