import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Tactic.Linarith

/-! A Borel choice function for a closed graph with nonempty fibers.
The points selected at each scale need not belong to the graph. Their
distance from a witness vanishes and the centers form a Cauchy sequence. -/
namespace Signaling
open Set Metric Topology Filter
variable {X Y : Type*} [TopologicalSpace X] [MetricSpace Y] [ProperSpace Y]
    [MeasurableSpace X] [BorelSpace X] [MeasurableSpace Y] [BorelSpace Y]

omit [MeasurableSpace X] [BorelSpace X] [MeasurableSpace Y] [BorelSpace Y] in
theorem hits_closed {R : X → Y → Prop} (h : IsClosed {p : X × Y | R p.1 p.2})
    (y : Y) (r : ℝ) : IsClosed {x | ∃ z, R x z ∧ dist z y ≤ r} := by
  let B := closedBall y r
  let : CompactSpace B := isCompact_iff_compactSpace.mp (isCompact_closedBall y r)
  have eq : {x | ∃ z, R x z ∧ dist z y ≤ r} =
      Prod.fst '' {p : X × B | R p.1 p.2.val} := by
    ext x
    constructor
    · rintro ⟨z,hz,hd⟩
      exact ⟨(x,⟨z,hd⟩),hz,rfl⟩
    · rintro ⟨⟨x,⟨z,hd⟩⟩,hz,rfl⟩
      exact ⟨z,hz,hd⟩
  rw [eq]
  apply isClosedMap_fst_of_compactSpace
  exact h.preimage (show Continuous (fun p : X × B => (p.1,p.2.val)) by fun_prop)

variable [Nonempty Y] [SecondCountableTopology Y]
theorem closed_selection {R : X → Y → Prop}
    (closed : IsClosed {p : X × Y | R p.1 p.2}) (existsY : ∀ x, ∃ y, R x y) :
    ∃ f : X → Y, Measurable f ∧ ∀ x, R x (f x) := by
  classical
  obtain ⟨d,dense⟩ := TopologicalSpace.exists_dense_seq Y
  let r := fun k : ℕ => (1/2 : ℝ)^k
  have pos (k : ℕ) : 0 < r k := by unfold r; positivity
  let near := fun k x y => ∃ z, R x z ∧ dist z y ≤ r k
  let Approx := fun k => {f : X → Y // Measurable f ∧ ∀ x, near k x (f x)}
  have first : Nonempty (Approx 0) := by
    have hit (x) : ∃ i, near 0 x (d i) := by
      obtain ⟨z,hz⟩ := existsY x
      obtain ⟨i,hi⟩ := dense.exists_dist_lt z (pos 0)
      exact ⟨i,z,hz,hi.le⟩
    have hm := measurable_find (p := fun x i => near 0 x (d i)) hit
      (fun i => (hits_closed closed (d i) (r 0)).measurableSet)
    exact ⟨⟨_,(measurable_of_countable d).comp hm,fun x => Nat.find_spec (hit x)⟩⟩
  have more (k) (f : Approx k) :
      ∃ g : Approx (k+1), ∀ x, dist (f.val x) (g.val x) ≤ 2*r k := by
    let ok := fun x i => near (k+1) x (d i) ∧ dist (f.val x) (d i) ≤ 2*r k
    have hit (x) : ∃ i, ok x i := by
      obtain ⟨z,hz,hf⟩ := f.property.2 x
      obtain ⟨i,hi⟩ := dense.exists_dist_lt z (pos (k+1))
      refine ⟨i,⟨z,hz,hi.le⟩,?_⟩
      have eq : r (k+1) = r k * (1/2) := pow_succ _ _
      rw [dist_comm] at hf
      linarith [dist_triangle (f.val x) z (d i),pos k]
    have hm := measurable_find (p := ok) hit (fun i =>
      (hits_closed closed (d i) (r (k+1))).measurableSet.inter
        (measurableSet_le (f.property.1.dist measurable_const) measurable_const))
    exact ⟨⟨_,(measurable_of_countable d).comp hm,fun x => (Nat.find_spec (hit x)).1⟩,
      fun x => (Nat.find_spec (hit x)).2⟩
  let f : ∀ k, Approx k := Nat.rec (motive := Approx) (Classical.choice first)
    (fun k a => (more k a).choose)
  have seq (x) : CauchySeq (fun k => (f k).val x) :=
    cauchySeq_of_le_geometric (1/2) 2 (by norm_num) (fun k => (more k (f k)).choose_spec x)
  choose g hg using fun x => cauchySeq_tendsto_of_complete (seq x)
  refine ⟨g,measurable_of_tendsto_metrizable (f := fun k => (f k).val)
      (fun k => (f k).property.1) (tendsto_pi_nhds.mpr hg),?_⟩
  intro x
  choose z hz hd using fun k => (f k).property.2 x
  have hr : Tendsto r atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  have conv : Tendsto z atTop (𝓝 (g x)) := by
    apply tendsto_iff_dist_tendsto_zero.mpr
    have lim := hr.add (tendsto_iff_dist_tendsto_zero.mp (hg x))
    rw [add_zero] at lim
    exact squeeze_zero (fun _ => dist_nonneg)
      (fun k => (dist_triangle _ ((f k).val x) _).trans (add_le_add (hd k) le_rfl)) lim
  exact closed.mem_of_tendsto (tendsto_const_nhds.prodMk_nhds conv)
    (Eventually.of_forall fun k => hz k)
end Signaling
