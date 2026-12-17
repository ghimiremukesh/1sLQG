import Signaling.Augmented
import Signaling.Timings

noncomputable section
namespace Signaling.Binary.Physical
open MeasureTheory
open scoped RealInnerProductSpace

variable {X W V P Q : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [MeasurableSpace W] [BorelSpace W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
    [MeasurableSpace V] [BorelSpace V]

def advance (g : Dynamics X W V) (J : X → P → Q → ℝ)
    (x : X) : (V → W × P) → (V × (W → Q)) → ℝ :=
  extend g.cost (fun a b => J (g.next x a b))

/-- A simultaneous P1 action is constant in the current P2 announcement.
Continuation plans can use it after both controls become public. -/
def simultaneous (s : P → Prop) (f : V → W × P) :=
  (∃ u, ∀ v, (f v).1 = u) ∧ ∀ v, s (f v).2

/-- Realized controls are zero after termination. -/
def controls (tail : P → Q → ℕ → W × V) (f : V → W × P) (g : V × (W → Q)) : ℕ → W × V
  | 0 => ((f g.1).1,g.1)
  | n+1 => tail (f g.1).2 (g.2 (f g.1).1) n

def square {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (T : P → Q → ℕ → W × V) (f : Ω → P) (g : Ω → Q) :=
  ∀ k, MemLp (fun ω => (T (f ω) (g ω) k).1) 2 μ ∧
    MemLp (fun ω => (T (f ω) (g ω) k).2) 2 μ

/-- The two costs are evaluated on the physical dynamics. The only
tests in the backward pass are the two ordered control pivots. -/
inductive Grid (W V : Type) [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [MeasurableSpace W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
    [MeasurableSpace V] (l r : Quad X) : {P Q : Type} →
    Test P → Test Q → (P → Prop) → (P → Q → ℕ → W × V) → Quad (Aug X) →
    (X → P → Q → ℝ) → (X → P → Q → ℝ) → Prop
  | leaf (same : l.P = r.P) :
      Grid W V l r doneTest doneTest (fun _ => True) (fun _ _ _ => (0,0)) (terminal l r)
        (fun x _ _ => l.val x) (fun x _ _ => r.val x)
  | move {P Q : Type} {M : Test P} {N : Test Q} {s : P → Prop}
      {tail : P → Q → ℕ → W × V} {J K : X → P → Q → ℝ} {q : Quad (Aug X)} (g : Dynamics X W V)
      (pos : Strict (minPlayer W) (g.second.toStage.H q))
      (neg : Strict (maxPlayer V)
        (g.first.toStage.H (convexify (g.second.toStage.reduce q pos) axis)))
      (sub : Grid W V l r M N s tail q J K) :
      Grid W V l r (after M) (before N) (simultaneous s) (controls tail)
        (g.first.toStage.reduce (convexify (g.second.toStage.reduce q pos) axis) neg)
        (advance g J) (advance g K)

variable {M : Test P} {N : Test Q} {s : P → Prop} {T : P → Q → ℕ → W × V} {l r : Quad X}
    {J K : X → P → Q → ℝ} {q : Quad (Aug X)}

omit [FiniteDimensional ℝ X] [FiniteDimensional ℝ W] [FiniteDimensional ℝ V]
    [MeasurableSpace W] [BorelSpace W] [MeasurableSpace V] [BorelSpace V] in
theorem advance_eq (g : Dynamics X W V) (A : Aug X → P → Q → ℝ)
    (eq : ∀ x, A (start x) = J x) (x : X) :
    cont axis g.second g.first A (start x) = advance g J x := by
  funext f h
  simp only [cont,advance,extend,g.transition,g.running,eq]

omit [BorelSpace W] [BorelSpace V] in
theorem Grid.compile (h : Grid W V l r M N s T q J K) :
    ∃ A B : Aug X → P → Q → ℝ, Game axis W V M N q A B ∧
      (∀ x, A (start x) = J x) ∧ (∀ x, B (start x) = K x) := by
  induction h with
  | leaf same =>
    refine ⟨_,_,.leaf (terminal l r) (zero_curvature l r),?_,?_⟩
    · intro x
      funext a b
      simpa [avg] using terminal_mean l r same x (-1)
    · intro x
      funext a b
      simpa [avg] using terminal_mean l r same x 1
  | move g pos neg _ ih =>
    obtain ⟨A,B,base,hA,hB⟩ := ih
    exact ⟨_,_,.step g.second g.first pos neg base,advance_eq g A hA,advance_eq g B hB⟩

/-- Both inequalities use the same plans for arbitrary compatible
private randomization. The P1 deviations on the lower side can even
observe the current announcement. -/
theorem Grid.security (h : Grid W V l r M N s T q J K) (x : X) (m : ℝ) (hm : m ∈ means) :
    ∃ p t : P, ∃ g : Q,
      M.ok (fun _ : Unit => p) ∧ M.ok (fun _ : Unit => t) ∧ N.ok (fun _ : Unit => g) ∧
      ∀ (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ],
        (∀ y : Ω → Q, Integrable (fun ω => avg m (J x p (y ω)) (K x t (y ω))) μ →
          (∫ ω, avg m (J x p (y ω)) (K x t (y ω)) ∂μ) ≤ (line q axis (start x)).val m) ∧
        (∀ a b : Ω → P, Integrable (fun ω => avg m (J x (a ω) g) (K x (b ω) g)) μ →
          (line q axis (start x)).val m ≤ ∫ ω, avg m (J x (a ω) g) (K x (b ω) g) ∂μ) := by
  let _ : MeasurableSpace (Aug X) := borel _
  let _ : BorelSpace (Aug X) := ⟨rfl⟩
  obtain ⟨A,B,game,hA,hB⟩ := h.compile
  have sec := game.security unit (start x) (orth x) m hm
  rw [hA,hB] at sec
  exact sec

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

omit [MeasurableSpace W] [BorelSpace W] [MeasurableSpace V] [BorelSpace V]
    [FiniteDimensional ℝ X] in
theorem running_integrable (g : Dynamics X W V) {a : Ω → W} {b : Ω → V}
    (ha : MemLp a 2 μ) (hb : MemLp b 2 μ) :
    Integrable (fun ω => g.cost (a ω) (b ω)) μ := by
  have i := quadratic_integrable (⟨g.R,0,0,g.symR⟩ : Quad W) ha
  have j := quadratic_integrable (⟨g.S,0,0,g.symS⟩ : Quad V) hb
  simpa [Dynamics.cost,Quad.val,cost] using (i.sub j).const_mul g.τ

omit [BorelSpace W] [BorelSpace V] in
theorem Grid.integrable (h : Grid W V l r M N s T q J K) {f : Ω → P} {g : Ω → Q}
    (hs : square μ T f g) {x : Ω → X} (hx : MemLp x 2 μ) :
    Integrable (fun ω => J (x ω) (f ω) (g ω)) μ ∧
    Integrable (fun ω => K (x ω) (f ω) (g ω)) μ := by
  induction h generalizing x with
  | leaf => exact ⟨quadratic_integrable l hx,quadratic_integrable r hx⟩
  | @move P Q M N s tail J K q d pos neg sub ih =>
    let a := fun ω => (f ω (g ω).1).1
    let b := fun ω => (g ω).1
    have ha : MemLp a 2 μ := (hs 0).1
    have hb : MemLp b 2 μ := (hs 0).2
    have stage := running_integrable d ha hb
    have next : MemLp (fun ω => d.next (x ω) (a ω) (b ω)) 2 μ :=
      ((hx.continuousLinearMap_comp d.A.toContinuousLinearMap).add
        (ha.continuousLinearMap_comp d.B₁.toContinuousLinearMap)).add
        (hb.continuousLinearMap_comp d.B₂.toContinuousLinearMap)
    have costs := ih (f := fun ω => (f ω (b ω)).2) (g := fun ω => (g ω).2 (a ω))
      (fun k => hs (k+1)) next
    exact ⟨stage.add costs.1,stage.add costs.2⟩

omit [BorelSpace W] [BorelSpace V] in
theorem Grid.average_integrable (h : Grid W V l r M N s T q J K) (x : X) (m : ℝ)
    {a b : Ω → P} {y : Ω → Q} (ha : square μ T a y) (hb : square μ T b y) :
    Integrable (fun ω => avg m (J x (a ω) (y ω)) (K x (b ω) (y ω))) μ :=
  ((h.integrable ha (memLp_const x)).1.const_mul ((1-m)/2)).add
    ((h.integrable hb (memLp_const x)).2.const_mul ((1+m)/2))

/-- Costs secured in lower play. Every P2 candidate must be compatible
with the two informed plans p and t used for the upper inequality.
The other deviations can use arbitrary independent private seeds. -/
def floors (M : Test P) (N : Test Q) (A B : P → Q → ℝ) (T : P → Q → ℕ → W × V)
    (m : ℝ) (p t : P) : Set ℝ :=
  {c | ∃ (Ω : Type) (_ : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ)
      (y : Ω → Q), N.ok y ∧ square μ T (fun _ => p) y ∧ square μ T (fun _ => t) y ∧
      ∀ (Z : Type) [MeasurableSpace Z] (ν : Measure Z) [IsProbabilityMeasure ν]
        (a b : Z → P), M.ok a → M.ok b →
          square (ν.prod μ) T (fun z => a z.1) (fun z => y z.2) →
          square (ν.prod μ) T (fun z => b z.1) (fun z => y z.2) →
          c ≤ ∫ z, avg m (A (a z.1) (y z.2)) (B (b z.1) (y z.2)) ∂(ν.prod μ)}

/-- Proposition C.1. The deterministic P2 plan attains the lower
value. It also protects that value against every simultaneous plan.
Only the lower game is asserted to have this value here. -/
theorem Grid.attains (h : Grid W V l r M N s T q J K) (x : X) (m : ℝ) (hm : m ∈ means) :
    let L := (line q axis (start x)).val m
    ∃ p t : P, ∃ g : Q,
      M.ok (fun _ : Unit => p) ∧ M.ok (fun _ : Unit => t) ∧ N.ok (fun _ : Unit => g) ∧
      avg m (J x p g) (K x t g) = L ∧
      IsGreatest (floors M N (J x) (K x) T m p t) L ∧
      ∀ (o : Timing.Order) (Z : Type) [MeasurableSpace Z] (ν : Measure Z)
        [IsProbabilityMeasure ν] (a b : Z → P),
        (o = .simultaneous → ∀ z, s (a z) ∧ s (b z)) →
        square ν T a (fun _ => g) → square ν T b (fun _ => g) →
        L ≤ ∫ z, avg m (J x (a z) g) (K x (b z) g) ∂ν := by
  intro L
  obtain ⟨p,t,g,mp,mt,mg,sec⟩ := h.security x m hm
  have up := (sec Unit (Measure.dirac ())).1 (fun _ => g) (integrable_const _)
  have lo := (sec Unit (Measure.dirac ())).2 (fun _ => p) (fun _ => t) (integrable_const _)
  have eq : avg m (J x p g) (K x t g) = L := by simpa using le_antisymm up lo
  refine ⟨p,t,g,mp,mt,mg,eq,⟨?_,?_⟩,?_⟩
  · refine ⟨Unit,inferInstance,Measure.dirac (),inferInstance,fun _ => g,mg,
      fun _ => ⟨memLp_const _,memLp_const _⟩,fun _ => ⟨memLp_const _,memLp_const _⟩,?_⟩
    intro Z _ ν _ a b _ _ ha hb
    exact (sec (Z × Unit) (ν.prod (Measure.dirac ()))).2
      (fun z => a z.1) (fun z => b z.1) (h.average_integrable x m ha hb)
  · rintro c ⟨Ω,ms,μ,pr,y,_,hp,ht,safe⟩
    have int := h.average_integrable x m hp ht
    let F := fun ω => avg m (J x p (y ω)) (K x t (y ω))
    have lower := safe Unit (Measure.dirac ()) (fun _ => p) (fun _ => t) mp mt
      (fun k => ⟨(hp k).1.comp_snd _,(hp k).2.comp_snd _⟩)
      (fun k => ⟨(ht k).1.comp_snd _,(ht k).2.comp_snd _⟩)
    change c ≤ ∫ z : Unit × Ω, F z.2 ∂((Measure.dirac ()).prod μ) at lower
    rw [integral_fun_snd] at lower
    simpa [F] using lower.trans (by simpa [F] using (sec Ω μ).1 y int :
      _ ≤ (line q axis (start x)).val m)
  · intro _ Z _ ν _ a b _ ha hb
    exact (sec Z ν).2 a b (h.average_integrable x m ha hb)

end Signaling.Binary.Physical
