import Signaling.Execution

noncomputable section
namespace Signaling.Binary
open MeasureTheory
open scoped RealInnerProductSpace

/-- A policy family is measurable if each individual decision is jointly
measurable in the initial parameter and the observed control history.
This avoids putting a sigma algebra on a space of arbitrary functions. -/
structure Test (P : Type) where
  ok : ∀ {Z : Type}, [MeasurableSpace Z] → (Z → P) → Prop

variable {W V X P Q : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [MeasurableSpace X] [BorelSpace X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [MeasurableSpace W] [BorelSpace W] [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] [MeasurableSpace V] [BorelSpace V]

def before (M : Test Q) : Test (V × (W → Q)) :=
  ⟨fun {Z} [_] g => Measurable (fun z => (g z).1) ∧
    M.ok (fun p : Z × W => (g p.1).2 p.2)⟩

def after (M : Test P) : Test (V → W × P) :=
  ⟨fun {Z} [_] f => Measurable (fun p : Z × V => (f p.1 p.2).1) ∧
    M.ok (fun p : Z × V => (f p.1 p.2).2)⟩

def doneTest : Test Unit := ⟨fun _ => True⟩

def cont (e : X) (u : Lift X W e) (v : Lift X V e) (J : X → P → Q → ℝ)
    (x : X) : (V → W × P) → (V × (W → Q)) → ℝ :=
  extend (fun a b => v.run b + u.run a) (fun a b => J (u.go (v.go x b) a))

inductive Game (e : X) (W V : Type) [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [MeasurableSpace W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
    [MeasurableSpace V] : {P Q : Type} → Test P → Test Q → Quad X →
      (X → P → Q → ℝ) → (X → P → Q → ℝ) → Prop
  | leaf (q : Quad X) (noSq : ⟪e,q.P e⟫ = 0) :
      Game e W V doneTest doneTest q
        (fun x _ _ => q.val (x+(-1:ℝ) • e)) (fun x _ _ => q.val (x+(1:ℝ) • e))
  | step {P Q : Type} {M : Test P} {N : Test Q} {J K : X → P → Q → ℝ}
      {q : Quad X} (u : Lift X W e) (v : Lift X V e)
      (pos : Strict (minPlayer W) (u.toStage.H q))
      (neg : Strict (maxPlayer V) (v.toStage.H (convexify (u.toStage.reduce q pos) e)))
      (sub : Game e W V M N q J K) :
      Game e W V (after M) (before N)
        (v.toStage.reduce (convexify (u.toStage.reduce q pos) e) neg)
        (cont e u v J) (cont e u v K)

variable {M : Test P} {N : Test Q} {J K : X → P → Q → ℝ} {q : Quad X} {e : X}

omit [MeasurableSpace X] [BorelSpace X] [BorelSpace W] [BorelSpace V] in
theorem Game.recursion (h : Game e W V M N q J K) (he : ⟪e,e⟫ = 1) (x : X) (hx : ⟪e,x⟫ = 0) :
    Rec (J x) (K x) (line q e x) := by
  induction h generalizing x with
  | leaf q sq => exact terminal q x sq
  | step u v pos neg _ ih =>
    exact lq_step u v _ pos neg he x hx _ _ (fun a b =>
      ih _ (u.disjoint _ (v.disjoint x hx b) a))

omit [BorelSpace X] [MeasurableSpace X] [BorelSpace W] [MeasurableSpace W] in
theorem go_cont (g : Lift X W e) : Continuous (Function.uncurry g.go) :=
  (g.A.continuous_of_finiteDimensional.comp continuous_fst).add
    (g.B.continuous_of_finiteDimensional.comp continuous_snd)

omit [BorelSpace X] [MeasurableSpace X] [BorelSpace W] [MeasurableSpace W]
    [FiniteDimensional ℝ X] in
theorem run_cont (g : Lift X W e) : Continuous g.run := by
  have d := g.D.continuous_of_finiteDimensional
  unfold Lift.run; fun_prop

theorem Game.lower_plan (h : Game e W V M N q J K) (he : ⟪e,e⟫ = 1) :
    ∃ g : X → ℝ → ℝ → Q,
      (∀ {Z : Type} [MeasurableSpace Z] (x : Z → X) (l r : Z → ℝ),
        Measurable x → Measurable l → Measurable r → N.ok (fun z => g (x z) (l z) (r z))) ∧
      ∀ x, ⟪e,x⟫ = 0 → ∀ l r, (∀ s ∈ means, avg s l r ≤ (line q e x).val s) →
        ∀ p, l ≤ J x p (g x l r) ∧ r ≤ K x p (g x l r) := by
  induction h with
  | leaf q sq =>
    refine ⟨fun _ _ _ => (),fun _ _ _ _ _ _ => trivial,fun x _ l r safe _ => ?_⟩
    have a := safe (-1) (by norm_num [means])
    have b := safe 1 (by norm_num [means])
    rw [line_val] at a b
    unfold avg at a b
    constructor <;> linarith
  | @step P Q M N J K q u v pos neg _ ih =>
    obtain ⟨tail,mt,sec⟩ := ih
    obtain ⟨f,mf,safe⟩ := guarantee_action u v q pos neg he
    let g := fun x l r =>
      let b := f (x,l,r)
      (b, fun a => tail (u.go (v.go x b) a) (l-(v.run b+u.run a)) (r-(v.run b+u.run a)))
    refine ⟨g,?_,?_⟩
    · intro Z m x l r mx ml mr
      let b := fun z => f (x z,l z,r z)
      have mb : Measurable b := mf.comp (mx.prodMk (ml.prodMk mr))
      have ms : Measurable (fun z : Z × W => v.run (b z.1)+u.run z.2) :=
        ((run_cont v).measurable.comp (mb.comp measurable_fst)).add
          ((run_cont u).measurable.comp measurable_snd)
      have mx' : Measurable (fun z : Z × W => u.go (v.go (x z.1) (b z.1)) z.2) :=
        (go_cont u).measurable.comp
          ((((go_cont v).measurable.comp (mx.prodMk mb)).comp measurable_fst).prodMk measurable_snd)
      exact ⟨mb,mt _ _ _ mx' ((ml.comp measurable_fst).sub ms) ((mr.comp measurable_fst).sub ms)⟩
    · intro x hx l r prior p
      let b := f (x,l,r)
      let a := (p b).1
      obtain ⟨left,right⟩ := sec (u.go (v.go x b) a) (u.disjoint _ (v.disjoint _ hx _) _)
        _ _ (safe x hx l r prior a) (p b).2
      exact ⟨sub_le_iff_le_add'.mp left,sub_le_iff_le_add'.mp right⟩

def Adapted (M : Test P) (p : X → ℝ → P) :=
  ∀ {Z : Type} [MeasurableSpace Z] (x : Z → X) (m : Z → ℝ), Measurable x →
    Measurable m → M.ok (fun z => p (x z) (m z))

theorem Game.upper_plan (h : Game e W V M N q J K) (he : ⟪e,e⟫ = 1) :
    ∃ p r : X → ℝ → P, Adapted M p ∧ Adapted M r ∧
      ∀ x, ⟪e,x⟫ = 0 → ∀ m ∈ means, ∀ g,
        avg m (J x (p x m) g) (K x (r x m) g) ≤ (line q e x).val m := by
  induction h with
  | leaf q sq =>
    refine ⟨fun _ _ => (),fun _ _ => (),fun _ _ _ _ => trivial,fun _ _ _ _ => trivial,?_⟩
    intro x _ m _ _
    dsimp only
    rw [← line_val,← line_val]
    simp only [line,Poly.val,avg,sq]
    apply le_of_eq; ring
  | @step P Q M N J K q u v pos neg _ ih =>
    obtain ⟨p,r,mp,mr,safe⟩ := ih
    let k := ⟪e,(u.toStage.reduce q pos).P e⟫
    let take := fun (x : X) (m : ℝ) (b : V) => Logits.feedback u.toStage q pos (v.go x b + m • e)
    let attach := fun (f : X → ℝ → P) (t : ℝ) (x : X) (m : ℝ) (b : V) =>
      let s := if k < 0 then t else m
      let a := take x s b
      (a, f (u.go (v.go x b) a) s)
    have measurable (f : X → ℝ → P) (mf : Adapted M f) (t) :
        Adapted (after M) (attach f t) := by
      intro Z _ x m mx mm
      let μ := fun z : Z × V => if k < 0 then t else m z.1
      have mm' : Measurable μ := by
        unfold μ
        by_cases a : k < 0
        · simp only [a,ite_true]; exact measurable_const
        · simp only [a,ite_false]; exact mm.comp measurable_fst
      have mv : Measurable (fun z : Z × V => v.go (x z.1) z.2) :=
        (go_cont v).measurable.comp ((mx.comp measurable_fst).prodMk measurable_snd)
      have ma : Measurable (fun z : Z × V => take (x z.1) (μ z) z.2) :=
        (action _ _ pos).comp (mv.add (mm'.smul measurable_const))
      exact ⟨ma,mf _ _ ((go_cont u).measurable.comp (mv.prodMk ma)) mm'⟩
    refine ⟨attach p (-1),attach r 1,measurable p mp _,measurable r mr _,?_⟩
    intro x hx m hm g
    let b := g.1
    let y := fun s => u.go (v.go x b) (take x s b)
    let t := fun s => v.run b + u.run (take x s b)
    let H := (line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)
    let l := fun s => t s + J (y s) (p (y s) s) (g.2 (take x s b))
    let w := fun s => t s + K (y s) (r (y s) s) (g.2 (take x s b))
    have pair (s) (hs : s ∈ means) : avg s (l s) (w s) ≤ H.val s := by
      have a := safe (y s) (u.disjoint _ (v.disjoint x hx _) _) s hs (g.2 (take x s b))
      have val : t s + (line q e (y s)).val s = H.val s := explicit_min u v q pos x b s
      unfold l w; unfold avg at a ⊢
      linarith
    change avg m (l (if k < 0 then -1 else m)) (w (if k < 0 then 1 else m)) ≤ _
    apply le_trans _ (show H.env.val m ≤ _ from (max_step u v q pos neg he x hx m).2
      (Set.mem_range_self b))
    split
    next a =>
      rw [chord _ (show H.h ≤ 0 from a.le)]
      apply avg_le hm
      · have c := pair (-1) (by norm_num [means]); unfold avg at c; linarith
      · have c := pair 1 (by norm_num [means]); unfold avg at c; linarith
    next a => rw [retained _ (show 0 ≤ H.h from le_of_not_gt a)]; exact pair m hm

/-- The very same measurable contingent plans satisfy both inequalities
for every compatible independent private seed law. -/
theorem Game.security (h : Game e W V M N q J K) (he : ⟪e,e⟫ = 1)
    (x : X) (hx : ⟪e,x⟫ = 0) (m : ℝ) (hm : m ∈ means) :
    ∃ p r : P, ∃ g : Q,
      M.ok (fun _ : Unit => p) ∧ M.ok (fun _ : Unit => r) ∧ N.ok (fun _ : Unit => g) ∧
      ∀ (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ],
        (∀ y : Ω → Q, Integrable (fun ω => avg m (J x p (y ω)) (K x r (y ω))) μ →
          (∫ ω, avg m (J x p (y ω)) (K x r (y ω)) ∂μ) ≤ (line q e x).val m) ∧
        (∀ a b : Ω → P, Integrable (fun ω => avg m (J x (a ω) g) (K x (b ω) g)) μ →
          (line q e x).val m ≤ ∫ ω, avg m (J x (a ω) g) (K x (b ω) g) ∂μ) := by
  obtain ⟨p,r,mp,mr,up⟩ := h.upper_plan he
  obtain ⟨g,mg,lo⟩ := h.lower_plan he
  let L := line q e x
  let z := fun s => L.val m + L.slope m*(s-m)
  have t (s) : avg s (z (-1)) (z 1) = z s := by unfold avg z; ring
  have l := lo x hx (z (-1)) (z 1) (fun s _ =>
    (t s).le.trans (support L (h.recursion he x hx).convex m s))
  refine ⟨p x m,r x m,g x (z (-1)) (z 1),
    mp _ _ measurable_const measurable_const,mr _ _ measurable_const measurable_const,
    mg _ _ _ measurable_const measurable_const measurable_const,?_⟩
  intro Ω _ μ _
  constructor
  · intro y i
    simpa using integral_mono i (integrable_const (L.val m)) (fun ω => up x hx m hm (y ω))
  · intro a b i
    apply integrate_guarantee i
    intro ω
    have ab := avg_le hm (l (a ω)).1 (l (b ω)).2
    rw [t] at ab
    simpa [z,L] using ab
end Signaling.Binary
