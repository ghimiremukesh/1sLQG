import Signaling.Selection
import Signaling.Causality

/-! We work in corrected coordinates (W,V). At each stage P2 chooses the
head of V before the head of W. A terminal constraint may depend on the
entire pair of strings. Local boundedness is needed only for the projection. -/
noncomputable section
namespace Signaling
open Set Metric Topology Filter

variable {A B X : Type} {n : ℕ}
def Viable (R : X → Seq n A → Seq n B → Prop) (x : X) :=
  ∃ f : Seq n A → Seq n B, Causal f ∧ ∀ w, R x w (f w)

def headCons (a : A) (w : Seq n A) : Seq (n+1) A := Fin.cons a w
def rest (w : Seq (n+1) A) : Seq n A := fun i => w i.succ

@[simp] theorem head_zero (a : A) (w : Seq n A) : headCons a w 0 = a := rfl
@[simp] theorem head_succ (a : A) (w : Seq n A) (i : Fin n) :
    headCons a w i.succ = w i := by simp [headCons]
@[simp] theorem head_rest (w : Seq (n+1) A) : headCons (w 0) (rest w) = w := by
  funext i; cases i using Fin.cases <;> simp [rest]

theorem cont_head [TopologicalSpace A] [TopologicalSpace X]
    {f : X → A} {g : X → Seq n A} (hf : Continuous f) (hg : Continuous g) :
    Continuous fun x => headCons (f x) (g x) := by
  apply continuous_pi
  intro i
  cases i using Fin.cases with
  | zero => exact hf
  | succ j => simp only [head_succ]; exact (continuous_apply j).comp hg

def after (R : X → Seq (n+1) A → Seq (n+1) B → Prop)
    (p : X × B × A) (w : Seq n A) (v : Seq n B) :=
  R p.1 (headCons p.2.2 w) (headCons p.2.1 v)

theorem viable_step [Zero A] (R : X → Seq (n+1) A → Seq (n+1) B → Prop) (x : X) :
    Viable R x ↔ ∃ b, ∀ a, Viable (after R) (x,b,a) := by
  constructor
  · rintro ⟨f,cf,hf⟩
    refine ⟨f 0 0, fun a => ⟨fun w => rest (f (headCons a w)),?_,?_⟩⟩
    · intro w w' i h
      apply cf _ _ i.succ
      intro j hj
      cases j using Fin.cases with
      | zero => rfl
      | succ j => simp only [head_succ]; exact h j (by simpa using hj)
    · intro w
      have eq := cf 0 (headCons a w) 0 (by intro i hi; simp at hi)
      change R x (headCons a w) (headCons (f 0 0) (rest _))
      rw [eq,head_rest]; exact hf _
  · rintro ⟨b,h⟩
    choose f cf hf using h
    refine ⟨fun w => headCons b (f (w 0) (rest w)),?_,?_⟩
    · intro w w' i h
      cases i using Fin.cases with
      | zero => rfl
      | succ i =>
        simp only [head_succ,h 0 (by simp)]
        exact cf _ _ _ _ fun j hj => h j.succ (by simpa using hj)
    · intro w
      simpa only [after,head_rest] using hf (w 0) (rest w)

theorem closed_projection [TopologicalSpace X] [NormedAddCommGroup B] [ProperSpace B]
    {S : X → B → Prop} (hc : IsClosed {p : X × B | S p.1 p.2})
    {g : X → ℝ} (hg : Continuous g) (hb : ∀ x b, S x b → ‖b‖ ≤ g x) :
    IsClosed {x | ∃ b, S x b} := by
  rw [← closure_subset_iff_isClosed]
  intro x hx
  have localBound : ∀ᶠ y in 𝓝 x, g y < g x + 1 :=
    (hg.tendsto x).eventually (gt_mem_nhds (by linarith))
  have closed := hits_closed hc 0 (g x + 1)
  have inBall : x ∈ {y | ∃ b, S y b ∧ dist b 0 ≤ g x + 1} := by
    apply closed.closure_subset
    rw [mem_closure_iff_frequently]
    apply ((mem_closure_iff_frequently.mp hx).and_eventually localBound).mono
    rintro y ⟨⟨b,h⟩,hl⟩
    exact ⟨b,h,by rw [dist_zero_right]; exact (hb y b h).trans hl.le⟩
  obtain ⟨b,h,_⟩ := inBall
  exact ⟨b,h⟩

variable [NormedAddCommGroup A] [NormedAddCommGroup B] [ProperSpace B]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B]
    [SecondCountableTopology A] [SecondCountableTopology B]

/-- Closed viable graph and a jointly Borel, strictly causal policy. The
parameter space can include the full history and the typewise target. -/
theorem viability (k : ℕ) : ∀ {Z : Type} [TopologicalSpace Z] [MeasurableSpace Z]
    [BorelSpace Z] [SecondCountableTopology Z]
    (R : Z → Seq k A → Seq k B → Prop) (g : Z → Seq k A → ℝ),
    IsClosed {p : Z × Seq k A × Seq k B | R p.1 p.2.1 p.2.2} →
    Continuous (Function.uncurry g) →
    (∀ x w v, R x w v → ‖v‖ ≤ g x w) →
    IsClosed {x | Viable R x} ∧
    ∃ f : Z → Seq k A → Seq k B, Measurable (Function.uncurry f) ∧
       ∀ x, Viable R x → Causal (f x) ∧ ∀ w, R x w (f x w) := by
  classical
  induction k with
  | zero =>
    intro Z _ _ _ _ R g closed _ _
    have eq (x) : Viable R x ↔ R x 0 0 := by
      constructor
      · rintro ⟨f,_,h⟩
        rw [← (Subsingleton.elim (f 0) (0 : Seq 0 B))]
        exact h _
      · intro h
        exact ⟨fun _ => 0,fun _ _ _ _ => rfl,fun w => by rwa [Subsingleton.elim w 0]⟩
    constructor
    · simp only [eq]
      exact closed.preimage (show Continuous (fun x : Z => (x,(0 : Seq 0 A),(0 : Seq 0 B))) by fun_prop)
    · exact ⟨fun _ _ => 0,measurable_const,fun x hx =>
        ⟨fun _ _ _ _ => rfl,fun w => by rw [Subsingleton.elim w 0]; exact (eq x).mp hx⟩⟩
  | succ k ih =>
    intro Z _ _ _ _ R g closed cont bound
    let g' := fun (z : Z × B × A) (w : Seq k A) => g z.1 (headCons z.2.2 w)
    have subClosed : IsClosed {p : (Z × B × A) × Seq k A × Seq k B |
        after R p.1 p.2.1 p.2.2} := by
      refine closed.preimage (f := fun p : (Z × B × A) × Seq k A × Seq k B => (p.1.1,headCons p.1.2.2 p.2.1,
        headCons p.1.2.1 p.2.2)) ?_
      exact (continuous_fst.fst.prodMk ((cont_head (by fun_prop) (by fun_prop)).prodMk
        (cont_head (by fun_prop) (by fun_prop))))
    have subCont : Continuous (Function.uncurry g') := by
      exact cont.comp (f := fun p : (Z × B × A) × Seq k A =>
        (p.1.1,headCons p.1.2.2 p.2)) (continuous_fst.fst.prodMk (cont_head (by fun_prop) continuous_snd))
    have subBd : ∀ x w v, after R x w v → ‖v‖ ≤ g' x w := by
      intro x w v h
      refine le_trans ?_ (bound _ _ _ h)
      apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
      intro i
      simpa only [head_succ] using norm_le_pi_norm (headCons x.2.1 v) i.succ
    obtain ⟨closedNext,f,mf,hf⟩ := ih (after R) g' subClosed subCont subBd
    let S := fun x b => ∀ a, Viable (after R) (x,b,a)
    have cs : IsClosed {p : Z × B | S p.1 p.2} := by
      simp only [S,Set.ofPred_forall]
      exact isClosed_iInter fun a => closedNext.preimage
        (show Continuous (fun p : Z × B => (p.1,p.2,a)) by fun_prop)
    have bs : ∀ x b, S x b → ‖b‖ ≤ g x 0 := by
      intro x b h
      obtain ⟨z,_,hz⟩ := h 0
      have hb := bound _ _ _ (hz 0)
      have zero : headCons (0 : A) (0 : Seq k A) = 0 := by
        funext i; cases i using Fin.cases <;> simp
      rw [zero] at hb
      exact (norm_le_pi_norm (headCons b (z 0)) 0).trans hb
    have cv : IsClosed {x | Viable R x} := by
      simp only [viable_step R]
      exact closed_projection cs (g := fun x => g x 0)
        (cont.comp (continuous_id.prodMk continuous_const)) bs
    refine ⟨cv,?_⟩
    let D := {x | Viable R x}
    obtain ⟨chooseB,mc,hc⟩ := closed_selection (R := fun x : D => S x.val)
      (cs.preimage (show Continuous (fun p : D × B => (p.1.val,p.2)) by fun_prop))
      (fun x => (viable_step R _).mp x.property)
    let b := fun x => if h : x ∈ D then chooseB ⟨x,h⟩ else 0
    have mb : Measurable b := mc.dite (g := fun _ => 0) measurable_const cv.measurableSet
    let act := fun x (w : Seq (k+1) A) =>
      headCons (b x) (f (x,b x,w 0) (rest w))
    refine ⟨act,?_,?_⟩
    · apply Measurable.of_eval
      intro i
      cases i using Fin.cases with
      | zero => exact mb.comp measurable_fst
      | succ i =>
        have meas : Measurable (fun p : Z × Seq (k+1) A =>
            ((p.1,b p.1,p.2 0), rest p.2)) :=
          (measurable_fst.prodMk ((mb.comp measurable_fst).prodMk
            ((measurable_pi_apply 0).comp measurable_snd))).prodMk
              (Measurable.of_eval fun j => (measurable_pi_apply j.succ).comp measurable_snd)
        simp only [Function.uncurry,act,head_succ]
        exact (measurable_pi_apply i).comp (mf.comp meas)
    · intro x hx
      have step (a) := hf (x,b x,a) (by
        have eq : b x = chooseB ⟨x,hx⟩ := by simp [b, show x ∈ D from hx]
        rw [eq]; exact hc ⟨x,hx⟩ a)
      constructor
      · intro u v i hu
        cases i using Fin.cases with
        | zero => rfl
        | succ j =>
          simp only [act,head_succ,hu 0 (by simp)]
          exact (step _).1 _ _ _ fun i hi => hu i.succ (by simpa using hi)
      · intro w
        simpa only [after,head_rest,act] using (step (w 0)).2 (rest w)

end Signaling
