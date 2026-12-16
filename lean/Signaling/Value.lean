import Signaling.Menu

noncomputable section
namespace Signaling.Example
open MeasureTheory Set Filter Topology

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

omit [IsProbabilityMeasure μ] in
/-- The action obtained by looking up a finite entry in a random
response table has a second moment under the fixed-plan test. -/
theorem lookup {x : Ω → ℝ} (mx : Measurable x) (hx : (range x).Finite)
    {R : Ω → ℝ → ℝ} (m : Measurable (Function.uncurry R))
    (test : ∀ z, MemLp (fun ω => R ω z) 2 μ) :
    MemLp (fun ω => R ω (x ω)) 2 μ :=
  finite_compatible _ hx _ test _ (m.comp (measurable_id.prodMk mx))
    (fun ω => ⟨x ω,mem_range_self _,rfl⟩)

theorem finite_lp {x : Ω → ℝ} (mx : Measurable x) (hx : (range x).Finite) :
    MemLp x 2 μ :=
  finite_compatible _ hx (fun z _ => z) (fun z => memLp_const z) _ mx
    (fun ω => ⟨x ω,mem_range_self _,rfl⟩)

omit [IsProbabilityMeasure μ] in
theorem square {x : Ω → ℝ} (hx : MemLp x 2 μ) :
    Integrable (fun ω => (x ω)^2) μ := by
  simp only [pow_two]; exact hx.integrable_mul hx

theorem payoff_int {t : ℝ} {x y z w b a d h : Ω → ℝ}
    (hx : MemLp x 2 μ) (hy : MemLp y 2 μ) (hz : MemLp z 2 μ) (hw : MemLp w 2 μ)
    (hb : MemLp b 2 μ) (ha : MemLp a 2 μ) (hd : MemLp d 2 μ) (hh : MemLp h 2 μ) :
    Integrable (fun ω => J t (x ω) (y ω) (z ω) (w ω) (b ω) (a ω) (d ω) (h ω)) μ := by
  have lin := ((hx.add ha).integrable (by norm_num)).const_mul t
  have stage := (((((square hx).add lin).add (square hy)).add (square hw)).sub
    (square hb)).sub (square hd)
  exact ((stage.add (square (hz.sub (ha.const_mul t)))).sub
    ((square ha).div_const 2)).sub (square (hh.sub (memLp_const t)))

/-- P2 restricted to the prefix u₀ = u₁ = 0. Each fixed choice of
u₂ must yield square-integrable controls. -/
structure P2Tests (r : Ω → Reply) (μ : Measure Ω) : Prop where
  mb : MemLp (fun ω => (r ω).b) 2 μ
  ma : Measurable (fun ω => (r ω).a 0)
  ia : MemLp (fun ω => (r ω).a 0) 2 μ
  md : MemLp (fun ω => (r ω).d 0) 2 μ
  mh : Measurable (fun p : Ω × ℝ => (r p.1).h 0 p.2)
  ih : ∀ z, MemLp (fun ω => (r ω).h 0 z) 2 μ

def vsMenu (δ M : ℝ) (r : Reply) :=
  let z := menu δ M (r.a 0)
  (pay r 1 0 z + pay r (-1) 0 (-z))/2

theorem menu_int {r : Ω → Reply} (h : P2Tests r μ) {δ : ℝ} (hd : 0 < δ) (M : ℝ) :
    Integrable (fun ω => vsMenu δ M (r ω)) μ := by
  let z := fun ω => menu δ M ((r ω).a 0)
  have mz : Measurable z := (menu_spec hd M).1.comp h.ma
  have fz : (range z).Finite := (menu_spec hd M).2.subset (by
    rintro _ ⟨ω,rfl⟩; exact mem_range_self _)
  have one (t : ℝ) (f : Ω → ℝ) (m : Measurable f) (f' : (range f).Finite) :
      Integrable (fun ω => pay (r ω) t 0 (f ω)) μ :=
    payoff_int (memLp_const 0) (memLp_const 0) (finite_lp m f') (memLp_const 0)
      h.mb h.ia h.md (lookup (R := fun ω => (r ω).h 0) m f' h.mh h.ih)
  have fn : (range (fun ω => -z ω)).Finite := (fz.image (fun y => -y)).subset (by
    rintro _ ⟨ω,rfl⟩; exact ⟨_,mem_range_self ω,rfl⟩)
  exact ((one 1 z mz fz).add (one (-1) _ mz.neg fn)).div_const 2

/-- Any P2 guarantee must pass the finite-menu deviations. This
argument takes a new tail cutoff for each fixed opponent. -/
theorem maximin_le {r : Ω → Reply} (h : P2Tests r μ) {l : ℝ}
    (sec : ∀ δ : ℝ, 0 < δ → ∀ M : ℕ, l ≤ ∫ ω, vsMenu δ M (r ω) ∂μ) :
    l ≤ -1/2 := by
  have each (δ : ℝ) (hd : 0 < δ) : l ≤ -1/2+δ^2 := by
    let a := fun ω => (r ω).a 0
    have tv := tail_vanish h.ma h.ia
    have lim := tendsto_const_nhds (x := -1/2+δ^2) |>.add tv
    rw [add_zero] at lim
    apply ge_of_tendsto lim
    apply Eventually.of_forall
    intro n
    have it : Integrable (fun ω => tail n (a ω)) μ := by
      apply (square h.ia).mono'
        (Measurable.ite (measurableSet_lt measurable_const (continuous_abs.measurable.comp h.ma))
          (h.ma.pow_const 2) measurable_const).aestronglyMeasurable
      apply Eventually.of_forall
      intro ω
      change ‖tail n (a ω)‖ ≤ a ω ^ 2
      unfold tail; split <;> simp [Real.norm_eq_abs,sq_nonneg]
    have b := integral_mono (menu_int h hd n)
      ((integrable_const (-1/2+δ^2)).add it) (fun ω => menu_cost (r ω) hd n)
    simp only [Pi.add_apply] at b
    rw [integral_add (integrable_const _) it,integral_const,probReal_univ,one_smul] at b
    exact (sec δ hd n).trans b
  by_contra! gt
  let δ := min 1 ((l+1/2)/2)
  have hd : 0 < δ := lt_min one_pos (by linarith)
  have hs : δ^2 ≤ δ := by nlinarith [show δ ≤ 1 from min_le_left ..]
  linarith [each δ hd,show δ ≤ (l+1/2)/2 from min_le_right ..]

/-- P1 after v₀ = v₂ = 0, indexed by the announced coin. The last
control may depend on the last announcement. -/
structure Input where
  x : ℝ
  y : ℝ → ℝ
  z : ℝ → ℝ
  w : ℝ → ℝ → ℝ

def branch (f : Input) (t a b : ℝ) := J t f.x (f.y a) (f.z a) (f.w a b) 0 a 0 b
def against (t : ℝ) (f : Input) (last : ℝ → ℝ) :=
  prob f.x * branch f t 1 (last (f.z 1)) +
    (1-prob f.x)*branch f t (-1) (last (-(f.z (-1))))

theorem shot_lower (t : ℝ) (ht : t = 1 ∨ t = -1) (f : Input) {δ : ℝ} (hd : 0 < δ) :
    -1/2-4*δ ≤ against t f (shot δ) :=
  mix _ _ _ _ _ _ _ _ _ _ _ ht (shot_loss _ _ _ ht hd) (shot_loss _ _ _ ht hd)

structure P1Tests (f : Ω → Input) (μ : Measure Ω) : Prop where
  mx : Measurable (fun ω => (f ω).x)
  ix : MemLp (fun ω => (f ω).x) 2 μ
  iy : ∀ a, MemLp (fun ω => (f ω).y a) 2 μ
  mz : ∀ a, Measurable (fun ω => (f ω).z a)
  iz : ∀ a, MemLp (fun ω => (f ω).z a) 2 μ
  mw : ∀ a, Measurable (fun p : Ω × ℝ => (f p.1).w a p.2)
  iw : ∀ a b, MemLp (fun ω => (f ω).w a b) 2 μ

theorem shot_int {f : Ω → Input} (h : P1Tests f μ) (t : ℝ) {δ : ℝ} (hd : 0 < δ) :
    Integrable (fun ω => against t (f ω) (shot δ)) μ := by
  have one (a : ℝ) (z : Ω → ℝ) (m : Measurable z) :
      Integrable (fun ω => branch (f ω) t a (shot δ (z ω))) μ := by
    have mb := (shot_spec hd).1.comp m
    have fb : (range (shot δ ∘ z)).Finite := (shot_spec hd).2.subset (by
      rintro _ ⟨ω,rfl⟩; exact mem_range_self _)
    exact payoff_int h.ix (h.iy a) (h.iz a)
      (lookup (R := fun ω => (f ω).w a) mb fb (h.mw a) (h.iw a))
      (memLp_const 0) (memLp_const a) (memLp_const 0) (finite_lp mb fb)
  have mp : Measurable (fun ω => prob (f ω).x) :=
    (measurable_const.sub (clamp_meas.comp h.mx)).div_const 2
  have scale {p k : Ω → ℝ} (m : Measurable p) (b : ∀ ω, 0 ≤ p ω ∧ p ω ≤ 1)
      (i : Integrable k μ) : Integrable (p*k) μ := by
    apply i.mono (m.aestronglyMeasurable.mul i.aestronglyMeasurable)
    apply Eventually.of_forall
    intro ω
    rw [Pi.mul_apply,norm_mul,Real.norm_eq_abs,abs_of_nonneg (b ω).1]
    exact mul_le_of_le_one_left (norm_nonneg _) (b ω).2
  exact (scale mp (fun ω => ⟨(prob_mem _).1,by linarith [(prob_mem (f ω).x).2]⟩)
    (one 1 _ (h.mz 1))).add
      (scale (measurable_const.sub mp) (fun ω =>
        ⟨(prob_mem _).2,by linarith [(prob_mem (f ω).x).1]⟩) (one (-1) _ (h.mz (-1)).neg))

theorem minimax_ge {fp fm : Ω → Input} (hp : P1Tests fp μ) (hm : P1Tests fm μ)
    {u : ℝ} (cap : ∀ δ : ℝ, 0 < δ →
      ((∫ ω, against 1 (fp ω) (shot δ) ∂μ) +
       (∫ ω, against (-1) (fm ω) (shot δ) ∂μ))/2 ≤ u) :
    -1/2 ≤ u := by
  by_contra! lt
  let δ := (-1/2-u)/8
  have hd : 0 < δ := by unfold δ; linarith
  have a := integrate_guarantee (shot_int hp 1 hd) fun ω => shot_lower 1 (Or.inl rfl) (fp ω) hd
  have b := integrate_guarantee (shot_int hm (-1) hd) fun ω => shot_lower (-1) (Or.inr rfl) (fm ω) hd
  have c := cap δ hd
  unfold δ at a b c
  linarith

def thresholdCost (r : Reply) :=
  (pay r 1 0 (threshold (r.a 0)) + pay r (-1) 0 (-threshold (r.a 0)))/2

/-- The attaining policies give bounds against *all* compatible plays.
The finite-menu tests in maximin_le and minimax_ge supply the reverse
inequalities for the two optimization orders separately. -/
theorem attaining_policies (fp fm : Ω → Input) (r : Ω → Reply)
    (ip : Integrable (fun ω => against 1 (fp ω) id) μ)
    (im : Integrable (fun ω => against (-1) (fm ω) id) μ)
    (ir : Integrable (fun ω => thresholdCost (r ω)) μ) :
    (∫ ω, thresholdCost (r ω) ∂μ) ≤ -1/2 ∧
    -1/2 ≤ ((∫ ω, against 1 (fp ω) id ∂μ) + (∫ ω, against (-1) (fm ω) id ∂μ))/2 := by
  constructor
  · have h := integral_mono ir (integrable_const (-1/2)) (fun ω => p1_upper (r ω))
    simpa using h
  · have bound (t : ℝ) (ht : t = 1 ∨ t = -1) (f : Input) : -1/2 ≤ against t f id :=
      two_atoms _ _ _ _ _ _ _ _ ht
    have a := integrate_guarantee ip (fun ω => bound _ (Or.inl rfl) (fp ω))
    have b := integrate_guarantee im (fun ω => bound _ (Or.inr rfl) (fm ω))
    linarith

theorem support_two (x : ℝ) :
    0 ≤ prob x ∧ 0 ≤ 1 - prob x ∧ prob x + (1-prob x) = 1 ∧
    prob x * 1 + (1-prob x) * (-1) = -clamp x := by
  refine ⟨(prob_mem x).1,(prob_mem x).2,by ring,?_⟩
  unfold prob; ring

theorem joint_cost (t a : ℝ) (ha : a = 1 ∨ a = -1) (ht : t = 1 ∨ t = -1) :
    (J t 0 0 0 0 0 a 0 0 + J t 0 0 0 0 0 (-a) 0 0)/2 = -1/2 := by
  rcases ha with rfl | rfl <;> rcases ht with rfl | rfl <;> norm_num [J]
end Signaling.Example
