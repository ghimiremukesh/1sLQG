import Signaling.Example
import Signaling.Moments
import Mathlib.MeasureTheory.Integral.DominatedConvergence

noncomputable section
namespace Signaling.Example
open MeasureTheory Set Filter Topology

def grid (δ x : ℝ) := (⌊x/δ⌋ : ℝ) * δ

theorem rounded (δ : ℝ) (hd : 0 < δ) (x : ℝ) :
    x - δ ≤ grid δ x ∧ grid δ x ≤ x := by
  have a := (div_lt_iff₀ hd).mp (Int.lt_floor_add_one (x/δ))
  exact ⟨by unfold grid; linarith,(le_div_iff₀ hd).mp (Int.floor_le (x/δ))⟩

theorem grid_meas {δ : ℝ} (hd : 0 < δ) : Measurable (grid δ) := by
  apply Monotone.measurable
  intro x y h
  apply mul_le_mul_of_nonneg_right _ hd.le
  exact_mod_cast Int.floor_mono (div_le_div_of_nonneg_right h hd.le)

theorem grid_finite {δ : ℝ} (hd : 0 < δ) (M : ℝ) :
    (grid δ '' Icc (-M) M).Finite := by
  apply ((finite_Icc ⌊-M/δ⌋ ⌊M/δ⌋).image (fun k : ℤ => (k : ℝ)*δ)).subset
  rintro _ ⟨x,⟨l,h⟩,rfl⟩
  exact ⟨⌊x/δ⌋,⟨Int.floor_mono (div_le_div_of_nonneg_right l hd.le),
    Int.floor_mono (div_le_div_of_nonneg_right h hd.le)⟩,rfl⟩

def menu (δ M a : ℝ) := if 1 < |a| ∧ |a| ≤ M then grid δ a else 0
def shot (δ z : ℝ) := clamp (grid δ (clamp z))

theorem menu_spec {δ : ℝ} (hd : 0 < δ) (M : ℝ) :
    Measurable (menu δ M) ∧ (range (menu δ M)).Finite := by
  constructor
  · exact Measurable.ite ((measurableSet_lt measurable_const (show Measurable (fun x : ℝ => |x|) from continuous_abs.measurable)).inter
      (measurableSet_le (show Measurable (fun x : ℝ => |x|) from continuous_abs.measurable) measurable_const)) (grid_meas hd) measurable_const
  · apply ((grid_finite hd M).insert 0).subset
    rintro _ ⟨x,rfl⟩
    unfold menu
    split
    next h => exact Or.inr ⟨x,abs_le.mp h.2,rfl⟩
    next => exact Or.inl rfl

theorem clamp_meas : Measurable clamp :=
  measurable_const.max (measurable_const.min measurable_id)

theorem shot_spec {δ : ℝ} (hd : 0 < δ) :
    Measurable (shot δ) ∧ (range (shot δ)).Finite := by
  refine ⟨clamp_meas.comp ((grid_meas hd).comp clamp_meas),?_⟩
  apply ((grid_finite hd 1).image clamp).subset
  rintro _ ⟨x,rfl⟩
  exact ⟨_,⟨_,clamp_mem x,rfl⟩,rfl⟩

theorem shot_loss (t z δ : ℝ) (ht : t = 1 ∨ t = -1) (hd : 0 < δ) :
    (shot δ z-t)^2 ≤ (z-t)^2 + 4*δ := by
  have proj : (clamp z-t)^2 ≤ (z-t)^2 := by
    unfold clamp
    rcases le_total z 1 with h | h
    · rw [min_eq_right h]
      rcases le_total z (-1) with l | l
      · rw [max_eq_left l]; rcases ht with rfl | rfl <;> nlinarith
      · rw [max_eq_right l]
    · rw [min_eq_left h,max_eq_right (by norm_num : (-1:ℝ) ≤ 1)]
      rcases ht with rfl | rfl <;> nlinarith
  obtain ⟨lo,hi⟩ := clamp_mem z
  have a := rounded δ hd (clamp z)
  have b : clamp z - δ ≤ shot δ z ∧ shot δ z ≤ clamp z := by
    unfold shot
    change clamp z - δ ≤ max (-1) (min 1 (grid δ (clamp z))) ∧ max (-1) (min 1 (grid δ (clamp z))) ≤ clamp z
    rw [min_eq_right (a.2.trans hi)]
    exact ⟨a.1.trans (le_max_right _ _),max_le lo a.2⟩
  have l : -1 ≤ shot δ z := (clamp_mem _).1
  have aux : (shot δ z-t)^2 ≤ (clamp z-t)^2 + 4*δ := by
    have hh : -4 ≤ shot δ z+clamp z-2*t := by rcases ht with rfl | rfl <;> linarith
    nlinarith [mul_le_mul_of_nonneg_left hh (sub_nonneg.mpr b.2)]
  linarith

def tail (M x : ℝ) := if M < |x| then x^2 else 0

theorem menu_cost (r : Reply) {δ : ℝ} (hd : 0 < δ) (M : ℝ) :
    let z := menu δ M (r.a 0)
    (pay r 1 0 z + pay r (-1) 0 (-z))/2 ≤ -1/2+δ^2+tail M (r.a 0) := by
  dsimp only [pay,menu,tail]
  by_cases h : M < |r.a 0|
  · simp only [not_le.mpr h,and_false,ite_false,h,ite_true,neg_zero,pooling]
    nlinarith [sq_nonneg (r.a 0),sq_nonneg r.b,sq_nonneg (r.d 0),sq_nonneg (r.h 0 0)]
  simp only [le_of_not_gt h,and_true,h,ite_false,add_zero]
  split
  next l =>
    have b := rounded δ hd (r.a 0)
    have e : (grid δ (r.a 0) - r.a 0)^2 ≤ δ^2 := by nlinarith [b.1,b.2]
    apply le_trans (reveal _ _ _ _ _ _ _ (δ^2) e (by linarith))
    rcases lt_abs.mp l with a | a <;> nlinarith
  next l =>
    rw [neg_zero,pooling]
    obtain ⟨a,b⟩ := abs_le.mp (le_of_not_gt l)
    nlinarith [sq_nonneg r.b,sq_nonneg (r.d 0),sq_nonneg (r.h 0 0)]

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω}

theorem tail_vanish {a : Ω → ℝ} (ma : Measurable a) (ha : MemLp a 2 μ) :
    Tendsto (fun n : ℕ => ∫ ω, tail n (a ω) ∂μ) atTop (𝓝 0) := by
  have b : Integrable (fun ω => (a ω)^2) μ := by
    simp only [pow_two]; exact ha.integrable_mul ha
  have t := tendsto_integral_of_dominated_convergence
    (F := fun n ω => tail n (a ω)) (f := fun _ => (0:ℝ)) _ (fun n =>
      (Measurable.ite (measurableSet_lt measurable_const (continuous_abs.measurable.comp ma))
        (ma.pow_const 2) measurable_const).aestronglyMeasurable) b
    (fun n => Eventually.of_forall fun ω => by
      unfold tail; split <;> simp [Real.norm_eq_abs,sq_nonneg])
    (Eventually.of_forall fun ω => by
      apply tendsto_const_nhds.congr'
      filter_upwards [tendsto_natCast_atTop_atTop.eventually (eventually_ge_atTop |a ω|)] with n hn
      simp [tail,not_lt.mpr hn])
  simpa using t

/-- A measurable adaptive choice from a finite set of fixed tests
preserves the opponent's second moments, without independence. -/
theorem finite_compatible {A : Type} (S : Set A) (hs : S.Finite)
    (R : A → Ω → ℝ) (h : ∀ a, MemLp (R a) 2 μ) (f : Ω → ℝ)
    (mf : Measurable f) (pick : ∀ ω, ∃ a ∈ S, f ω = R a ω) : MemLp f 2 μ := by
  classical
  apply (memLp_two_iff_integrable_sq_norm mf.aestronglyMeasurable).mpr
  apply (integrable_finsetSum hs.toFinset (f := fun a ω => ‖R a ω‖^2) (fun a _ =>
    (memLp_two_iff_integrable_sq_norm (h a).aestronglyMeasurable).mp (h a))).mono'
    (by fun_prop)
  apply Eventually.of_forall
  intro ω
  obtain ⟨a,ha,he⟩ := pick ω
  rw [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg _),he]
  exact Finset.single_le_sum (f := fun b => ‖R b ω‖^2) (fun _ _ => sq_nonneg _)
    (hs.mem_toFinset.mpr ha)
end Signaling.Example
