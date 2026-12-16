import Signaling.FourMove
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

noncomputable section
namespace Signaling.Example.Four
open MeasureTheory Set

/-- P2 draws a private seed independently of P1's type and seed. -/
def uniform : Measure ℝ := volume.restrict (Ioc 0 1)

instance : IsProbabilityMeasure uniform where
  measure_univ := by
    rw [uniform,Measure.restrict_apply_univ,Real.volume_Ioc]
    simp

theorem prob_meas : Measurable prob :=
  (measurable_const.sub clamp_meas).div_const _

def coin (u x : ℝ) : ℝ := if u ≤ prob x then 1 else -1

theorem coin_meas : Measurable (Function.uncurry coin) :=
  Measurable.ite (measurableSet_le measurable_fst (prob_meas.comp measurable_snd))
    measurable_const measurable_const

theorem coin_mem (u x : ℝ) : coin u x ∈ ({1,-1} : Set ℝ) := by
  unfold coin; split <;> simp

theorem coin_finite {Ω : Type} (u x : Ω → ℝ) :
    (range (fun ω => coin (u ω) (x ω))).Finite :=
  ((finite_singleton (-1 : ℝ)).insert 1).subset (by rintro _ ⟨ω,rfl⟩; exact coin_mem _ _)

theorem coin_law (x : ℝ) : uniform.real (Iic (prob x)) = prob x := by
  obtain ⟨lo,hi⟩ := prob_mem x
  have e : Iic (prob x) ∩ Ioc (0:ℝ) 1 = Ioc 0 (prob x) := by
    ext y
    simp only [mem_inter_iff,mem_Iic,mem_Ioc]
    exact ⟨fun h => ⟨h.2.1,h.1⟩,fun h => ⟨h.2,h.1,h.2.trans (by linarith)⟩⟩
  rw [Measure.real_def,uniform,Measure.restrict_apply measurableSet_Iic,e,Real.volume_Ioc,
    sub_zero,ENNReal.toReal_ofReal lo]

theorem coin_integral (x : ℝ) (f : ℝ → ℝ) :
    (∫ u, f (coin u x) ∂uniform) = prob x * f 1 + (1-prob x)*f (-1) := by
  let A := Iic (prob x)
  have ma : MeasurableSet A := measurableSet_Iic
  have e : (fun u => f (coin u x)) =
      (fun u => A.indicator (fun _ => f 1) u + Aᶜ.indicator (fun _ => f (-1)) u) := by
    funext u
    by_cases a : u ∈ A
    · simp only [indicator_of_mem a,indicator_of_notMem (notMem_compl_iff.mpr a),
        add_zero,coin,ite_eq_left (show u ≤ prob x from a)]
    · simp only [indicator_of_notMem a,indicator_of_mem (show u ∈ Aᶜ from a),
        zero_add,coin,ite_eq_right (show ¬ u ≤ prob x from a)]
  rw [e,integral_add ((integrable_const _).indicator ma) ((integrable_const _).indicator ma.compl),
    integral_indicator_const _ ma,integral_indicator_const _ ma.compl,measureReal_compl ma,
    probReal_univ,coin_law,smul_eq_mul,smul_eq_mul]

/-- The last control uses the same coin as move 1. The last map is the
identity for optimal play and a finite rounded response for the tests. -/
def draw (f : ℝ → ℝ) (mf : Measurable f) : P2 where
  Ω := ℝ
  μ := uniform
  b _ := 0
  a s := coin s.1 s.2
  d _ := 0
  h s := f (coin s.1 s.2.1 * s.2.2.2)
  mb := measurable_const
  ma := coin_meas
  md := measurable_const
  mh := mf.comp ((coin_meas.comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))).mul
    (measurable_snd.comp (measurable_snd.comp measurable_snd)))
  ib := memLp_const 0
  ia x := finite_lp (coin_meas.comp (measurable_id.prodMk measurable_const)) (coin_finite id (fun _ => x))
  id₂ _ _ := memLp_const 0
  ih x _ z := by
    have c : Measurable (fun u => coin u x) := coin_meas.comp (measurable_id.prodMk measurable_const)
    apply finite_lp (mf.comp (c.mul measurable_const))
    apply ((coin_finite id (fun _ => x)).image (fun a => f (a*z))).subset
    rintro _ ⟨u,rfl⟩
    exact ⟨_,mem_range_self u,rfl⟩

def mixPlan := draw id measurable_id
end Signaling.Example.Four
