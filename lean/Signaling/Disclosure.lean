import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Tactic.Linarith

/-! The time of full disclosure can depend on P1's private randomization.
Balance on successive survival events implies balance given the disclosure time
and any test of the preceding controls. Neither a finite space of
histories nor a deterministic disclosure time is required. -/

noncomputable section
namespace Signaling.Disclosure
open MeasureTheory Set

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} {T : Ω → ℕ}

/-- Test survival at s and s+1 with the *same* prefix statistic f.
In the application f is a centered type indicator times that statistic.
At the final time the second integral is over the empty set. -/
theorem at_date (hT : Measurable T) (s : ℕ) {f : Ω → ℝ}
    (hf : IntegrableOn f {w | s ≤ T w} μ)
    (hs : ∫ w in {w | s ≤ T w}, f w ∂μ = 0)
    (ht : ∫ w in {w | s+1 ≤ T w}, f w ∂μ = 0) :
    ∫ w in {w | T w = s}, f w ∂μ = 0 := by
  have sub : {w | s+1 ≤ T w} ⊆ {w | s ≤ T w} :=
    fun w h => Nat.le_trans (Nat.le_succ s) h
  have hm : MeasurableSet {w | s+1 ≤ T w} :=
    measurableSet_le measurable_const hT
  have eq : {w | T w = s} = {w | s ≤ T w} \ {w | s+1 ≤ T w} := by
    ext w
    simp only [mem_ofPred_eq, mem_sdiff]
    omega
  rw [eq, setIntegral_sdiff hm hf sub, hs, ht, sub_zero]

/-- Integrate over a random disclosure time. It is enough to assume integrability of
each statistic on its survival event. -/
theorem centered_at_date {N : ℕ} (hT : Measurable T) (bound : ∀ w, T w ≤ N)
    (f : ℕ → Ω → ℝ)
    (hf : ∀ s ≤ N, IntegrableOn (f s) {w | s ≤ T w} μ)
    (hs : ∀ s ≤ N, ∫ w in {w | s ≤ T w}, f s w ∂μ = 0)
    (ht : ∀ s < N, ∫ w in {w | s+1 ≤ T w}, f s w ∂μ = 0) :
    Integrable (fun w => f (T w) w) μ ∧ ∫ w, f (T w) w ∂μ = 0 := by
  classical
  let A := Finset.range (N+1)
  let g : ℕ → Ω → ℝ := fun s => {w | T w = s}.indicator (f s)
  have meas (s : ℕ) : MeasurableSet {w | T w = s} :=
    hT (measurableSet_singleton s)
  have le {s : ℕ} (h : s ∈ A) : s ≤ N :=
    Nat.le_of_lt_succ (Finset.mem_range.mp h)
  have ints (s : ℕ) (h : s ∈ A) : Integrable (g s) μ := by
    apply (integrable_indicator_iff (meas s)).2
    apply (hf s (le h)).mono_set
    intro w hw
    exact le_of_eq (Eq.symm hw)
  have zero (s : ℕ) (h : s ∈ A) : ∫ w, g s w ∂μ = 0 := by
    dsimp only [g]
    rw [integral_indicator (meas s)]
    apply at_date hT s (hf s (le h)) (hs s (le h))
    by_cases lt : s < N
    · exact ht s lt
    have empty : {w | s+1 ≤ T w} = ∅ := by
      ext w
      simp only [mem_ofPred_eq, notMem_empty, iff_false]
      have := bound w
      omega
    rw [empty, setIntegral_empty]
  have eq : (fun w => f (T w) w) = fun w => ∑ s ∈ A, g s w := by
    funext w
    have hw : T w ∈ A := Finset.mem_range.mpr (Nat.lt_succ_of_le (bound w))
    rw [Finset.sum_eq_single_of_mem (T w) hw]
    · simp [g]
    · intro s _ h
      simp [g, Ne.symm h]
  rw [eq]
  exact ⟨integrable_finsetSum _ ints, (integral_finsetSum _ ints).trans (Finset.sum_eq_zero zero)⟩

/-- Conditional lower bounds pass to the overall cost, including when
the concealed prefixes differ across paths. The type-dependent correction
f is a centered statistic of the prefix on the two survival events. -/
theorem lower_bound [IsProbabilityMeasure μ] {N : ℕ}
    (hT : Measurable T) (bound : ∀ w, T w ≤ N) (f : ℕ → Ω → ℝ)
    (hf : ∀ s ≤ N, IntegrableOn (f s) {w | s ≤ T w} μ)
    (hs : ∀ s ≤ N, ∫ w in {w | s ≤ T w}, f s w ∂μ = 0)
    (ht : ∀ s < N, ∫ w in {w | s+1 ≤ T w}, f s w ∂μ = 0)
    {cost : Ω → ℝ} (hc : Integrable cost μ) {c : ℝ}
    (ineq : ∀ᵐ w ∂μ, c + f (T w) w ≤ cost w) :
    c ≤ ∫ w, cost w ∂μ := by
  obtain ⟨hi, hz⟩ := centered_at_date hT bound f hf hs ht
  have step := integral_mono_ae ((integrable_const c).add hi) hc ineq
  change (∫ w, c + f (T w) w ∂μ) ≤ ∫ w, cost w ∂μ at step
  rw [integral_add (integrable_const c) hi, hz] at step
  simpa using step

end Signaling.Disclosure
