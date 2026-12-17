import Signaling.InformedTests
import Signaling.UninformedTests

noncomputable section
namespace Signaling.Example.Four
open MeasureTheory

variable (k : Bool)

/-- All four hypotheses of the abstract value lemma follow from the
actual information pattern and square-integrability test. -/
theorem restrictions :
    Restrictions (game k) (rows k) cols pool mixPlan where
  rounded := rounded_test k
  truncated := truncated k
  onPool q _ := onPool k q
  onMix p _ := onMix k p

theorem mix_floor (p : P1) (j : ℝ) (h : game k p mixPlan j) : -1/2 ≤ j := by
  obtain ⟨ip,im,rfl⟩ := onMix k p h
  have floor (t : ℝ) (ht : t = 1 ∨ t = -1) (f : Input) : -1/2 ≤ against t f id :=
    two_atoms _ _ _ _ _ _ _ _ ht
  have a := integrate_guarantee ip (fun ω => floor _ (Or.inl rfl) ((rows k p).fp ω))
  have b := integrate_guarantee im (fun ω => floor _ (Or.inr rfl) ((rows k p).fm ω))
  unfold RowLaw.cost
  linarith

theorem pool_cap (q : P2) (j : ℝ) (h : game k pool q j) : j ≤ -1/2 := by
  obtain ⟨hr,rfl⟩ := onPool k q h
  have u := integral_mono hr (integrable_const (-1/2)) (fun ω => p1_upper ((cols q).r ω))
  simpa [ColLaw.cost] using u

theorem compatible_pair (t : Bool) : Compatible k pool mixPlan t := by
  have z (s : pool.Ω × mixPlan.Ω) : (play k pool mixPlan t s).z = 0 := by
    change signed threshold t (coin s.2 0) = 0
    unfold coin
    cases t <;> split <;> norm_num [signed,threshold]
  have h (s : pool.Ω × mixPlan.Ω) : (play k pool mixPlan t s).h = 0 := by
    change coin s.2 0 * (play k pool mixPlan t s).z = 0
    rw [z,mul_zero]
  refine ⟨memLp_const 0,memLp_const 0,?_,memLp_const 0,memLp_const 0,
    (mixPlan.ia 0).comp_snd pool.μ,memLp_const 0,?_⟩
  · simp_rw [z]
    exact memLp_const _
  · simp_rw [h]
    exact memLp_const _

theorem joint : game k pool mixPlan (-1/2) := by
  let j := (expected k pool mixPlan true + expected k pool mixPlan false)/2
  have h : game k pool mixPlan j := ⟨compatible_pair k,rfl⟩
  exact ⟨h.1,le_antisymm (mix_floor k _ _ h) (pool_cap k _ _ h)⟩

/-- Proposition C.3 for both timings. The same pair is used in the
security inequalities and the joint play. The deterministic bound is
witnessed by an admissible response to each deterministic policy. -/
theorem counterexample :
    IsGreatest (lowerGuarantees (game k)) (-1/2) ∧
    IsLeast (upperGuarantees (game k)) (-1/2) ∧
    game k pool mixPlan (-1/2) ∧
    (∀ p j, game k p mixPlan j → -1/2 ≤ j) ∧
    (∀ q j, game k pool q j → j ≤ -1/2) ∧
    (∀ q, Deterministic q → ∃ p j, game k p q j ∧ j ≤ -211/400) := by
  obtain ⟨a,b⟩ := value (game k) (restrictions k)
  exact ⟨a,b,joint k,mix_floor k,pool_cap k,deterministic_ceiling k⟩

end Signaling.Example.Four
