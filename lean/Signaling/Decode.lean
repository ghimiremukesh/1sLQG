import Signaling.Encoding
import Mathlib.MeasureTheory.Integral.Prod

namespace Signaling
open Set
variable {E Ω : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]
    [MeasurableSpace Ω]

theorem measurable_encoding {n : ℕ} {δ : ℝ} {e : E} (he : ‖e‖ = 1) (hd : 0 < δ)
    (x : Ω → Fin n → E) (mx : ∀ i, Measurable (fun ω => x ω i)) :
    ∃ y : Ω → Fin n → E, (∀ i, Measurable (fun ω => y ω i)) ∧
      (∀ ω i j, i < j → δ < dist (y ω j) (y ω i)) ∧
      ∀ ω i, dist (y ω i) (x ω i) ≤ 3 * (i.val : ℝ) * δ := by
  classical
  choose y sep first bound using fun ω => encode he hd (x ω)
  refine ⟨y,?_,sep,bound⟩
  intro i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    let ok := fun ω k => ∀ j : {j : Fin n // j < i},
      δ < dist (shift (x ω i) e δ k) (y ω j)
    have hit (ω) : ∃ k, ok ω k := by
      obtain ⟨k,_,eq,_⟩ := first ω i
      exact ⟨k,fun j => by rw [← eq]; exact sep ω _ _ j.property⟩
    have mk := measurable_find (p := ok) hit (fun k => by
      simp only [ok,Set.ofPred_forall]
      apply MeasurableSet.iInter
      intro j
      exact measurableSet_lt measurable_const (((mx i).add measurable_const).dist
        (ih j j.property)))
    have eq : (fun ω => y ω i) = fun ω => shift (x ω i) e δ (Nat.find (hit ω)) := by
      funext ω
      obtain ⟨k,_,eq,minimal⟩ := first ω i
      have less : Nat.find (hit ω) ≤ k := Nat.find_min' (hit ω)
        (fun j => by rw [← eq]; exact sep ω _ _ j.property)
      have more : k ≤ Nat.find (hit ω) := by
        by_contra! h
        obtain ⟨j,hj,l⟩ := minimal _ h
        exact not_lt.mpr l (Nat.find_spec (hit ω) ⟨j,hj⟩)
      rw [le_antisymm less more,eq]
    rw [eq]
    exact (mx i).add ((measurable_of_countable (fun k : ℕ => (3 * (k : ℝ) * δ) • e)).comp mk)

/-- Conditioning on the observed command gives the Bayes numerator
and denominator of the sampled branch. The public history is arbitrary. -/
theorem decoded_bayes {I A E : Type} [Fintype I] [Fintype A] [DecidableEq E]
    (y : A → E) (inj : Function.Injective y) (p : I → ℝ) (α : I → A → ℝ)
    (b : A) (mass : 0 < ∑ i, p i * α i b) :
    let obs := fun i => ∑ a, if y a = y b then p i * α i a else 0
    0 < ∑ i, obs i ∧ ∀ i, obs i / (∑ j, obs j) = p i * α i b / (∑ j, p j * α j b) := by
  classical
  have eq (i : I) : (∑ a, if y a = y b then p i * α i a else 0) = p i * α i b := by
    rw [Finset.sum_eq_single b]
    · simp
    · intro a _ h; simp [inj.ne h]
    · simp
  simp only [eq]
  exact ⟨mass,fun _ => trivial⟩
end Signaling
