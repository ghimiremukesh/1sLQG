import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Linarith

namespace Signaling
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
noncomputable section

def shift (x e : E) (δ : ℝ) (i : ℕ) := x + (3 * (i : ℝ) * δ) • e

theorem shift_separated {e : E} (he : ‖e‖ = 1) {δ : ℝ} (hd : 0 < δ)
    (x : E) {i j : ℕ} (h : i < j) : 2 * δ < dist (shift x e δ j) (shift x e δ i) := by
  unfold shift
  rw [dist_add_left, dist_eq_norm, ← sub_smul, norm_smul, he, mul_one, Real.norm_eq_abs]
  have step : (i : ℝ) + 1 ≤ j := by exact_mod_cast h
  apply lt_of_lt_of_le _ (le_abs_self _)
  nlinarith [mul_le_mul_of_nonneg_right step hd.le]

/-- Even n previously placed points cannot block all of the first n+1 offsets. -/
theorem first_offset {e : E} (he : ‖e‖ = 1) {δ : ℝ} (hd : 0 < δ)
    (x : E) {n : ℕ} (old : Fin n → E) :
    ∃ j ≤ n, (∀ i, δ < dist (shift x e δ j) (old i)) ∧
      ∀ k < j, ∃ i, dist (shift x e δ k) (old i) ≤ δ := by
  classical
  have ok : ∃ j : ℕ, j ≤ n ∧ ∀ i, δ < dist (shift x e δ j) (old i) := by
    by_contra bad
    push Not at bad
    choose f hf using fun j : Fin (n+1) => bad j.val (Nat.le_of_lt_succ j.isLt)
    have impossible (i j : Fin (n+1)) (h : i < j) (eq : f i = f j) : False := by
      have a := hf i
      rw [eq] at a
      exact (not_le.mpr (shift_separated he hd x (show i.val < j.val from h)))
        ((dist_triangle_right _ _ (old (f j))).trans (by linarith [hf j]))
    have inj : Function.Injective f := by
      intro i j eq
      rcases lt_trichotomy i j with h | h | h
      · exact (impossible i j h eq).elim
      · exact h
      · exact (impossible j i h eq.symm).elim
    have hn := Fintype.card_le_of_injective f inj
    simp at hn
  obtain ⟨h1,h2⟩ := Nat.find_spec ok
  refine ⟨Nat.find ok,h1,h2,?_⟩
  intro k hk
  by_contra! fail
  exact Nat.find_min ok hk ⟨by omega,fail⟩

/-- Lemma A.2. Each offset is the first passing the separation test. -/
theorem encode {e : E} (he : ‖e‖ = 1) {δ : ℝ} (hd : 0 < δ)
    {n : ℕ} (x : Fin n → E) :
    ∃ y : Fin n → E, (∀ i j, i < j → δ < dist (y j) (y i)) ∧
      (∀ i, ∃ k ≤ i.val, y i = shift (x i) e δ k ∧
        ∀ l < k, ∃ j < i, dist (shift (x i) e δ l) (y j) ≤ δ) ∧
      ∀ i, dist (y i) (x i) ≤ 3 * (i.val : ℝ) * δ := by
  induction n with
  | zero => exact ⟨x,by simp,by simp,by simp⟩
  | succ n ih =>
    obtain ⟨old,sep,idx,bnd⟩ := ih (fun i => x i.castSucc)
    obtain ⟨k,hk,hsep,hmin⟩ := first_offset he hd (x (Fin.last n)) old
    let y : Fin (n+1) → E := Fin.snoc old (shift (x (Fin.last n)) e δ k)
    have prev (i : Fin n) : y i.castSucc = old i := Fin.snoc_castSucc _ _ _
    have last : y (Fin.last n) = shift (x (Fin.last n)) e δ k := Fin.snoc_last _ _
    refine ⟨y,?_,?_,?_⟩
    · intro i j
      induction i using Fin.lastCases with
      | last => exact fun h => (not_lt_of_ge (Fin.le_last j) h).elim
      | cast i =>
        rw [prev]
        induction j using Fin.lastCases with
        | last => rw [last]; exact fun _ => hsep i
        | cast j => rw [prev]; exact sep i j
    · intro i
      induction i using Fin.lastCases with
      | last =>
        refine ⟨k,hk,last,fun l hl => ?_⟩
        obtain ⟨j,hj⟩ := hmin l hl
        exact ⟨j.castSucc, Fin.castSucc_lt_last _, by rwa [prev]⟩
      | cast i =>
        obtain ⟨m,hm,hx,hfirst⟩ := idx i
        refine ⟨m,hm,(prev i).trans hx,fun l hl => ?_⟩
        obtain ⟨j,hj,hdist⟩ := hfirst l hl
        exact ⟨j.castSucc,hj,by rwa [prev]⟩
    · intro i
      induction i using Fin.lastCases with
      | cast i => rw [prev]; exact bnd i
      | last =>
        rw [last,shift,dist_eq_norm,add_sub_cancel_left,norm_smul,he,mul_one,
            Real.norm_eq_abs,abs_of_nonneg (by positivity),Fin.val_last]
        exact mul_le_mul_of_nonneg_right (by gcongr) hd.le

omit [NormedSpace ℝ E] in
theorem decode_unique {n : ℕ} (y : Fin n → E) {δ : ℝ} (hd : 0 < δ)
    (sep : ∀ i j, i < j → δ < dist (y j) (y i)) : Function.Injective y := by
  intro i j eq
  rcases lt_trichotomy i j with h | h | h
  · simpa [eq, hd.not_gt] using sep i j h
  · exact h
  · simpa [eq, hd.not_gt] using sep j i h
end
end Signaling
