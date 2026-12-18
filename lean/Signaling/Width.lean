import Mathlib.Analysis.Convex.Integral
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Finite-support reductions in the fixed-probability tree theorem.
The first reduction keeps the response gradient but can change the
posterior on individual groups. The second one keeps the prior. -/

noncomputable section
namespace Signaling.Width

open Finset Module
variable {A E : Type} [Fintype A] [AddCommGroup E] [Module ℝ E]

def active (w : A → ℝ) := univ.filter (fun i => 0 < w i)

def moment (x : A → E) (w : A → ℝ) := ∑ i, w i • x i

@[simp] theorem mem_active (w : A → ℝ) (i : A) : i ∈ active w ↔ 0 < w i := by
  simp [active]

private theorem direction [FiniteDimensional ℝ E] (x : A → E) (w : A → ℝ)
    (big : finrank ℝ E < (active w).card) :
    ∃ g : A → ℝ, moment x g = 0 ∧ (∃ i, g i ≠ 0) ∧
      ∀ i, g i ≠ 0 → 0 < w i := by
  classical
  let s := active w
  have dep : ¬LinearIndependent ℝ (fun i : s => x (i : A)) := by
    intro hi
    have h := hi.fintype_card_le_finrank
    rw [Fintype.card_coe] at h
    exact big.not_ge h
  obtain ⟨d, hd, i, hi⟩ := Fintype.not_linearIndependent_iff.mp dep
  let g : A → ℝ := fun a => if ha : a ∈ s then d ⟨a,ha⟩ else 0
  refine ⟨g, ?_, ⟨i, ?_⟩, ?_⟩
  · unfold moment
    calc
      _ = ∑ a ∈ s, g a • x a := by
        symm
        apply sum_subset (subset_univ s)
        intro a _ ha
        simp [g, ha]
      _ = ∑ a : s, d a • x a := by
        rw [sum_subtype s (fun a => Iff.rfl) (fun a => g a • x a)]
        apply sum_congr rfl
        intro a _
        simp [g, a.property]
      _ = 0 := hd
  · simpa [g, i.property] using hi
  · intro j hj
    by_contra nh
    have hn : j ∉ s := fun h => nh ((mem_active w j).mp h)
    exact hj (by simp [g, hn])

private theorem boundary {w g : A → ℝ} (nn : ∀ i, 0 ≤ w i)
    (live : ∀ i, g i ≠ 0 → 0 < w i) (pos : ∃ i, 0 < g i) :
    ∃ t : ℝ, 0 < t ∧ (∀ i, 0 ≤ (w - t • g) i) ∧
      (active (w - t • g)).card < (active w).card := by
  obtain ⟨j, hj⟩ := pos
  obtain ⟨k,hk,hmin⟩ := exists_min_image (active g) (fun i => w i / g i)
    ⟨j, (mem_active g j).mpr hj⟩
  have gk := (mem_active g k).mp hk
  have wk := live k gk.ne'
  let t := w k / g k
  have ht : 0 < t := div_pos wk gk
  refine ⟨t,ht,?_,?_⟩
  · intro i
    change 0 ≤ w i - t * g i
    apply sub_nonneg.mpr
    by_cases gi : 0 < g i
    · exact (le_div_iff₀ gi).mp (hmin i ((mem_active g i).mpr gi))
    · exact (mul_nonpos_of_nonneg_of_nonpos ht.le (le_of_not_gt gi)).trans (nn i)
  · have hs : active (w - t • g) ⊆ active w := by
      intro i hi
      rw [mem_active] at *
      by_cases gi : g i = 0
      · simpa [gi] using hi
      · exact live i gi
    apply card_lt_card
    apply (ssubset_iff_of_subset hs).mpr
    refine ⟨k,(mem_active w k).mpr wk,?_⟩
    rw [mem_active]
    change ¬ 0 < w k - (w k / g k) * g k
    rw [div_mul_cancel₀ _ gk.ne', sub_self]
    exact lt_irrefl _

private theorem subtract (x : A → E) {g : A → ℝ} (hg : moment x g = 0)
    (w : A → ℝ) (t : ℝ) : moment x (w - t • g) = moment x w := by
  unfold moment at *
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, sub_smul, mul_smul,
    sum_sub_distrib, ← smul_sum, hg, smul_zero, sub_zero]

/-- Every nonnegative vector representing b is a convex combination of
nonnegative representations of b using at most dim E indices. The common
functional l makes every allowed perturbation preserve total mass. -/
theorem redistribute [FiniteDimensional ℝ E] (x : A → E) (l : E →ₗ[ℝ] ℝ)
    (unit : ∀ i, l (x i) = 1) (b : E) (w : A → ℝ)
    (nn : ∀ i, 0 ≤ w i) (target : moment x w = b) :
    w ∈ convexHull ℝ {v : A → ℝ | (∀ i, 0 ≤ v i) ∧ moment x v = b ∧
      (active v).card ≤ finrank ℝ E} := by
  generalize hn : (active w).card = n
  induction n using Nat.strong_induction_on generalizing w with
  | h n ih =>
    by_cases ok : (active w).card ≤ finrank ℝ E
    · exact subset_convexHull ℝ _ ⟨nn,target,ok⟩
    obtain ⟨g, hg, ⟨k,hk⟩, hl⟩ := direction x w (lt_of_not_ge ok)
    have zero : ∑ i, g i = 0 := by
      have h := congrArg l hg
      simpa [moment, map_sum, unit] using h
    have pos : ∃ i, 0 < g i := by
      obtain ⟨i,_,hi⟩ := exists_pos_of_sum_zero_of_exists_nonzero g zero
        ⟨k,mem_univ _,hk⟩
      exact ⟨i,hi⟩
    have neg : ∃ i, 0 < (-g) i := by
      have z : ∑ i, (-g) i = 0 := by simp [zero]
      obtain ⟨i,_,hi⟩ := exists_pos_of_sum_zero_of_exists_nonzero (-g) z
        ⟨k,mem_univ _,by simpa using hk⟩
      exact ⟨i,hi⟩
    have hneg : moment x (-g) = 0 := by
      simp only [moment, Pi.neg_apply, neg_smul, sum_neg_distrib] at *
      rw [hg,neg_zero]
    obtain ⟨a,ha,na,ca⟩ := boundary nn hl pos
    obtain ⟨c,hc,nc,cc⟩ := boundary nn
      (fun i h => hl i (by simpa using h)) neg
    have va := ih _ (ca.trans_eq hn) (w - a • g) na ((subtract x hg w a).trans target) rfl
    have vc := ih _ (cc.trans_eq hn) (w - c • (-g)) nc ((subtract x hneg w c).trans target) rfl
    have hsum : 0 < a + c := add_pos ha hc
    have weights : c/(a+c) + a/(a+c) = 1 := by rw [← add_div,add_comm c,div_self hsum.ne']
    have mix := convex_convexHull ℝ _ va vc (div_pos hc hsum).le (div_pos ha hsum).le weights
    have identity : (c/(a+c)) • (w - a • g) + (a/(a+c)) • (w - c • (-g)) = w := by
      funext i
      simp only [Pi.add_apply,Pi.sub_apply,Pi.neg_apply,Pi.smul_apply,smul_eq_mul]
      field_simp
      ring
    rw [identity] at mix
    exact mix

variable {I : Type} [Fintype I]

/-- At a common maximizing response the weighted gradients vanish.
Each group in this decomposition retains that equation, without a
constraint fixing the posterior within the group. -/
theorem group_gradients [FiniteDimensional ℝ E] (d : A → E) (w : A → ℝ)
    (nn : ∀ i, 0 ≤ w i) (mass : ∑ i, w i = 1) (zero : moment d w = 0) :
    w ∈ convexHull ℝ {v : A → ℝ | (∀ i, 0 ≤ v i) ∧ ∑ i, v i = 1 ∧
      moment d v = 0 ∧ (active v).card ≤ finrank ℝ E + 1} := by
  let x : A → ℝ × E := fun a => (1, d a)
  have pair (u : A → ℝ) : moment x u = (∑ i, u i, moment d u) := by
    ext <;> simp [moment, x, Prod.fst_sum, Prod.snd_sum]
  have prob : moment x w = (1,0) := by rw [pair, mass, zero]
  have hw := redistribute x (LinearMap.fst ℝ ℝ E) (fun _ => rfl) (1,0) w nn prob
  refine convexHull_mono ?_ hw
  rintro v ⟨hv,h,c⟩
  rw [pair,Prod.mk.injEq] at h
  refine ⟨hv,h.1,h.2,?_⟩
  rw [finrank_prod,finrank_self,add_comm] at c
  exact c

/-- Among the proposed current labels, at most I suffice to preserve
the prior without increasing the expected cost. -/
theorem compress_prior (q : A → I → ℝ) (unit : ∀ a, ∑ i, q a i = 1)
    (w c : A → ℝ) (nn : ∀ a, 0 ≤ w a) (mass : ∑ a, w a = 1) :
    ∃ v : A → ℝ, (∀ a, 0 ≤ v a) ∧ ∑ a, v a = 1 ∧ moment q v = moment q w ∧
      (active v).card ≤ Fintype.card I ∧ moment c v ≤ moment c w := by
  let l : (I → ℝ) →ₗ[ℝ] ℝ := {
    toFun := fun p => ∑ i, p i
    map_add' := by intros; simp [sum_add_distrib]
    map_smul' := by intros; simp [mul_sum]
  }
  have one (a : A) : l (q a) = 1 := unit a
  have total (v : A → ℝ) : l (moment q v) = ∑ i, v i := by
    simp [moment, map_sum, one]
  have hw := redistribute q l one _ w nn rfl
  rw [finrank_pi] at hw
  by_contra! bad
  have cv : Convex ℝ {v : A → ℝ | moment c w < moment c v} := by
    intro u hu v hv a b ha hb hab
    change moment c w < moment c (a • u + b • v)
    change moment c w < moment c u at hu
    change moment c w < moment c v at hv
    have h : moment c (a • u + b • v) = a * moment c u + b * moment c v := by
      simp only [moment,Pi.add_apply,Pi.smul_apply,smul_eq_mul,
        mul_sum, ← sum_add_distrib]
      apply sum_congr rfl
      intro i _
      ring
    rw [h]
    rcases ha.eq_or_lt with rfl|apos
    · have : b = 1 := by linarith
      simpa [this] using hv
    · nlinarith [mul_lt_mul_of_pos_left hu apos, mul_le_mul_of_nonneg_left hv.le hb,
        congrArg (fun t : ℝ => t * moment c w) hab]
  have excl : w ∈ {v : A → ℝ | moment c w < moment c v} := by
    refine convexHull_min ?_ cv hw
    rintro v ⟨nv,eq,cnt⟩
    have um : ∑ i, v i = 1 := by rw [← total,eq,total,mass]
    exact bad v nv um eq cnt
  exact lt_irrefl (moment c w) excl

/-- A zero mean gradient makes the common response optimal for the group.
It suffices that each differentiable concave edge lies below its tangent
at that response. No individual edge need be maximal there. -/
theorem common_max (d : A → E) (f : A → E → ℝ) (w : A → ℝ)
    (nn : ∀ i, 0 ≤ w i) (zero : moment d w = 0)
    (v : E) (pair : E → E →ₗ[ℝ] ℝ)
    (tangent : ∀ i t, f i t ≤ f i v + pair (t - v) (d i)) (t : E) :
    ∑ i, w i * f i t ≤ ∑ i, w i * f i v := by
  have h : (∑ i, w i * pair (t-v) (d i)) = 0 := by
    have he := congrArg (pair (t-v)) zero
    simpa [moment, map_sum] using he
  calc
    _ ≤ ∑ i, w i * (f i v + pair (t - v) (d i)) :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (tangent i t) (nn i)
    _ = _ := by simp only [mul_add, sum_add_distrib, h, add_zero]

end Signaling.Width
