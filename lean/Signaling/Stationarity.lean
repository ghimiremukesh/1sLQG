import Signaling.Descent

noncomputable section
namespace Signaling.Projected
open Set Filter Topology
open scoped RealInnerProductSpace
variable {X : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    {S : Set X} {f : X → ℝ} {g : X → X}

theorem smooth_bound (cv : Convex ℝ S) (comp : IsCompact S)
    (smooth : ∀ x ∈ S, ContDiffAt ℝ 1 g x) :
    ∃ L : ℝ, 0 < L ∧ ∀ x ∈ S, ∀ y ∈ S, ‖g x - g y‖ ≤ L * ‖x-y‖ := by
  have c : ContinuousOn (fderiv ℝ g) S :=
    fun x hx => ((smooth x hx).continuousAt_fderiv one_ne_zero).continuousWithinAt
  obtain ⟨L,hL⟩ := comp.exists_bound_of_continuousOn c
  exact ⟨max 1 L,lt_of_lt_of_le one_pos (le_max_left ..),fun x hx y hy =>
    cv.norm_image_sub_le_of_norm_fderiv_le (𝕜 := ℝ)
      (fun u hu => (smooth u hu).differentiableAt one_ne_zero)
      (fun u hu => (hL _ hu).trans (le_max_right ..)) hy hx⟩

structure Run (S : Set X) (f : X → ℝ) (g : X → X)
    (x G : ℕ → X) (η : ℕ → ℝ) (lo hi bot : ℝ) : Prop where
  cv : Convex ℝ S
  pos : 0 < lo
  bound : ∀ i, lo ≤ η i ∧ η i ≤ hi
  mem : ∀ i, x i ∈ S
  floor : ∀ i, bot ≤ f (x i)
  step : ∀ i, x i - x (i+1) = η i • G i
  proj : ∀ i, Projects S (x i - η i • g (x i)) (x (i+1))
  accept : ∀ i, Accept f g (x i) (x (i+1)) (η i)

variable {x G : ℕ → X} {η : ℕ → ℝ} {lo hi bot : ℝ}
    (r : Run S f g x G η lo hi bot)
include r

theorem Run.variational (i : ℕ) (y : X) (hy : y ∈ S) :
    0 ≤ ⟪g (x i) - G i,y - x (i+1)⟫ := by
  have a := projection r.cv (r.proj i) y hy
  rw [sub_right_comm,r.step,← smul_sub,real_inner_smul_left] at a
  rw [← neg_sub (G i),inner_neg_left]
  exact neg_nonneg.mpr (nonpos_of_mul_nonpos_right a (r.pos.trans_le (r.bound i).1))

theorem Run.decrease (i : ℕ) : lo*‖G i‖^2 ≤ 2*(f (x i)-f (x (i+1))) := by
  have h := r.variational i _ (r.mem i)
  have p := r.pos.trans_le (r.bound i).1
  rw [r.step,real_inner_smul_right,inner_sub_left,real_inner_self_eq_norm_sq] at h
  have k := r.accept i
  unfold Accept at k
  rw [← neg_sub,r.step,inner_neg_right,real_inner_smul_right,norm_neg,norm_smul,
    Real.norm_eq_abs,abs_of_pos p,show (η i*‖G i‖)^2/(2*η i) = η i * ‖G i‖^2/2 by field_simp] at k
  linarith [mul_le_mul_of_nonneg_right (r.bound i).1 (sq_nonneg ‖G i‖)]

theorem Run.total (N : ℕ) :
    ∑ i ∈ Finset.range N, ‖G i‖^2 ≤ 2*(f (x 0)-bot)/lo := by
  rw [le_div_iff₀ r.pos,mul_comm,Finset.mul_sum]
  apply le_trans (Finset.sum_le_sum (s := Finset.range N) fun i _ => r.decrease i)
  rw [← Finset.mul_sum,Finset.sum_range_sub' (fun i => f (x i))]
  linarith [r.floor N]

theorem Run.rate (N : ℕ) (hp : 0 < N) :
    ∃ i < N, ‖G i‖^2 ≤ 2*(f (x 0)-bot)/(lo*N) := by
  by_contra! h
  have a := Finset.sum_lt_sum_of_nonempty (show (Finset.range N).Nonempty from ⟨0,Finset.mem_range.mpr hp⟩)
    (fun i hi => h i (Finset.mem_range.mp hi))
  rw [Finset.sum_const,Finset.card_range,nsmul_eq_mul] at a
  have l := r.pos
  have p : 0 < (N : ℝ) := by exact_mod_cast hp
  rw [show (N:ℝ)*(2*(f (x 0)-bot)/(lo*N)) = 2*(f (x 0)-bot)/lo by field_simp] at a
  exact (r.total N).not_gt a

theorem Run.vanish : Tendsto G atTop (𝓝 0) := by
  have a := summable_of_sum_range_le (fun i => sq_nonneg ‖G i‖) r.total
  rw [tendsto_zero_iff_norm_tendsto_zero]
  simpa using a.tendsto_atTop_zero.sqrt

theorem Run.stationary (comp : IsCompact S) (cg : ContinuousOn g S)
    {φ : ℕ → ℕ} (inc : StrictMono φ) {z : X} (hz : Tendsto (x ∘ φ) atTop (𝓝 z)) :
    z ∈ S ∧ ∀ y ∈ S, 0 ≤ ⟪g z,y-z⟫ := by
  have mem : ∀ᶠ i in atTop, (x ∘ φ) i ∈ S := Eventually.of_forall (fun i => r.mem _)
  have zs := comp.isClosed.mem_of_tendsto hz mem
  refine ⟨zs,fun y hy => ?_⟩
  have gv := r.vanish.comp inc.tendsto_atTop
  have diff : Tendsto (fun i => x (φ i) - x (φ i+1)) atTop (𝓝 0) := by
    apply squeeze_zero_norm (a := fun i => hi*‖G (φ i)‖)
    · intro i
      rw [r.step,norm_smul,Real.norm_eq_abs,abs_of_pos (r.pos.trans_le (r.bound _).1)]
      exact mul_le_mul_of_nonneg_right (r.bound _).2 (norm_nonneg _)
    · simpa using gv.norm.const_mul hi
  have nxt : Tendsto (fun i => x (φ i+1)) atTop (𝓝 z) := by
    simpa [Function.comp_def] using hz.sub diff
  have t := ((cg z zs |>.tendsto.comp (tendsto_nhdsWithin_iff.mpr ⟨hz,mem⟩)).sub gv).inner
    (𝕜 := ℝ) (tendsto_const_nhds (x := y) |>.sub nxt)
  rw [sub_zero] at t
  exact ge_of_tendsto t (Eventually.of_forall fun i => r.variational (φ i) _ hy)
end Signaling.Projected
