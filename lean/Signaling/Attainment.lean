import Signaling.OneAtom
import Signaling.Viability
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Signaling
open Set Metric
open scoped RealInnerProductSpace
variable {X Y : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] [FiniteDimensional ℝ Y]
    [FiniteDimensional ℝ X]

/-- Compactness of the sphere upgrades strict directional negativity. -/
theorem gap_on_sphere (q : Quad X) (T : Y →ₗ[ℝ] X)
    (neg : ∀ d ≠ 0, ⟪T d,q.P (T d)⟫ < 0) :
    ∃ a : ℝ, 0 < a ∧ ∀ d, ⟪T d,q.P (T d)⟫ ≤ -(a * ‖d‖^2) := by
  let F := fun d => ⟪T d,q.P (T d)⟫
  have tc := T.continuous_of_finiteDimensional
  have pc := q.P.continuous_of_finiteDimensional
  have hc : Continuous F := tc.inner (pc.comp tc)
  have unit (d : Y) (hd : d ≠ 0) : (‖d‖⁻¹ : ℝ) • d ∈ sphere (0:Y) 1 := by
    rw [mem_sphere,dist_zero_right,norm_smul,Real.norm_eq_abs,abs_of_nonneg (by positivity)]
    exact inv_mul_cancel₀ (norm_ne_zero_iff.mpr hd)
  by_cases h : (sphere (0:Y) 1).Nonempty
  · obtain ⟨d,hd,top⟩ := (isCompact_sphere _ _).exists_isMaxOn h hc.continuousOn
    have nz : d ≠ 0 := by intro e; simp [e] at hd
    refine ⟨-F d,neg_pos.mpr (neg d nz),?_⟩
    intro v
    by_cases e : v = 0
    · simp [e]
    have key : F (‖v‖⁻¹ • v) ≤ F d := top (unit v e)
    simp only [F,map_smul,real_inner_smul_left,real_inner_smul_right] at key
    have vp : 0 < ‖v‖ := norm_pos_iff.mpr e
    field_simp at key
    unfold F
    linarith
  · refine ⟨1,one_pos,fun v => ?_⟩
    have e : v = 0 := by by_contra nv; exact h ⟨_,unit v nv⟩
    simp [e]

theorem coercive (q : Quad X) (T : Y →ₗ[ℝ] X)
    (neg : ∀ d ≠ 0, ⟪T d,q.P (T d)⟫ < 0) :
    ∃ (a : ℝ) (G : X → ℝ), 0 < a ∧ Continuous G ∧
      (∀ x v, q.val (x+T v) + a * ‖v‖^2 ≤ G x) ∧
      ∃ b t : ℝ, ∀ x, G x = q.val x + (b * ‖q.P x + q.r‖)^2/t := by
  obtain ⟨a,ha,hn⟩ := gap_on_sphere q T neg
  let C := LinearMap.toContinuousLinearMap T
  let M := fun x => ‖C‖ * ‖q.P x + q.r‖
  have pc := q.P.continuous_of_finiteDimensional
  have mc : Continuous M := by unfold M; fun_prop
  refine ⟨a/4,fun x => q.val x + (M x)^2/a,by positivity,?_,?_,‖C‖,a,fun _ => rfl⟩
  · unfold Quad.val cost; fun_prop
  intro x v
  have ib : ⟪T v,q.P x + q.r⟫ ≤ ‖v‖*M x := by
    apply (le_abs_self _).trans
    apply (abs_real_inner_le_norm _ _).trans
    unfold M
    rw [show ‖v‖ * (‖C‖ * ‖q.P x + q.r‖) = ‖C‖ * ‖v‖ * ‖q.P x + q.r‖ by ring]
    exact mul_le_mul_of_nonneg_right (C.le_opNorm v) (norm_nonneg _)
  have young : ‖v‖ * M x ≤ a/4 * ‖v‖^2 + (M x)^2/a := by
    rw [← sub_le_iff_le_add',le_div_iff₀ ha]
    nlinarith [sq_nonneg (a * ‖v‖ / 2 - M x)]
  rw [inner_add_right] at ib
  unfold Quad.val cost
  rw [map_add,inner_add_left,inner_add_right,inner_add_right,q.sym x (T v),inner_add_left]
  linarith [hn v]

variable {I : Type} [Fintype I]

def prior (p c : I → ℝ) := ∑ i, p i * c i

theorem compact_max (S : Set (I → ℝ)) (closed : IsClosed S) (ne : S.Nonempty)
    (top : I → ℝ) (bound : ∀ x ∈ S, x ≤ top) (p : I → ℝ) (hp : ∀ i, 0 < p i) :
    ∃ x ∈ S, ∀ y ∈ S, prior p y ≤ prior p x := by
  obtain ⟨c,hc⟩ := ne
  let bot := fun i => top i - (prior p top - prior p c) / p i
  let K := S ∩ {x | prior p c ≤ prior p x}
  have cont : Continuous (prior p) := by unfold prior; fun_prop
  have sub : K ⊆ Icc bot top := by
    rintro y ⟨hy,lev⟩
    have le := bound y hy
    refine ⟨fun i => ?_,le⟩
    change prior p c ≤ prior p y at lev
    have drop : p i * (top i - y i) ≤ prior p top - prior p y := by
      unfold prior
      simp only [← Finset.sum_sub_distrib,← mul_sub]
      exact Finset.single_le_sum (f := fun j => p j * (top j - y j))
        (fun j _ => mul_nonneg (hp j).le (sub_nonneg.mpr (le j))) (Finset.mem_univ i)
    unfold bot
    rw [sub_le_comm,le_div_iff₀ (hp i),mul_comm]
    linarith
  have comp := isCompact_Icc.of_isClosed_subset
    (closed.inter (isClosed_le continuous_const cont)) sub
  obtain ⟨x,hx,h⟩ := comp.exists_isMaxOn ⟨c,hc,show prior p c ≤ prior p c from le_rfl⟩ cont.continuousOn
  refine ⟨x,hx.1,fun y hy => ?_⟩
  rcases le_total (prior p c) (prior p y) with l | l
  · exact h ⟨hy,l⟩
  · exact l.trans hx.2

variable {n : ℕ} {A B : Type}
    [NormedAddCommGroup A] [NormedSpace ℝ A] [FiniteDimensional ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] [FiniteDimensional ℝ B]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B]

/-- Optimize all causal guarantees at once. Measurability is obtained by
selection after maximizing over the closed set of viable targets. -/
theorem attain [Nonempty I] (U : Seq n A →ₗ[ℝ] X) (T : Seq n B →ₗ[ℝ] X)
    (q : I → Quad X) (p : I → ℝ) (hp : ∀ i, 0 < p i)
    (neg : ∀ i d, d ≠ 0 → ⟪T d,(q i).P (T d)⟫ < 0)
    (ne : ∃ c : I → ℝ, Viable (fun c w v => ∀ i, c i ≤ (q i).val (U w + T v)) c) :
    ∃ (c : I → ℝ) (f : Seq n A → Seq n B), Measurable f ∧ Causal f ∧
       (∀ w i, c i ≤ (q i).val (U w+T (f w))) ∧
       ∀ d : I → ℝ, Viable (fun e w v => ∀ i, e i ≤ (q i).val (U w+T v)) d →
         prior p d ≤ prior p c := by
  let R := fun (c : I → ℝ) w v => ∀ i, c i ≤ (q i).val (U w + T v)
  have cu := U.continuous_of_finiteDimensional
  have ct := T.continuous_of_finiteDimensional
  have cl : IsClosed {z : (I → ℝ) × Seq n A × Seq n B | R z.1 z.2.1 z.2.2} := by
    simp only [R,Set.ofPred_forall]
    apply isClosed_iInter
    intro i
    have cp := (q i).P.continuous_of_finiteDimensional
    apply isClosed_le
    · fun_prop
    · unfold Quad.val cost; fun_prop
  choose a G pos con coerc _formula using fun i => coercive (q i) T (neg i)
  let j := Classical.arbitrary I
  let g := fun (c : I → ℝ) w => 1 + (G j (U w) - c j)/a j
  have cg : Continuous (Function.uncurry g) := by
    have := con j
    unfold Function.uncurry g
    fun_prop
  have bound : ∀ c w v, R c w v → ‖v‖ ≤ g c w := by
    intro c w v h
    unfold g
    rw [← sub_le_iff_le_add',le_div_iff₀ (pos j)]
    have hn : ‖v‖ - 1 ≤ ‖v‖^2 := by nlinarith [sq_nonneg (‖v‖-1/2)]
    linarith [mul_le_mul_of_nonneg_right hn (pos j).le,coerc j (U w) v,h j]
  obtain ⟨closed,f,meas,realize⟩ := viability n R g cl cg bound
  have lim : ∀ c ∈ {c | Viable R c}, c ≤ fun i => G i (U 0) := by
    rintro c ⟨h,_,safe⟩ i
    exact (safe 0 i).trans ((le_add_of_nonneg_right
      (mul_nonneg (pos i).le (sq_nonneg _))).trans (coerc i _ _))
  obtain ⟨c,hc,optimal⟩ := compact_max _ closed ne _ lim p hp
  exact ⟨c,f c,meas.comp (measurable_const.prodMk measurable_id),
    (realize c hc).1,(realize c hc).2,optimal⟩
end Signaling
