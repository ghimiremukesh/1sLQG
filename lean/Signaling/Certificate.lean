import Signaling.Feedback

noncomputable section
namespace Signaling
open MeasureTheory
open scoped RealInnerProductSpace
variable {W X A B Y I : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] [NormedAddCommGroup A] [NormedSpace ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] {s : Players W} {n : ℕ}
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] [FiniteDimensional ℝ Y]
    {l h : Stage X W} (t : Tower s l h n)

def Reverse (n : ℕ) (P : ℕ → Quad X) (k : ℕ) := P (n-k)

theorem forward {g : Stage X W} {P : ℕ → Quad X}
    (st : ∀ k, k < n → Strict s (g.H (P k)))
    (rec : ∀ k (hk : k < n), (P (k+1)).P = (g.reduce (P k) (st k hk)).P) :
    ∃ a : ∀ i : Fin n, Strict s (g.H (Reverse n P (i.val+1))),
      ∀ i : Fin n, (Reverse n P i.val).P = (g.reduce (Reverse n P (i.val+1)) (a i)).P := by
  refine ⟨fun i => st _ (by omega),fun i => ?_⟩
  unfold Reverse
  rw [show n - i.val = n - (i.val+1) + 1 by omega]
  exact rec _ (by omega)

omit [FiniteDimensional ℝ Y] in
/-- The stacked Hessian is specified by its actual quadratic form on
trajectories. The only comparison inputs are stage and terminal orders. -/
theorem comparison_directions (c : Channels A B W) (d : Channels B A W)
    (cu : c.e = d.j) (cv : c.j = d.e)
    (rc : LinearMap.range c.j = s.V) (rd : LinearMap.range d.j = s.U)
    (sameA : l.A = h.A) (sameB : l.B = h.B)
    (U : Seq n A →ₗ[ℝ] Y) (V : Seq n B →ₗ[ℝ] Y) (q : I → Quad Y)
    (Q : I → X →ₗ[ℝ] X) (R : I → W →ₗ[ℝ] W)
    (ql : ∀ i, Below (t.a 0).P (Q i)) (qh : ∀ i, Below (Q i) (t.b 0).P)
    (rl : ∀ i, Below l.D (R i)) (rh : ∀ i, Below (R i) h.D)
    (stack : ∀ u v, ∃ x : ℕ → X, x 0 = 0 ∧
      (∀ k : Fin n, x (k.val+1) = h.A (x k.val) + h.B (joint c u v k)) ∧
      ∀ i, ⟪U u + V v,(q i).P (U u + V v)⟫ = variation (Q i) (R i) (joint c u v) x) :
    (∃ D : Seq n B →ₗ[ℝ] Seq n A, Causal D ∧
      ∀ i v, v ≠ 0 → ⟪U (D v)+V v,(q i).P (U (D v)+V v)⟫ < 0) ∧
    (∃ E : Seq n A →ₗ[ℝ] Seq n B, Causal E ∧
      ∀ i u, u ≠ 0 → 0 < ⟪U u+V (E u),(q i).P (U u+V (E u))⟫) := by
  constructor
  · obtain ⟨st,rec⟩ := forward (fun k hk => (t.high k hk).strict (t.pos k hk)) t.right
    obtain ⟨D,cd,sign⟩ := strict_variation h c _ st rec (-1) (by
      intro i w hw ne
      rw [rc] at hw
      simpa using (st i).neg w hw ne)
    refine ⟨D,cd,fun i v nv => ?_⟩
    obtain ⟨x,hx,dyn,cost⟩ := stack (D v) v
    rw [cost]
    apply lt_of_le_of_lt (variation_mono (qh i) (rh i) _ _)
    simpa [Reverse] using sign v nv x hx dyn
  · obtain ⟨st,rec⟩ := forward (fun k hk => (t.low k hk).strict (t.pos k hk)) t.left
    obtain ⟨E,ce,sign⟩ := strict_variation l d _ st rec 1 (by
      intro i w hw ne
      rw [rd] at hw
      simpa using (st i).pos w hw ne)
    refine ⟨E,ce,fun i u nu => ?_⟩
    obtain ⟨x,hx,dyn,cost⟩ := stack u (E u)
    have flip : joint d (E u) u = joint c u (E u) := by
      funext k
      simp only [joint,cu,cv,add_comm]
    have a := sign u nu x hx (by rw [sameA,sameB,flip]; exact dyn)
    rw [cost]
    apply lt_of_lt_of_le _ (variation_mono (ql i) (rl i) _ _)
    simpa [Reverse,flip] using a

variable [FiniteDimensional ℝ A] [FiniteDimensional ℝ B] [Fintype I]
    [MeasurableSpace A] [BorelSpace A] [MeasurableSpace B] [BorelSpace B]

/-- Lower comparison feedback gives a finite typewise floor after
absorbing all affine terms, even for nonzero initial conditions. -/
theorem finite_floor (D : Seq n B →ₗ[ℝ] Seq n A)
    (U : Seq n A →ₗ[ℝ] Y) (V : Seq n B →ₗ[ℝ] Y) (q : I → Quad Y)
    (p : I → ℝ) (hp : ∀ i, 0 < p i)
    (E : Seq n A →ₗ[ℝ] Seq n B) (ce : Causal E) (cd : Causal D)
    (pos : ∀ i u, u ≠ 0 → 0 < ⟪U u+V (E u),(q i).P (U u+V (E u))⟫) :
    ∃ l, Tested D U V q l p := by
  let neg : I → Quad Y := fun i =>
    ⟨-(q i).P,-(q i).r,-(q i).c,by intro x y; simp [(q i).sym x y]⟩
  let T := U + V.comp E
  have hn (i : I) (u : Seq n A) (hu : u ≠ 0) : ⟪T u,(neg i).P (T u)⟫ < 0 := by
    simp only [neg,LinearMap.neg_apply,inner_neg_right,neg_lt_zero]; exact pos i u hu
  choose a G ha _ bound _ using fun i => coercive (neg i) T (hn i)
  have low (i : I) (u) : -G i 0 ≤ (q i).val (U u + V (E u)) := by
    have b := bound i 0 u
    simp only [zero_add,Quad.val,cost,neg,LinearMap.neg_apply,inner_neg_right] at b
    change -G i 0 ≤ (q i).val (T u)
    unfold Quad.val cost
    linarith [mul_nonneg (ha i).le (sq_nonneg ‖u‖)]
  refine ⟨prior p (fun i => -G i 0),Unit,inferInstance,Measure.dirac (),inferInstance,
    fun _ => E,fun _ => ce,E.continuous_of_finiteDimensional.measurable.comp measurable_snd,
    fun w => memLp_const _,fun w => ?_⟩
  apply Finset.sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (hp i).le
  simp only [integral_const,probReal_univ,one_smul]
  have a := low i (w i + D (closeLoop E D (w i)))
  rw [← close_eq ce cd (w i)] at a
  exact a
end Signaling
