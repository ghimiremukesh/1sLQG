import Signaling.Closure

namespace Signaling
noncomputable section
open scoped RealInnerProductSpace
open LinearMap

variable {W X : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    {s : Players W}

/-- Compare games by switching first one saddle coordinate, then the other. -/
theorem saddle_mono {f g : W → ℝ} {x y : W} (a : Saddle s f x)
    (b : Saddle s g y) (le : ∀ w, f w ≤ g w) : f x ≤ g y := by
  obtain ⟨u,hu,v,hv,h⟩ := s.split (y-x)
  apply (a.1 u hu).trans
  apply (le _).trans
  rw [show x + u = y + -v by rw [sub_eq_iff_eq_add.mp h]; abel]
  exact b.2 (-v) (s.V.neg_mem hv)

variable {H : W →ₗ[ℝ] W} {γ : ℝ}

structure Margin (s : Players W) (H : W →ₗ[ℝ] W) (γ : ℝ) : Prop where
  pos : ∀ u ∈ s.U, γ * ‖u‖^2 ≤ ⟪u,H u⟫
  neg : ∀ v ∈ s.V, ⟪v,H v⟫ ≤ -(γ * ‖v‖^2)

theorem Margin.strict (m : Margin s H γ) (hg : 0 < γ) : Strict s H := by
  constructor
  · intro u hu ne; exact lt_of_lt_of_le (by positivity) (m.pos u hu)
  · intro v hv ne; exact lt_of_le_of_lt (m.neg v hv) (neg_neg_of_pos (by positivity))

theorem Margin.control (m : Margin s H γ) (sym : Sym H) (z : W) :
    γ * ‖z‖ ≤ ‖H z‖ := by
  obtain ⟨u,hu,v,hv,rfl⟩ := s.split z
  have ort := s.orth u hu v hv
  have h1 : ‖u+v‖^2 = ‖u‖^2+‖v‖^2 := by
    simp only [← real_inner_self_eq_norm_sq,inner_add_left,inner_add_right,
      real_inner_comm u v,ort,add_zero,zero_add]
  have h2 : ‖u-v‖ = ‖u+v‖ := by
    have heq : ‖u-v‖^2 = ‖u+v‖^2 := by
      rw [h1]
      simp only [← real_inner_self_eq_norm_sq,inner_sub_left,inner_sub_right,
        real_inner_comm u v,ort]
      ring
    nlinarith [norm_nonneg (u-v),norm_nonneg (u+v)]
  have key := (le_abs_self _).trans (abs_real_inner_le_norm (u-v) (H (u+v)))
  rw [signed_identity sym,h2] at key
  by_cases h : u+v = 0
  · simp [h]
  apply le_of_mul_le_mul_left _ (norm_pos_iff.mpr h)
  rw [← mul_left_comm,← sq,h1,mul_add]
  linarith [m.pos u hu,m.neg v hv]

theorem inverse_bound [FiniteDimensional ℝ W] (m : Margin s H γ)
    (sym : Sym H) (hg : 0 < γ) (x : W) :
    ‖solver sym (m.strict hg) x‖ ≤ ‖x‖ / γ := by
  rw [le_div_iff₀ hg,mul_comm]
  simpa only [solve_eq] using m.control sym (solver sym (m.strict hg) x)

def Below (A B : W →ₗ[ℝ] W) := ∀ z, ⟪z,A z⟫ ≤ ⟪z,B z⟫

variable {ι : Type*} [Fintype ι]

theorem below_average {P : ι → Quad W} {A B : W →ₗ[ℝ] W}
    (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (sum : ∑ i, p i = 1)
    (lo : ∀ i, Below A (P i).P) (hi : ∀ i, Below (P i).P B) :
    Below A (average p P).P ∧ Below (average p P).P B := by
  have avg (x : W) (c : ℝ) : ∑ i, p i * c = c := by rw [← Finset.sum_mul,sum,one_mul]
  constructor <;> intro z <;>
    simp only [average,LinearMap.sum_apply,LinearMap.smul_apply,inner_sum,real_inner_smul_right]
  · calc
      _ = ∑ i, p i * ⟪z,A z⟫ := (avg z _).symm
      _ ≤ _ := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (lo i z) (hp i)
  · exact (Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (hi i z) (hp i)).trans_eq (avg z _)

variable [FiniteDimensional ℝ W] [FiniteDimensional ℝ X]

def bare (q : Quad X) : Quad X := ⟨q.P,0,0,q.sym⟩

theorem homogeneous (g : Stage X W) (q : Quad X) (hs : Strict s (g.H q)) (x : X) :
    let a := g.reduce q hs
    ∃ z, Saddle s (g.stageCost (bare q) x) z ∧
      g.stageCost (bare q) x z = ⟪x,a.P x⟫/2 := by
  obtain ⟨⟨h,_⟩,he⟩ := g.edge (bare q) hs x
  refine ⟨_,h,he.trans ?_⟩
  dsimp only [Quad.val,cost,Stage.reduce,Stage.h,bare]
  simp
  rfl

/-- Single comparison step for arbitrary state and control dimensions.
The affine terms in the child values may be completely different. -/
theorem compare_step {g h : Stage X W} {p q : Quad X}
    (a : g.A = h.A) (b : g.B = h.B) (d : Below g.D h.D) (le : Below p.P q.P) :
    Below (g.H p) (h.H q) ∧ ∀ (m : Strict s (g.H p)) (n : Strict s (h.H q)),
      Below (g.reduce p m).P (h.reduce q n).P := by
  constructor
  · intro z
    simp only [Stage.H,LinearMap.add_apply,LinearMap.comp_apply,
      inner_add_right,adjoint_inner_right,b]
    exact add_le_add (d z) (le _)
  · intro m n x
    obtain ⟨u,su,hu⟩ := homogeneous g p m x
    obtain ⟨v,sv,hv⟩ := homogeneous h q n x
    have ord : ∀ w, g.stageCost (bare p) x w ≤ h.stageCost (bare q) x w := by
      intro w
      simp only [Stage.stageCost,bare,Quad.val,cost,inner_zero_right,add_zero,a,b]
      exact add_le_add (by linarith [d w]) (by linarith [le (h.A x + h.B w)])
    have t := saddle_mono su sv ord
    rw [hu,hv] at t
    linarith
end
end Signaling
