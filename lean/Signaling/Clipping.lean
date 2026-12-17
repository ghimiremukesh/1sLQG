import Signaling.Smooth

noncomputable section
namespace Signaling.Projected
open Set
variable {I : Type} [Fintype I]
def cube (C : ℝ) := {x : EuclideanSpace ℝ I | ∀ i, x i ∈ Icc (-C) C}

def clip (C : ℝ) (x : EuclideanSpace ℝ I) : EuclideanSpace ℝ I :=
  WithLp.toLp 2 fun i => max (-C) (min C (x i))

omit [Fintype I] in
theorem compact_cube (C : ℝ) : IsCompact (cube (I := I) C) := by
  have eq : cube (I := I) C = (WithLp.toLp 2) ''
      Icc (fun _ : I => -C) (fun _ => C) := by
    ext x
    constructor
    · intro h; exact ⟨x.ofLp,⟨fun i => (h i).1,fun i => (h i).2⟩,rfl⟩
    · rintro ⟨y,⟨l,r⟩,rfl⟩; exact fun i => ⟨l i,r i⟩
  rw [eq]
  exact isCompact_Icc.image (by fun_prop)

omit [Fintype I] in
theorem convex_cube (C : ℝ) : Convex ℝ (cube (I := I) C) := by
  intro x hx y hy a b ha hb hab i
  exact (convex_Icc (𝕜 := ℝ) (-C) C) (hx i) (hy i) ha hb hab

theorem clip_project {C : ℝ} (h : 0 ≤ C) (x : EuclideanSpace ℝ I) :
    Projects (cube C) x (clip C x) := by
  have l : -C ≤ C := by linarith
  constructor
  · exact fun _ => ⟨le_max_left ..,max_le l (min_le_left ..)⟩
  intro y hy
  rw [EuclideanSpace.norm_sq_eq,EuclideanSpace.norm_sq_eq]
  apply Finset.sum_le_sum
  intro i _
  change ‖x i - max (-C) (min C (x i))‖^2 ≤ ‖x i-y i‖^2
  rw [Real.norm_eq_abs,Real.norm_eq_abs,sq_abs,sq_abs]
  obtain ⟨a,b⟩ := hy i
  rcases le_total C (x i) with r | r
  · rw [min_eq_left r,max_eq_right l]; nlinarith
  rw [min_eq_right r]
  rcases le_total (x i) (-C) with u | u
  · rw [max_eq_left u]; nlinarith
  rw [max_eq_right u,sub_self]; nlinarith

theorem clipped_backtracking {C η β : ℝ} (c : 0 < C) (e : 0 < η) (p : 0 < β) (u : β < 1)
    (f : EuclideanSpace ℝ I → ℝ) (h : ∀ x ∈ cube C, ContDiffAt ℝ 2 f x) :
    ∃ L : ℝ, 0 < L ∧ ∀ x ∈ cube C,
      let z := fun k : ℕ => clip C (x - (η*β^k) • Smooth.grad f x)
      ∃ k : ℕ, Accept f (Smooth.grad f) x (z k) (η*β^k) ∧
        (∀ j < k, ¬ Accept f (Smooth.grad f) x (z j) (η*β^j)) ∧
        min η (β/L) ≤ η*β^k ∧ η*β^k ≤ η := by
  have d := fun x hx => Smooth.gradient (h x hx)
  obtain ⟨L,pos,b⟩ := smooth_bound (convex_cube C) (compact_cube C) (fun x hx => (d x hx).1)
  refine ⟨L,pos,fun x hx => ?_⟩
  exact backtracking (convex_cube C) (fun y hy => (d y hy).2) b pos hx e p u _
    (fun _ => (clip_project c.le _).1)
end Signaling.Projected
