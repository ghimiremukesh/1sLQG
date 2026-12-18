import Signaling.SmoothTree
import Signaling.Clipping

noncomputable section
namespace Signaling.Projected
open Set Filter Topology Smooth
open scoped RealInnerProductSpace
variable {J : Type} [Fintype J] {C η β : ℝ}
local notation "Z" => EuclideanSpace ℝ J

def candidate (C η β : ℝ) (f : Z → ℝ) (x : Z) (k : ℕ) :=
  clip C (x - (η*β^k) • grad f x)

def First (C η β : ℝ) (f : Z → ℝ) (x : Z) (k : ℕ) :=
  Accept f (grad f) x (candidate C η β f x k) (η*β^k) ∧
  ∀ j < k, ¬ Accept f (grad f) x (candidate C η β f x j) (η*β^j)

def mapping (η β : ℝ) (x : ℕ → Z) (k : ℕ → ℕ) (i : ℕ) :=
  (η*β^(k i))⁻¹ • (x i - x (i+1))

structure Guarantees (C η β L : ℝ) (f : Z → ℝ) : Prop where
  positive : 0 < L
  lipschitz : ∀ x ∈ cube C, ∀ y ∈ cube C, ‖grad f x - grad f y‖ ≤ L * ‖x-y‖
  search : ∀ x ∈ cube C, ∃ k, First C η β f x k ∧
    min η (β/L) ≤ η*β^k ∧ η*β^k ≤ η
  trajectory : ∀ x₀ ∈ cube C, ∃ (x : ℕ → Z) (k : ℕ → ℕ), x 0 = x₀ ∧
    (∀ i, First C η β f (x i) (k i) ∧ x (i+1) = candidate C η β f (x i) (k i)) ∧
    (∀ i, min η (β/L) ≤ η*β^(k i) ∧ η*β^(k i) ≤ η) ∧
    (∀ bot, (∀ z ∈ cube C, bot ≤ f z) → ∀ N : ℕ, 0 < N →
      ∃ i < N, ‖mapping η β x k i‖^2 ≤ 2*(f x₀-bot)/(min η (β/L)*N)) ∧
    ∀ (a : ℕ → ℕ), StrictMono a → ∀ z, Tendsto (x ∘ a) atTop (𝓝 z) →
      z ∈ cube C ∧ ∀ y ∈ cube C, 0 ≤ ⟪grad f z,y-z⟫

/-- Construct the actual infinite clipped run using the first acceptable
trial at each step. No sequence of step sizes or convergence is assumed. -/
theorem optimize (c : 0 < C) (e : 0 < η) (p : 0 < β) (u : β < 1)
    (f : Z → ℝ) (h : ∀ x ∈ cube C, ContDiffAt ℝ 2 f x) :
    ∃ L, Guarantees C η β L f := by
  have d := fun x hx => Smooth.gradient (h x hx)
  obtain ⟨L,pos,b⟩ := smooth_bound (convex_cube C) (compact_cube C) (fun x hx => (d x hx).1)
  have find (x : Z) (hx : x ∈ cube C) :
      ∃ k, First C η β f x k ∧ min η (β/L) ≤ η*β^k ∧ η*β^k ≤ η := by
    obtain ⟨k,a,m,l⟩ := backtracking (convex_cube C) (fun y hy => (d y hy).2)
      b pos hx e p u (candidate C η β f x) (fun _ => (clip_project c.le _).1)
    exact ⟨k,⟨a,m⟩,l⟩
  refine ⟨L,pos,b,find,?_⟩
  intro x₀ hx₀
  let S := cube (I := J) C
  choose index hi using fun z : S => find z.val z.property
  let step := fun z : S =>
    (⟨candidate C η β f z.val (index z),(clip_project c.le _).1⟩ : S)
  let seq := fun i : ℕ => step^[i] (⟨x₀,hx₀⟩ : S)
  let x := fun i => (seq i).val
  let k := fun i => index (seq i)
  let α := fun i => η*β^(k i)
  have next (i) : x (i+1) = candidate C η β f (x i) (k i) := by
    change (step^[i+1] _).val = (step (step^[i] _)).val
    rw [Function.iterate_succ_apply']
  have run (bot : ℝ) (low : ∀ z ∈ S, bot ≤ f z) :
      Run S f (grad f) x (mapping η β x k) α (min η (β/L)) η bot := by
    refine ⟨convex_cube _,lt_min e (div_pos p pos),fun i => (hi (seq i)).2,
      fun i => (seq i).property,fun i => low _ (seq i).property,?_,?_,?_⟩
    · intro i
      exact (smul_inv_smul₀ (show α i ≠ 0 by unfold α; positivity) _).symm
    · intro i
      rw [next]
      exact clip_project c.le _
    · intro i
      rw [next]
      exact (hi (seq i)).1.1
  refine ⟨x,k,rfl,fun i => ⟨(hi (seq i)).1,next i⟩,fun i => (hi (seq i)).2,
    fun bot low => (run bot low).rate,?_⟩
  have cf : ContinuousOn f S := fun z hz => (h z hz).continuousAt.continuousWithinAt
  obtain ⟨z,_,low⟩ := (compact_cube C).exists_isMinOn ⟨x₀,hx₀⟩ cf
  have cg : ContinuousOn (grad f) S := fun x hx =>
    (d x hx).1.continuousAt.continuousWithinAt
  exact fun a inc y limit => (run (f z) (fun _ hy => low hy)).stationary
    (compact_cube C) cg inc limit

/-- Projected backtracking with a concrete finite tree objective. The comparison and
separable constructions both supply the same domain interface. -/
theorem tree_backtracking {X W I A : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] [Fintype A] [Nonempty A]
    {s : Players W} {n : ℕ} (g : ModelData X W I) (domain : Domain g s n)
    (p₀ : Row I) (x : X) (φ : List A → Z → I → A → ℝ)
    (sm : ∀ z ∈ cube C, ∀ h i a, ContDiffAt ℝ 2 (fun y => φ h y i a) z)
    (c : 0 < C) (e : 0 < η) (p : 0 < β) (u : β < 1) :
    ∃ L, Guarantees C η β L (loss g φ n p₀ x) :=
  optimize c e p u _ (fun z hz => smooth_loss g domain φ p₀ x z (sm z hz))

end Signaling.Projected
