import Signaling.Approximation
import Signaling.Smooth

noncomputable section
namespace Signaling.Logits
open scoped RealInnerProductSpace
open Set
variable {X W I J : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [Fintype I] [Fintype J]

/-- A unilateral substitution on the nominal tree. At a node the gap
is the expected sum of the displacement of the stage quadratic and the
gap in the continuation at the new state. Leaf continuations coincide. -/
inductive Substitution (I : Type) [Fintype I] (s : Players W) (side : Bool) : ℝ → Prop
  | leaf : Substitution I s side 0
  | node (p : Row I) (H : I → W →ₗ[ℝ] W) (b z d : I → W) (c e : I → ℝ)
      (sym : ∀ i, Sym (H i)) (st : ∀ i, Strict s (H i))
      (stationary : ∀ i, H i (z i) = -b i)
      (mem : ∀ i, d i ∈ if side then s.U else s.V)
      (next : ∀ i, Substitution I s side (e i)) : Substitution I s side
      (∑ i, p.p i * (cost (H i) (b i) (c i) (z i+d i) - cost (H i) (b i) (c i) (z i) + e i))

theorem substitution_sign {s : Players W} {side : Bool} {e : ℝ}
    (h : Substitution I s side e) : if side then 0 ≤ e else e ≤ 0 := by
  induction h with
  | leaf => simp
  | node p H b z d c e sym st stat mem next ih =>
    cases side
    · apply Finset.sum_nonpos
      intro i _
      apply mul_nonpos_of_nonneg_of_nonpos (p.nonneg i)
      rw [completion (sym i) _ _ _ (stat i)]
      have he : e i ≤ 0 := ih i
      by_cases h : d i = 0
      · simpa [h] using he
      linarith [(st i).neg _ (mem i) h]
    · apply Finset.sum_nonneg
      intro i _
      apply mul_nonneg (p.nonneg i)
      rw [completion (sym i) _ _ _ (stat i)]
      have he : 0 ≤ e i := ih i
      by_cases h : d i = 0
      · simpa [h] using he
      linarith [(st i).pos _ (mem i) h]

variable {P Q : Type} [TopologicalSpace P] [TopologicalSpace Q]

/-- A realized path using two independently selected feedback policies.
Weights and posteriors are input coordinates, so continuity is only
required in the feedbacks, never in a posterior at an unreached history. -/
inductive Rollout (P Q X W : Type) [TopologicalSpace P] [TopologicalSpace Q]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [NormedAddCommGroup X]
    [InnerProductSpace ℝ X] : (P × Q → X) → (P × Q → ℝ) → Prop
  | terminal (q : Quad X) (x : P × Q → X) :
      Rollout P Q X W x (fun z => q.val (x z))
  | step (g : Stage X W) (x : P × Q → X) (u : P → X → W) (v : Q → X → W)
      (cu : Continuous (Function.uncurry u)) (cv : Continuous (Function.uncurry v))
      (y : P × Q → W) (joint : ∀ z, y z = u z.1 (x z) + v z.2 (x z))
      (tail : P × Q → ℝ)
      (sub : Rollout P Q X W (fun z => g.A (x z) + g.B (y z)) tail) :
      Rollout P Q X W x (fun z => ⟪y z,g.D (y z)⟫/2 + tail z)

variable [FiniteDimensional ℝ X] [FiniteDimensional ℝ W]
theorem rollout_cont {x : P × Q → X} {F : P × Q → ℝ}
    (h : Rollout P Q X W x F) (cx : Continuous x) : Continuous F := by
  induction h with
  | terminal q x =>
    have cp := q.P.continuous_of_finiteDimensional
    unfold Quad.val cost; fun_prop
  | step g x u v cu cv y joint tail sub ih =>
    have cy : Continuous y := by
      rw [funext joint]
      exact (cu.comp (continuous_fst.prodMk cx)).add (cv.comp (continuous_snd.prodMk cx))
    have ct := ih ((g.A.continuous_of_finiteDimensional.comp cx).add
      (g.B.continuous_of_finiteDimensional.comp cy))
    have cd := g.D.continuous_of_finiteDimensional
    fun_prop

variable [CompactSpace P] [CompactSpace Q]

theorem uniform_cost (pay : P → Q → J → ℝ) (x : X)
    (paths : ∀ j, Rollout P Q X W (fun _ => x) (fun z => pay z.1 z.2 j)) :
    ∃ M : ℝ, 0 ≤ M ∧ ∀ p q j, |pay p q j| ≤ M := by
  choose b hb using fun j => isCompact_univ.exists_bound_of_continuousOn
    (rollout_cont (paths j) continuous_const).continuousOn
  refine ⟨∑ j, |b j|,Finset.sum_nonneg (fun _ _ => abs_nonneg _),fun p q j => ?_⟩
  have le := hb j (p,q) (mem_univ _)
  rw [Real.norm_eq_abs] at le
  exact le.trans ((le_abs_self _).trans (Finset.single_le_sum (f := fun i => |b i|)
    (fun _ _ => abs_nonneg _) (Finset.mem_univ j)))

/-- M is chosen over all crossed paths and includes the nominal ones. -/
theorem stability {S : Set (J → ℝ)} {F : (J → ℝ) → ℝ}
    (pay : P → Q → J → ℝ) (x : X)
    (paths : ∀ j, Rollout P Q X W (fun _ => x) (fun z => pay z.1 z.2 j))
    (s : Players W) (u : (J → ℝ) → P) (v : (J → ℝ) → Q)
    (one : ∀ a ∈ S, ∀ y, Substitution I s false ((∑ j, a j * pay (u a) y j) - F a))
    (two : ∀ a ∈ S, ∀ y, Substitution I s true ((∑ j, a j * pay y (v a) j) - F a)) :
    ∃ M : ℝ, 0 ≤ M ∧ (∀ p q j, |pay p q j| ≤ M) ∧ Stable F S M := by
  obtain ⟨M,pos,b⟩ := uniform_cost pay x paths
  refine ⟨M,pos,b,crossed pay u v ?_ ?_ (fun _ _ _ _ => b _ _)⟩
  · exact fun a ha y => sub_nonpos.mp (substitution_sign (one a ha y))
  · exact fun a ha y => sub_nonneg.mp (substitution_sign (two a ha y))
end Signaling.Logits
