import Signaling.Uniform
import Signaling.Encoding

noncomputable section
namespace Signaling
open scoped RealInnerProductSpace
open LinearMap Set
variable {W I : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] {s : Players W} {H : W →ₗ[ℝ] W}

def maxPlayer (X : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X] : Players X :=
  ⟨⊥,⊤,fun z => ⟨0,by simp,z,by simp,by simp⟩,by
    intro u hu v _
    simp [show u = 0 from hu]⟩

def restrictV (s : Players W) (H : W →ₗ[ℝ] W) :=
  adjoint s.V.subtype ∘ₗ H ∘ₗ s.V.subtype

theorem v_pivot (sym : Sym H) (st : Strict s H) :
    Sym (restrictV s H) ∧ Strict (maxPlayer s.V) (restrictV s H) := by
  constructor
  · intro x y
    simp only [restrictV,comp_apply,adjoint_inner_right]
    exact sym _ _
  · constructor
    · intro x hx ne; exact (ne hx).elim
    · intro x _ ne
      simp only [restrictV,comp_apply,adjoint_inner_right]
      exact st.neg x x.property (by intro e; exact ne (Subtype.ext e))

def schur (sym : Sym H) (st : Strict s H) (u : W) :=
  let b := adjoint s.V.subtype (H u)
  ⟪u,H u⟫ - ⟪b,solver (v_pivot sym st).1 (v_pivot sym st).2 b⟫

theorem eliminate_v (sym : Sym H) (st : Strict s H) (d : W) :
    IsGreatest (range (fun v : s.V => ⟪d+v.val,H (d+v.val)⟫)) (schur sym st d) := by
  let b := adjoint s.V.subtype (H d)
  let c := ⟪d,H d⟫ / 2
  let z := -(solver (v_pivot sym st).1 (v_pivot sym st).2 b)
  have eq (v : s.V) : ⟪d+v.val,H (d+v.val)⟫ =
      2 * cost (restrictV s H) b c v := by
    simp only [map_add,inner_add_left,inner_add_right,sym d v.val,cost,b,c,restrictV,
      comp_apply,adjoint_inner_right,Submodule.subtype_apply]
    ring
  obtain ⟨⟨sat,_⟩,ev⟩ := solve_saddle (v_pivot sym st).1 (v_pivot sym st).2 b c
  have val : 2 * cost (restrictV s H) b c z = schur sym st d := by
    unfold z
    rw [ev]
    unfold schur
    dsimp only [b,c]
    ring
  refine ⟨⟨z,(eq z).trans val⟩,?_⟩
  rintro _ ⟨v,rfl⟩
  have a := sat.2 (v-z) (by exact Submodule.mem_top)
  change cost _ b c (z+(v-z)) ≤ cost _ b c z at a
  rw [add_sub_cancel] at a
  simp only [eq,← val]
  linarith

/-- The continuation discrepancy may depend on the new state, hence
on the current response. Only its allowance must be uniform. -/
structure Edge (s : Players W) where
  H : W →ₗ[ℝ] W
  sym : Sym H
  st : Strict s H
  d : W
  hd : d ∈ s.U
  b : ℝ
  dist : ‖d‖ ≤ b
  κ : ℝ
  pos : 0 ≤ κ
  maxeig : ∀ u ∈ s.U, schur sym st u ≤ κ * ‖u‖^2

def Edge.penalty (e : Edge s) := e.κ * e.b^2 / 2

def Edge.inc (e : Edge s) (v : s.V) := ⟪e.d+v.val,e.H (e.d+v.val)⟫ / 2

theorem Edge.bounds (e : Edge s) : 0 ≤ e.inc 0 ∧ ∀ v, e.inc v ≤ e.penalty := by
  constructor
  · simp only [inc,Submodule.coe_zero,add_zero]
    by_cases h : e.d = 0
    · simp [h]
    exact div_nonneg (e.st.pos e.d e.hd h).le (by norm_num)
  intro v
  apply div_le_div_of_nonneg_right _ (by norm_num)
  apply ((eliminate_v e.sym e.st e.d).2 (mem_range_self v)).trans
  apply (e.maxeig _ e.hd).trans
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) e.dist 2) e.pos

/-- Bellman recursion in residual coordinates. Each possible current
P2 deviation leads to its own child state and continuation gap. -/
inductive Encoded (I : Type) [Fintype I] (s : Players W) (cap : ℝ) :
    ℕ → ℝ → ℝ → Prop
  | leaf : Encoded I s cap 0 0 0
  | branch {k} (p : Row I) (e : I → Edge s) (E B : I → ℝ) (gap : I → s.V → ℝ)
      (bound : ∀ i, (e i).penalty ≤ cap)
      (child : ∀ i v, Encoded I s cap k (gap i v) (E i))
      (br : ∀ i, IsLUB (range fun v => (e i).inc v + gap i v) (B i)) :
      Encoded I s cap (k+1) (∑ i, p.p i * B i) (∑ i, p.p i * ((e i).penalty + E i))

theorem encoded_bound {cap δ E : ℝ} {n : ℕ} (h : Encoded I s cap n δ E) :
    0 ≤ δ ∧ δ ≤ E ∧ E ≤ n * cap := by
  induction h with
  | leaf => simp
  | @branch k p e E B gap bound child br ih =>
    refine ⟨Finset.sum_nonneg fun i _ => mul_nonneg (p.nonneg i) ?_,
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (p.nonneg i),?_⟩
    · exact (add_nonneg (e i).bounds.1 (ih i 0).1).trans ((br i).1 (mem_range_self 0))
    · apply (br i).2
      rintro _ ⟨v,rfl⟩
      exact add_le_add ((e i).bounds.2 _) (ih i v).2.1
    · calc
        _ ≤ ∑ i, p.p i * (cap + k * cap) := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (add_le_add (bound i) (ih i 0).2.2) (p.nonneg i)
        _ = _ := by rw [← Finset.sum_mul,p.total]; push_cast; ring

theorem centered_response (e : Edge s) (b z : W) (c : ℝ) (stat : e.H z = -b)
    (gap : s.V → ℝ) (B : ℝ)
    (h : IsLUB (range fun v : s.V => cost e.H b c (z+(e.d+v.val)) + gap v) B) :
    IsLUB (range fun v => e.inc v + gap v) (B - cost e.H b c z) := by
  constructor
  · rintro _ ⟨v,rfl⟩
    have a : cost e.H b c (z+(e.d+v.val)) + gap v ≤ B := h.1 (mem_range_self v)
    rw [completion e.sym b c z stat] at a
    simp only [Edge.inc]
    linarith
  · intro a ha
    rw [sub_le_iff_le_add]
    apply h.2
    rintro _ ⟨v,rfl⟩
    have l : e.inc v + gap v ≤ a := ha (mem_range_self v)
    unfold Edge.inc at l
    simp only [completion e.sym b c z stat]
    linarith
end Signaling
