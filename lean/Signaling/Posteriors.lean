import Signaling.Family
import Signaling.Approximation

noncomputable section
namespace Signaling.Logits
open Set
variable {I A : Type} [Fintype I] [Fintype A]

abbrev Law (I A : Type) := List A × I → A → ℝ
abbrev Beliefs (I A : Type) := List A → I → ℝ

def branch (p : I → ℝ) (α : Law I A) (h : List A) (a : A) :=
  ∑ i, p i * α (h,i) a

/-- Bayes consistency without division. Adjacent rows must agree even
inside a zero-probability subtree once a posterior has been assigned. -/
def compatible (p : Row I) : Set (Law I A × Beliefs I A) :=
  (simplex (List A × I) A ×ˢ simplex (List A) I) ∩
  {z | z.2 [] = p.p ∧ ∀ h a i,
    branch (z.2 h) z.1 h a * z.2 (a::h) i = z.2 h i * z.1 (h,i) a}

theorem compact_compatible (p : Row I) :
    IsCompact (compatible (A := A) p) := by
  apply (compact_simplex.prod compact_simplex).inter_right
  simp only [ofPred_and,ofPred_forall]
  apply IsClosed.inter
  · apply isClosed_eq _ continuous_const; fun_prop
  apply isClosed_iInter
  intro h
  apply isClosed_iInter
  intro a
  apply isClosed_iInter
  intro i
  unfold branch
  apply isClosed_eq <;> fun_prop

variable (p : Row I) (α : Law I A)

def posteriorRows : Beliefs I A
  | [] => p.p
  | a::h =>
    let r := posteriorRows h
    if branch r α h a = 0 then p.p else fun i => r i * α (h,i) a / branch r α h a

/-- Every signaling law admits an extension, with a fixed fallback
prior for any impossible observation. -/
theorem covers (law : α ∈ simplex (List A × I) A) :
    (α,posteriorRows p α) ∈ compatible p := by
  have marg (h : List A) :
      (∀ i, 0 ≤ posteriorRows p α h i) ∧ ∑ i, posteriorRows p α h i = 1 := by
    induction h with
    | nil => exact ⟨p.nonneg,p.total⟩
    | cons a h ih =>
      have nn (i) := mul_nonneg (ih.1 i) ((law (h,i)).1 a)
      have b : 0 ≤ branch (posteriorRows p α h) α h a :=
        Finset.sum_nonneg fun i _ => nn i
      rw [posteriorRows]
      split
      · exact ⟨p.nonneg,p.total⟩
      next nz =>
        refine ⟨fun i => div_nonneg (nn i) b,?_⟩
        rw [← Finset.sum_div]
        exact div_self nz
  refine ⟨⟨law,marg⟩,rfl,?_⟩
  intro h a i
  change branch (posteriorRows p α h) α h a * posteriorRows p α (a::h) i = _
  rw [posteriorRows]
  dsimp only
  split
  next zero =>
    have b := Finset.single_le_sum (s := Finset.univ)
      (f := fun j => posteriorRows p α h j * α (h,j) a)
      (fun j _ => mul_nonneg ((marg h).1 j) ((law (h,j)).1 a)) (Finset.mem_univ i)
    rw [zero,zero_mul]
    exact le_antisymm (mul_nonneg ((marg h).1 i) ((law (h,i)).1 a)) (b.trans_eq zero)
  next ne => exact mul_div_cancel₀ _ ne

theorem tower_law {z : Law I A × Beliefs I A}
    (hz : z ∈ compatible p) (h : List A) (i : I) :
    ∑ a, branch (z.2 h) z.1 h a * z.2 (a::h) i = z.2 h i := by
  simp_rw [hz.2.2 h]
  rw [← Finset.mul_sum,(hz.1.1 (h,i)).2,mul_one]

/-- Iterating the posterior law preserves every typewise running-cost
average. This holds also for unused histories. -/
def predict (z : Law I A × Beliefs I A) (g : I → ℝ) : ℕ → List A → ℝ
  | 0,h => ∑ i, z.2 h i * g i
  | k+1,h => ∑ a, branch (z.2 h) z.1 h a * predict z g k (a::h)

theorem predict_eq {z : Law I A × Beliefs I A} (hz : z ∈ compatible p) (g : I → ℝ)
    (k : ℕ) (h : List A) : predict z g k h = ∑ i, z.2 h i * g i := by
  induction k generalizing h with
  | zero => rfl
  | succ k ih =>
    rw [predict]
    simp_rw [ih,Finset.mul_sum,← mul_assoc]
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul,tower_law p hz h]

/-- A list records completed actions in reverse order. -/
def history (w : ℕ → A) : ℕ → List A
  | 0 => []
  | k+1 => w k :: history w k

def jointMass (z : Law I A × Beliefs I A) (i : I) (w : ℕ → A) (n : ℕ) :=
  (∏ k ∈ Finset.range n, branch (z.2 (history w k)) z.1 (history w k) (w k)) *
    z.2 (history w n) i

theorem joint_eq {z : Law I A × Beliefs I A} (hz : z ∈ compatible p)
    (i : I) (w : ℕ → A) (n : ℕ) :
    jointMass z i w n = p.p i * ∏ k ∈ Finset.range n, z.1 (history w k,i) (w k) := by
  unfold jointMass
  induction n with
  | zero => simp [history,hz.2.1]
  | succ n ih =>
    rw [Finset.prod_range_succ,Finset.prod_range_succ,history,mul_assoc,hz.2.2,
      ← mul_assoc,ih,mul_assoc]

variable {J : Type}
theorem path_coverage (n : ℕ) (typeOf : J → I) (path : J → ℕ → A) :
    range (mass n (fun j => p.p (typeOf j))
      (fun j k => (history (path j) k.val,typeOf j)) (fun j k => path j k.val)) =
    range (fun z : compatible (A := A) p => fun j =>
      jointMass z.val (typeOf j) (path j) n) := by
  ext f
  constructor
  · rintro ⟨law,rfl⟩
    let a : Law I A := fun h => (law h).p
    have h := covers p a (fun j => ⟨(law j).nonneg,(law j).total⟩)
    refine ⟨⟨_,h⟩,funext fun j => ?_⟩
    have e := joint_eq p h (typeOf j) (path j) n
    rw [← Fin.prod_univ_eq_prod_range] at e
    exact e
  · rintro ⟨z,rfl⟩
    refine ⟨fun h => ⟨z.val.1 h,(z.property.1.1 h).1,(z.property.1.1 h).2⟩,funext fun j => ?_⟩
    have e := joint_eq p z.property (typeOf j) (path j) n
    rw [← Fin.prod_univ_eq_prod_range] at e
    exact e.symm

variable {X W : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] [Fintype J] [Nonempty A] {s : Players W}

/-- Finite-logit approximation with the compact belief domain and every signaling
row made explicit. J indexes complete paths including their private type. -/
theorem finite_logits (n : ℕ) (typeOf : J → I) (path : J → ℕ → A)
    {d : Parts s} {q : compatible (A := A) p → Quad X}
    {pay : compatible (A := A) p → compatible (A := A) p → X → J → ℝ}
    (tree : Family (compatible (A := A) p) A d
      (fun z j => jointMass z.val (typeOf j) (path j) n) q pay)
    (x : X) {R : ℝ} (hr : 0 < R) :
    let weight := fun j => p.p (typeOf j)
    let rows := fun j (k : Fin n) => (history (path j) k.val,typeOf j)
    let actions := fun j (k : Fin n) => path j k.val
    let a := fun z : compatible (A := A) p => fun j =>
      jointMass z.val (typeOf j) (path j) n
    let b := fromLogit n weight rows actions '' box R (List A × I) A
    ∃ (F : (J → ℝ) → ℝ) (M : ℝ), 0 ≤ M ∧ (∀ l r j, |pay l r x j| ≤ M) ∧
      (∀ z, F (a z) = (q z).val x) ∧
      ∃ u ∈ range a, ∃ v ∈ b, IsMinOn F (range a) u ∧ IsMinOn F b v ∧
        0 ≤ F v - F u ∧ F v - F u ≤ 2*M*(1-retention R (Fintype.card A)^n) := by
  let : CompactSpace (compatible (A := A) p) :=
    isCompact_iff_compactSpace.mp (compact_compatible p)
  have eq := path_coverage p n typeOf path
  have result := tree.approximate x n (fun j => p.p (typeOf j)) (fun _ => p.nonneg _)
    (fun j k => (history (path j) k.val,typeOf j)) (fun j k => path j k.val) eq.subset hr
  rw [eq] at result
  exact result
end Signaling.Logits
