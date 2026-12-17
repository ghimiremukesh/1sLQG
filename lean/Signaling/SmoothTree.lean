import Signaling.Coordinates

noncomputable section
namespace Signaling.Smooth
open Logits
open scoped RealInnerProductSpace
variable {X W I A Z : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] [Fintype A] [Nonempty A]
    [NormedAddCommGroup Z] [NormedSpace ℝ Z]
    {s : Players W} {n : ℕ} (g : ModelData X W I)

theorem mass_total (r : Row I) (φ : I → A → ℝ) :
    ∑ a, mass r.p φ a = 1 := by
  unfold mass
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum,show ∀ i, (∑ a, soft (φ i) a) = 1 from
    fun i => (softRow (φ i)).total,mul_one]
  exact r.total

def massRow (r : Row I) (φ : I → A → ℝ) : Row A where
  p := mass r.p φ
  nonneg a := Finset.sum_nonneg (fun i _ => mul_nonneg (r.nonneg i) ((softRow (φ i)).nonneg a))
  total := mass_total r φ

/-- Histories list the most recent branch first. The logit function may
be a coordinate table or a smooth parametrization of it. -/
def root (φ : List A → Z → I → A → ℝ) : ℕ → List A → (Z → I → ℝ) → Z → Coeff X
  | 0,_,p,z => mix (p z) (fun i => coordinates (g.terminal i))
  | k+1,h,p,z => mix (mass (p z) (φ h z)) (fun a =>
      (matrices g).update (bayes (p z) (φ h z) a)
        (root φ k (a::h) (fun y => bayes (p y) (φ h y) a) z))

theorem compute (domain : Domain g s n) (φ : List A → Z → I → A → ℝ) (z : Z)
    (smooth : ∀ h i a, ContDiffAt ℝ 2 (fun y => φ h y i a) z)
    (k : ℕ) (hk : k ≤ n) (h : List A) (p : Z → I → ℝ) (b : Belief p z) :
    Computed A s z p (root g φ k h p) ∧
    ∃ q, domain.ok k q ∧ coordinates q = root g φ k h p z := by
  induction k generalizing h p with
  | zero =>
    rw [root]
    exact ⟨.leaf _ _,_,domain.avg (A := I) ⟨p z,b.nonneg,b.total⟩ 0 _ domain.term,
      coordinates_mix (p z) g.terminal⟩
  | succ k ih =>
    have kn : k < n := hk
    let post := fun a y => bayes (p y) (φ h y) a
    have be (a) : Belief (post a) z := (belief_step b (smooth h) a).2
    have child a := ih kn.le (a::h) (post a) (be a)
    choose q good eq using fun a => (child a).2
    let r := fun a => (⟨post a z,(be a).nonneg,(be a).total⟩ : Row I)
    choose st inside using fun a => domain.stage k kn (r a) (q a) (good a)
    let v := fun a => (g.stage (post a z)).reduce (q a) (st a)
    let branch := fun a => root g φ k (a::h) (post a)
    have e (a) : (matrices g).H (post a z) (branch a z) =
        ((g.stage (post a z)).H (q a)).toContinuousLinearMap := by
      unfold branch; rw [← eq a,hessian]
    have data (a) :
        Sym ((matrices g).H (post a z) (branch a z)).toLinearMap ∧
          Strict s ((matrices g).H (post a z) (branch a z)).toLinearMap := by
      rw [e a]
      exact ⟨(g.stage _).symH _,st a⟩
    let m := massRow ⟨p z,b.nonneg,b.total⟩ (φ h z)
    refine ⟨?_,_,domain.avg m _ v inside,?_⟩
    · have unfold_root : root g φ (k+1) h p = (fun y => mix (mass (p y) (φ h y))
          (fun a => (matrices g).update (post a y) (branch a y))) := by
        funext y; rw [root]
      rw [unfold_root]
      exact .branch p (φ h) (smooth h) branch (matrices g) (fun a => (child a).1)
        (fun a => (data a).1) (fun a => (data a).2)
    · rw [coordinates_mix,root]
      apply congrArg (mix m.p)
      funext a
      exact (coordinates_reduce g (post a z) (q a) (st a)).trans
        (congrArg ((matrices g).update (post a z)) (eq a))

def loss (φ : List A → Z → I → A → ℝ) (n : ℕ) (p : Row I) (x : X) (z : Z) :=
  let q := root g φ n [] (fun _ => p.p) z
  ⟪x,q.P x⟫/2 + ⟪x,q.r⟫ + q.c

theorem smooth_loss (domain : Domain g s n) (φ : List A → Z → I → A → ℝ)
    (p : Row I) (x : X) (z : Z)
    (smooth : ∀ h i a, ContDiffAt ℝ 2 (fun y => φ h y i a) z) :
    ContDiffAt ℝ 2 (loss g φ n p x) z :=
  root_regular p (compute g domain φ z smooth n le_rfl [] (fun _ => p.p)
    ⟨p.nonneg,p.total,fun _ => contDiffAt_const⟩).1 x
end Signaling.Smooth
