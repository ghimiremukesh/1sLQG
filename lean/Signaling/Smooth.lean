import Signaling.Logits
import Signaling.Stationarity
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.InnerProductSpace.Dual

noncomputable section
namespace Signaling.Smooth
open scoped RealInnerProductSpace
open Logits
variable {Z X W A I : Type} [NormedAddCommGroup Z] [NormedSpace ℝ Z]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
    [Fintype I] [Fintype A] [Nonempty A] {z : Z}

theorem row {φ : Z → A → ℝ} (h : ∀ i, ContDiffAt ℝ 2 (fun x => φ x i) z) (i : A) :
    ContDiffAt ℝ 2 (fun x => soft (φ x) i) z :=
  (h i).exp.div (ContDiffAt.sum (fun j _ => (h j).exp)) (sum_pos (φ z)).ne'

theorem posterior {p a : Z → I → ℝ}
    (hp : ∀ i, ContDiffAt ℝ 2 (fun x => p x i) z)
    (ha : ∀ i, ContDiffAt ℝ 2 (fun x => a x i) z)
    (law : ∑ i, p z i = 1) (nonneg : ∀ i, 0 ≤ p z i)
    {r : ℝ} (pos : 0 < r) (floor : ∀ i, r ≤ a z i) :
    let m := fun x => ∑ i, p x i*a x i
    r ≤ m z ∧ ContDiffAt ℝ 2 m z ∧
      ∀ i, ContDiffAt ℝ 2 (fun x => p x i*a x i / m x) z := by
  let m := fun x => ∑ i, p x i*a x i
  have ge : r ≤ m z := calc
    r = ∑ i, p z i*r := by rw [← Finset.sum_mul,law,one_mul]
    _ ≤ _ := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (floor i) (nonneg i)
  have d : ContDiffAt ℝ 2 m z := ContDiffAt.sum (fun i _ => (hp i).mul (ha i))
  exact ⟨ge,d,fun i => ((hp i).mul (ha i)).div d (pos.trans_le ge).ne'⟩

/-- Posterior averaging of scalar, linear and operator coefficients. -/
theorem average {Y : Type} [NormedAddCommGroup Y] [NormedSpace ℝ Y]
    {p : I → Z → ℝ} {a : I → Z → Y}
    (hp : ∀ i, ContDiffAt ℝ 2 (p i) z) (ha : ∀ i, ContDiffAt ℝ 2 (a i) z) :
    ContDiffAt ℝ 2 (fun x => ∑ i, p i x • a i x) z :=
  ContDiffAt.sum (fun i _ => (hp i).smul (ha i))

theorem inv {s : Players W} {H : Z → W →L[ℝ] W} (d : ContDiffAt ℝ 2 H z)
    (sym : Sym (H z).toLinearMap) (st : Strict s (H z).toLinearMap) :
    ContDiffAt ℝ 2 (fun x => (H x).inverse) z ∧
    (H z).inverse = (solver sym st).toContinuousLinearEquiv.toContinuousLinearMap := by
  let e := (solver sym st).symm.toContinuousLinearEquiv
  have eq : e.toContinuousLinearMap = H z := rfl
  have i : (H z).IsInvertible := ⟨e,eq⟩
  exact ⟨i.contDiffAt_map_inverse.comp z d,ContinuousLinearMap.inverse_equiv e⟩

omit [FiniteDimensional ℝ X] in
/-- The five products in the Schur update. Transposes of fixed
dynamics are constants, so all inversions occur at strict pivots. -/
theorem reduction {s : Players W} (A Ad : X →L[ℝ] X)
    (B : W →L[ℝ] X) (Bd : X →L[ℝ] W)
    {P : Z → X →L[ℝ] X} {D : Z → W →L[ℝ] W} {r : Z → X} {c : Z → ℝ}
    (p : ContDiffAt ℝ 2 P z) (d : ContDiffAt ℝ 2 D z)
    (dr : ContDiffAt ℝ 2 r z) (dc : ContDiffAt ℝ 2 c z)
    (sym : Sym (D z + Bd.comp ((P z).comp B)).toLinearMap)
    (st : Strict s (D z + Bd.comp ((P z).comp B)).toLinearMap) :
    let H := fun x => D x + Bd.comp ((P x).comp B)
    let F := fun x => Bd.comp ((P x).comp A)
    let Ft := fun x => Ad.comp ((P x).comp B)
    let b := fun x => Bd (r x)
    ContDiffAt ℝ 2 (fun x => Ad.comp ((P x).comp A) -
      (Ft x).comp ((H x).inverse.comp (F x))) z ∧
    ContDiffAt ℝ 2 (fun x => Ad (r x) - Ft x ((H x).inverse (b x))) z ∧
    ContDiffAt ℝ 2 (fun x => c x - ⟪b x,(H x).inverse (b x)⟫/2) z := by
  have a : ContDiffAt ℝ 2 (fun _ : Z => A) z := contDiffAt_const
  have ad : ContDiffAt ℝ 2 (fun _ : Z => Ad) z := contDiffAt_const
  have b : ContDiffAt ℝ 2 (fun _ : Z => B) z := contDiffAt_const
  have bd : ContDiffAt ℝ 2 (fun _ : Z => Bd) z := contDiffAt_const
  have dh := d.add (bd.clm_comp (p.clm_comp b))
  have di := (inv dh sym st).1
  have df := bd.clm_comp (p.clm_comp a)
  have dt := ad.clm_comp (p.clm_comp b)
  have db := bd.clm_apply dr
  exact ⟨(ad.clm_comp (p.clm_comp a)).sub (dt.clm_comp (di.clm_comp df)),
    (ad.clm_apply dr).sub (dt.clm_apply (di.clm_apply db)),
    dc.sub ((db.inner ℝ (di.clm_apply db)).div_const 2)⟩


omit [FiniteDimensional ℝ X] in
theorem evaluate (x : X) {P : Z → X →L[ℝ] X} {r : Z → X} {c : Z → ℝ}
    (p : ContDiffAt ℝ 2 P z) (dr : ContDiffAt ℝ 2 r z) (dc : ContDiffAt ℝ 2 c z) :
    ContDiffAt ℝ 2 (fun a => ⟪x,P a x⟫/2 + ⟪x,r a⟫ + c a) z := by
  have h : ContDiffAt ℝ 2 (fun _ : Z => x) z := contDiffAt_const
  exact (((h.inner ℝ (p.clm_apply h)).div_const 2).add (h.inner ℝ dr)).add dc

def grad (f : X → ℝ) (x : X) := (InnerProductSpace.toDual ℝ X).symm (fderiv ℝ f x)

theorem gradient {f : X → ℝ} {x : X} (h : ContDiffAt ℝ 2 f x) :
    ContDiffAt ℝ 1 (grad f) x ∧ HasFDerivAt f (innerSL ℝ (grad f x)) x := by
  have d := h.fderiv_right (m := 1) (by norm_num)
  have e : innerSL ℝ (grad f x) = fderiv ℝ f x :=
    (InnerProductSpace.toDual ℝ X).apply_symm_apply _
  rw [e]
  exact ⟨(InnerProductSpace.toDual ℝ X).symm.toContinuousLinearEquiv.toContinuousLinearMap.contDiff.contDiffAt.comp x d,(h.differentiableAt (by norm_num)).hasFDerivAt⟩
end Signaling.Smooth
