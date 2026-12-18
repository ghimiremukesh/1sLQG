import Signaling.Response
import Signaling.Gaps
import Signaling.Uniform

noncomputable section
namespace Signaling
open Set

variable {X W Y I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [NormedAddCommGroup Y]
    [InnerProductSpace ℝ Y] [FiniteDimensional ℝ X] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ Y] [Fintype I]

/-- Only R, S and the terminal cost are private. The dynamics and the
entire time-indexed affine opponent are chosen once for all types. -/
structure PublicStep (X W Y : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [NormedAddCommGroup Y]
    [InnerProductSpace ℝ Y] where
  A : X →ₗ[ℝ] X
  B₁ : W →ₗ[ℝ] X
  B₂ : Y →ₗ[ℝ] X
  D : X →ₗ[ℝ] Y
  d : Y

structure Effort (W Y : Type) [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y] where
  R : W →ₗ[ℝ] W
  S : Y →ₗ[ℝ] Y
  symR : Sym R
  symS : Sym S

def PublicStep.against (g : PublicStep X W Y) (τ : ℝ) (e : Effort W Y) :
    AffineStep X W Y where
  A := g.A
  B := g.B₁
  C := g.B₂
  D := g.D
  d := g.d
  R := τ • e.R
  S := (-τ) • e.S
  symR := by intro u v; simp only [LinearMap.smul_apply,real_inner_smul_right,e.symR u v]
  symS := by intro u v; simp only [LinearMap.smul_apply,real_inner_smul_right,e.symS u v]

def fixedOpponent (ρ : List (PublicStep X W Y)) (τ : ℝ) (e : I → Effort W Y) (i : I) :=
  ρ.map (fun g => g.against τ (e i))

/-- Affine response in Appendix A.4. Index I may be restricted to the prior support.
A seeded informed policy has a realized control path for every type.
The optimum is already attained by one such path per type. -/
theorem shared_response (ρ : List (PublicStep X W Y)) (τ : ℝ) (e : I → Effort W Y)
    (p : Row I) (q r : I → Quad X) (x : X)
    (rec : ∀ i, Recursion (fixedOpponent ρ τ e i) (q i) (r i)) :
    (∀ i, IsLeast (outcomes (fixedOpponent ρ τ e i) (q i) x) ((r i).val x)) ∧
    IsLeast (mixedCosts p.p (fun i => outcomes (fixedOpponent ρ τ e i) (q i) x))
      (prior p.p fun i => (r i).val x) :=
  ⟨fun i => best_response (rec i) x,informed_response p.p p.nonneg _ _ _ rec x⟩

/-- Construct the two suprema/infima from the certificates, including
when some other P1 policies have unbounded ordered response sets. -/
theorem gap_from_certificates {P Q R : Type*} (pay : P → Q → ℝ) (ordered : P → R → ℝ)
    (ignore : Q → R) (agree : ∀ p q, ordered p (ignore q) = pay p q)
    (pi : P) (rho : Q) (L cap : ℝ)
    (lower : IsGLB (range (fun p => pay p rho)) L)
    (upper : ∀ r, ordered pi r ≤ cap) :
    ∃ U B, IsGLB {b | ∃ p, ∀ r, ordered p r ≤ b} U ∧ IsLUB (range (pay pi)) B ∧
      L ≤ U ∧ U ≤ cap ∧
      (pay pi rho - L) + (B - pay pi rho) ≤ cap - L ∧
      (∀ p, pay pi rho - pay p rho ≤ cap - L) ∧
      (∀ q, pay pi q - pay pi rho ≤ cap - L) := by
  let S := {b | ∃ p, ∀ r, ordered p r ≤ b}
  have lo : BddBelow S := by
    refine ⟨L,?_⟩
    rintro b ⟨p,h⟩
    exact (lower.1 ⟨p,rfl⟩).trans ((agree p rho).symm.le.trans (h _))
  have hi : BddAbove (range (pay pi)) := by
    refine ⟨cap,?_⟩
    rintro _ ⟨q,rfl⟩
    exact (agree pi q).symm.le.trans (upper _)
  have val := isGLB_csInf (show S.Nonempty from ⟨cap,pi,upper⟩) lo
  have best := isLUB_csSup (show (range (pay pi)).Nonempty from ⟨_,mem_range_self rho⟩) hi
  exact ⟨_,_,val,best,strategy_gap pay ordered ignore agree pi rho _ _ _ _ val lower upper best⟩
end Signaling
