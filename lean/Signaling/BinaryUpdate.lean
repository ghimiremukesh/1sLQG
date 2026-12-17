import Signaling.Splitting

noncomputable section
namespace Signaling.Splitting
open scoped RealInnerProductSpace
variable {W X : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] {s : Players W}

/-- Two values with a shared state Hessian. e denotes the scalar excess. -/
def blend (q r : Quad X) (p e : ℝ) : Quad X :=
  ⟨q.P,p • q.r + (1-p) • r.r,p*q.c+(1-p)*r.c+e,q.sym⟩

omit [FiniteDimensional ℝ X] in
theorem blend_val (q r : Quad X) (h : q.P = r.P) (p e : ℝ) (x : X) :
    (blend q r p e).val x = p*q.val x+(1-p)*r.val x+e := by
  simp only [blend,Quad.val,cost,h,inner_add_right,real_inner_smul_right]
  ring

variable (g : Stage X W) (q r : Quad X)
    (st : Strict s (g.H q)) (st' : Strict s (g.H r))

def increment (st : Strict s (g.H q)) :=
  ⟪g.h q-g.h r,solver (g.symH q) st (g.h q-g.h r)⟫/2

theorem sameP (eq : q.P = r.P) :
    (g.reduce q st).P = (g.reduce r st').P := by
  cases q; cases r; simp only at eq; subst_vars; rfl

theorem update_blend (eq : q.P = r.P) (p e : ℝ) :
    g.reduce (blend q r p e) st =
    blend (g.reduce q st) (g.reduce r st') p (e + var p * increment g q r st) := by
  have lin (q r : Quad X) (L : W →ₗ[ℝ] W) (T : X →ₗ[ℝ] W) :
      (LinearMap.adjoint g.A) (p • q.r + (1-p) • r.r) -
        LinearMap.adjoint T (L (p • g.h q + (1-p) • g.h r)) =
      p • (LinearMap.adjoint g.A q.r - LinearMap.adjoint T (L (g.h q))) +
      (1-p) • (LinearMap.adjoint g.A r.r - LinearMap.adjoint T (L (g.h r))) := by
    simp only [map_add,map_smul]
    module
  have constant (q r : Quad X) (L : W →ₗ[ℝ] W) :
      p*q.c+(1-p)*r.c+e - ⟪p • g.h q + (1-p) • g.h r,L (p • g.h q + (1-p) • g.h r)⟫/2 =
      p*(q.c-⟪g.h q,L (g.h q)⟫/2)+(1-p)*(r.c-⟪g.h r,L (g.h r)⟫/2) +
        (e + var p * (⟪g.h q-g.h r,L (g.h q-g.h r)⟫/2)) := by
    unfold var
    linarith [dispersion L p (g.h q) (g.h r)]
  have l := lin q r (solver (g.symH q) st).toLinearMap (g.F q)
  have c := constant q r (solver (g.symH q) st).toLinearMap
  cases q; cases r; simp only at eq; subst_vars
  simp only [blend,Stage.reduce,Stage.h,Stage.F,map_add,map_smul,increment] at l c ⊢
  congr 1

omit [FiniteDimensional ℝ X] in
theorem branch_blend {p : ℝ} (a : Split p) (e f : ℝ) :
    blend (blend q r a.b e) (blend q r a.c f) a.mass 0 =
      blend q r p (a.mass*e+(1-a.mass)*f) := by
  obtain ⟨m,b,c,hm,hb,hc,h⟩ := a
  simp only [blend]
  congr 1
  · rw [← h]; module
  · rw [← h]; ring
end Signaling.Splitting
