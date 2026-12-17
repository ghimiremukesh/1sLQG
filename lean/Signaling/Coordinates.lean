import Signaling.Domains
import Signaling.Composition

noncomputable section
namespace Signaling.Smooth
open LinearMap
open scoped RealInnerProductSpace
variable {X W I : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [FiniteDimensional ℝ X] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [Fintype I] {s : Players W}

def coordinates (q : Quad X) : Coeff X := ⟨q.P.toContinuousLinearMap,q.r,q.c⟩

def matrices (g : ModelData X W I) : Data X W I :=
  ⟨g.A.toContinuousLinearMap,(adjoint g.A).toContinuousLinearMap,
    g.B.toContinuousLinearMap,(adjoint g.B).toContinuousLinearMap,
    fun i => (g.D i).toContinuousLinearMap⟩

theorem coordinates_mix (p : I → ℝ) (q : I → Quad X) :
    coordinates (Signaling.average p q) = mix p (fun i => coordinates (q i)) := by
  simp only [coordinates,Signaling.average,mix,map_sum,map_smul,smul_eq_mul]

theorem hessian (g : ModelData X W I) (p : I → ℝ) (q : Quad X) :
    (matrices g).H p (coordinates q) = ((g.stage p).H q).toContinuousLinearMap := by
  ext w
  simp only [matrices,Data.H,coordinates,ModelData.stage,Stage.H,_root_.add_apply,
    _root_.sum_apply,ContinuousLinearMap.comp_apply,_root_.smul_apply,
    LinearMap.add_apply,LinearMap.sum_apply,LinearMap.comp_apply,LinearMap.smul_apply,
    LinearMap.coe_toContinuousLinearMap']

theorem selfAdj (q : Quad X) : adjoint q.P = q.P := by
  ext x
  apply ext_inner_left ℝ
  intro y
  rw [adjoint_inner_right,real_inner_comm,q.sym]

set_option maxHeartbeats 1000000 in
theorem coordinates_reduce (g : ModelData X W I) (p : I → ℝ) (q : Quad X)
    (st : Strict s ((g.stage p).H q)) :
    coordinates ((g.stage p).reduce q st) = (matrices g).update p (coordinates q) := by
  let pivot := (solver ((g.stage p).symH q) st).symm.toContinuousLinearEquiv
  have inv : (((g.stage p).H q).toContinuousLinearMap).inverse =
      (solver ((g.stage p).symH q) st).toContinuousLinearEquiv.toContinuousLinearMap :=
    ContinuousLinearMap.inverse_equiv pivot
  have eq : adjoint ((g.stage p).F q) = adjoint g.A ∘ₗ q.P ∘ₗ g.B := by
    rw [Stage.F,adjoint_comp,adjoint_comp,adjoint_adjoint,selfAdj]
    rfl
  dsimp only [Data.update]
  rw [hessian,inv]
  simp only [coordinates,Stage.reduce,eq]
  rfl
end Signaling.Smooth
