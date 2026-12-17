import Signaling.Dual
import Signaling.Penalty
import Signaling.Response

noncomputable section
namespace Signaling.Binary
open scoped RealInnerProductSpace
open Set
variable {X U V : Type} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup U] [InnerProductSpace ℝ U] [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [FiniteDimensional ℝ X] [FiniteDimensional ℝ U]
    [FiniteDimensional ℝ V]

/-- Restriction to the public mean coordinate. -/
def line (q : Quad X) (e x : X) : Poly :=
  ⟨q.val x,⟪e,q.P x + q.r⟫,⟪e,q.P e⟫⟩

omit [FiniteDimensional ℝ X] in
theorem line_val (q : Quad X) (e x : X) (m : ℝ) :
    (line q e x).val m = q.val (x + m • e) := by
  simp only [line,Poly.val,Quad.val,cost,map_add,map_smul,inner_add_left,inner_add_right,
    real_inner_smul_left,real_inner_smul_right,q.sym x e]
  ring

def convexify (q : Quad X) (e : X) : Quad X :=
  let a := min ⟪e,q.P e⟫ 0
  let T := (innerSL ℝ e).toLinearMap.smulRight e
  ⟨q.P - a • T,q.r,q.c+a/2,by
    intro x y
    simp only [T,LinearMap.sub_apply,LinearMap.smul_apply,LinearMap.smulRight_apply,
      ContinuousLinearMap.coe_coe,innerSL_apply_apply,inner_sub_right,real_inner_smul_right,
      q.sym x y,real_inner_comm x e,real_inner_comm y e]
    ring⟩

omit [FiniteDimensional ℝ X] in
theorem convexify_val (q : Quad X) {e x : X} (he : ⟪e,e⟫ = 1) (hx : ⟪e,x⟫ = 0) (m : ℝ) :
    (convexify q e).val (x+m • e) = (line q e x).env.val m := by
  simp only [convexify,line,Poly.env,Poly.val,Quad.val,cost,LinearMap.sub_apply,
    LinearMap.smul_apply,LinearMap.smulRight_apply,ContinuousLinearMap.coe_coe,
    innerSL_apply_apply,map_add,map_smul,inner_add_left,inner_add_right,inner_sub_right,
    real_inner_smul_left,real_inner_smul_right,q.sym x e,he,hx,show ⟪x,e⟫ = 0 by rw [real_inner_comm,hx]]
  rcases le_total ⟪e,q.P e⟫ 0 with a | a
  · rw [min_eq_left a,max_eq_right a]; ring
  · rw [min_eq_right a,max_eq_left a]; ring

def Poly.bump (q : Poly) (b : ℝ) : Poly := ⟨b+q.a,q.b,q.h⟩

theorem bump_val (q : Poly) (b m : ℝ) : (q.bump b).val m = b + q.val m := by
  unfold Poly.bump Poly.val; ring

theorem bump_env (q : Poly) (b m : ℝ) : (q.bump b).env.val m = b + q.env.val m := by
  unfold Poly.bump Poly.env Poly.val; ring

/-- In augmented coordinates the first transition records the announcement,
and the second advances the state under the informed control. Both carry
the scalar mean coordinate unchanged. -/
structure Lift (X W : Type) [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] (e : X) extends Stage X W where
  keep : A e = e
  disjoint : ∀ x, ⟪e,x⟫ = 0 → ∀ w, ⟪e,A x + B w⟫ = 0

variable {e : X} (u : Lift X U e) (v : Lift X V e)
def Lift.go {W : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (g : Lift X W e) (x : X) (w : W) := g.A x + g.B w

def Lift.run {W : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (g : Lift X W e) (w : W) := ⟪w,g.D w⟫/2

omit [FiniteDimensional ℝ X] in
theorem commute {W : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (g : Lift X W e) (q : Quad X) (x : X) (w : W) (m : ℝ) :
    g.toStage.stageCost q (x + m • e) w =
      g.run w + (line q e (g.go x w)).val m := by
  rw [line_val]
  simp only [Stage.stageCost,map_add,map_smul,g.keep,Lift.go,Lift.run]
  rw [add_right_comm (g.A x)]

variable (q : Quad X)
    (pos : Strict (minPlayer U) (u.toStage.H q))
    (neg : Strict (maxPlayer V) (v.toStage.H (convexify (u.toStage.reduce q pos) e)))

omit [FiniteDimensional ℝ V] in
theorem min_step (x : X) (m : ℝ) (b : V) :
    IsLeast (range fun a => v.run b + u.run a +
      (line q e (u.go (v.go x b) a)).val m)
      (((line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)).val m) := by
  let y := v.go x b + m • e
  let z := -(solver (u.toStage.symH q) pos (u.toStage.F q y + u.toStage.h q))
  obtain ⟨⟨h,_⟩,eq⟩ := u.toStage.edge q pos y
  rw [bump_val,line_val,← eq]
  have one (a) : v.run b + u.run a + (line q e (u.go (v.go x b) a)).val m =
      v.run b + u.toStage.stageCost q y a := by rw [add_assoc,commute]
  refine ⟨⟨z,one z⟩,?_⟩
  rintro _ ⟨a,rfl⟩
  have st := h.1 (a-z) (by exact Submodule.mem_top)
  change _ ≤ u.toStage.stageCost q y (z+(a-z)) at st
  rw [add_sub_cancel] at st
  exact (add_le_add_right st _).trans_eq (one a).symm

theorem max_step (he : ⟪e,e⟫ = 1) (x : X) (hx : ⟪e,x⟫ = 0) (m : ℝ) :
    IsGreatest (range fun b =>
      ((line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)).env.val m)
      ((line (v.toStage.reduce (convexify (u.toStage.reduce q pos) e) neg) e x).val m) := by
  let c := convexify (u.toStage.reduce q pos) e
  let y := x + m • e
  let z := -(solver (v.toStage.symH c) neg (v.toStage.F c y + v.toStage.h c))
  obtain ⟨⟨h,_⟩,eq⟩ := v.toStage.edge c neg y
  rw [line_val,← eq]
  have one (b) : ((line (u.toStage.reduce q pos) e (v.go x b)).bump (v.run b)).env.val m =
      v.toStage.stageCost c y b := by
    rw [bump_env,commute,line_val]
    exact congrArg (v.run b + ·) (convexify_val _ he (v.disjoint _ hx b) m).symm
  refine ⟨⟨z,one z⟩,?_⟩
  rintro _ ⟨b,rfl⟩
  have st := h.2 (b-z) (by exact Submodule.mem_top)
  change v.toStage.stageCost c y (z+(b-z)) ≤ _ at st
  rw [add_sub_cancel] at st
  exact (one b).le.trans st

omit [FiniteDimensional ℝ X] in
theorem terminal (x : X) (h : ⟪e,q.P e⟫ = 0) :
    Rec (P := Unit) (Q := Unit) (fun _ _ => q.val (x+(-1:ℝ) • e))
      (fun _ _ => q.val (x+(1:ℝ) • e)) (line q e x) := by
  rw [← line_val,← line_val]
  let l := (line q e x).val (-1)
  let r := (line q e x).val 1
  have a : line q e x = ⟨(l+r)/2,(r-l)/2,0⟩ := by
    simp only [l,r,Poly.val,line,h]
    congr 1 <;> ring
  have r0 := Rec.leaf l r
  rw [← a] at r0
  exact r0

theorem lq_step {P Q : Type} (he : ⟪e,e⟫ = 1) (x : X) (hx : ⟪e,x⟫ = 0)
    (J K : U → V → P → Q → ℝ)
    (sub : ∀ a b, Rec (J a b) (K a b) (line q e (u.go (v.go x b) a))) :
    Rec (extend (fun a b => v.run b + u.run a) J)
      (extend (fun a b => v.run b + u.run a) K)
      (line (v.toStage.reduce (convexify (u.toStage.reduce q pos) e) neg) e x) :=
  Rec.step _ J K _ _ _ sub (fun b m => min_step u v q pos x m b)
    (max_step u v q pos neg he x hx)
end Signaling.Binary
