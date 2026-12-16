import Signaling.Uniform
import Signaling.Security

noncomputable section
namespace Signaling
open scoped RealInnerProductSpace
variable {W X A B : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] [NormedAddCommGroup A] [NormedSpace ℝ A]
    [NormedAddCommGroup B] [NormedSpace ℝ B] {s : Players W} {n : ℕ}

/-- The first embedding is the feedback player. The second is the free
variation. Exchanging players lets us use the same recursion twice. -/
structure Channels (A B W : Type) [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup A] [NormedSpace ℝ A] [NormedAddCommGroup B] [NormedSpace ℝ B] where
  e : A →ₗ[ℝ] W
  j : B →ₗ[ℝ] W
  read : W →ₗ[ℝ] A
  inj : Function.Injective j
  residual : ∀ z b, e (read z) + j b - z ∈ LinearMap.range j

variable (g : Stage X W) (c : Channels A B W) (K : Fin n → X →ₗ[ℝ] W)

/-- The state at time k depends linearly on earlier disturbances only. -/
def state : ℕ → Seq n B →ₗ[ℝ] X
  | 0 => 0
  | k+1 => if h : k < n then
      let i : Fin n := ⟨k,h⟩
      g.A.comp (state k) + g.B.comp
        (c.e.comp (c.read.comp ((K i).comp (state k))) + c.j.comp (LinearMap.proj i))
    else 0

def correction : Seq n B →ₗ[ℝ] Seq n A :=
  LinearMap.pi fun i => c.read.comp ((K i).comp (state g c K i.val))

omit [FiniteDimensional ℝ W] [FiniteDimensional ℝ X] in
theorem step_state (v : Seq n B) (i : Fin n) :
    state g c K (i.val+1) v = g.A (state g c K i.val v) +
      g.B (c.e (correction g c K v i) + c.j (v i)) := by
  rw [state,dite_eq_left i.isLt]; rfl

omit [FiniteDimensional ℝ W] [FiniteDimensional ℝ X] in
theorem causal_correction : Causal (correction g c K) := by
  intro x y i h
  have eq (k : ℕ) (hk : k ≤ i.val) : state g c K k x = state g c K k y := by
    induction k with
    | zero => simp [state]
    | succ k ih =>
      let j : Fin n := ⟨k,by omega⟩
      rw [state,dite_eq_left j.isLt]
      simp only [LinearMap.add_apply,LinearMap.comp_apply,LinearMap.proj_apply,
        ih (by omega),h ⟨k,j.isLt⟩ hk]
  change c.read (K i (state g c K i.val x)) = c.read (K i (state g c K i.val y))
  rw [eq _ le_rfl]

/-- The homogeneous one-step completion, with no factors of one half. -/
theorem stage_balance (q : Quad X) (hs : Strict s (g.H q)) (x z : W)
    (y : X) (hx : x = -(solver (g.symH q) hs (g.F q y))) :
    ⟪z,g.D z⟫ + ⟪g.A y+g.B z,q.P (g.A y+g.B z)⟫ =
      ⟪y,(g.reduce q hs).P y⟫ + ⟪z-x,g.H q (z-x)⟫ := by
  have e : g.H q x = -(g.F q y + g.h (bare q)) := by simp [hx,Stage.h,bare]
  have eq := completion (g.symH q) _ ((bare q).val (g.A y)) x e (z-x)
  rw [show x + (z-x) = z by abel] at eq
  have step (w : W) : cost (g.H q) (g.F q y + g.h (bare q)) ((bare q).val (g.A y)) w =
      g.stageCost (bare q) y w := by rw [g.expand]; rfl
  rw [step,step] at eq
  obtain ⟨w,hw,ev⟩ := homogeneous g q hs y
  have ew := (g.edge (bare q) hs y).1.2 w hw
  have ex : w = x := by
    rw [ew,hx]
    simp [Stage.h,bare]
    rfl
  rw [← ex,ev] at eq
  rw [← ex]
  simp only [Stage.stageCost,Quad.val,bare,cost,inner_zero_right,add_zero] at eq
  linarith

def gain (q : Quad X) (hs : Strict s (g.H q)) : X →ₗ[ℝ] W :=
  -((solver (g.symH q) hs).toLinearMap.comp (g.F q))

omit [FiniteDimensional ℝ W] [FiniteDimensional ℝ X] in
/-- Equality of all residuals to zero forces the entire variation to vanish. -/
theorem residual_injective (v : Seq n B)
    (h : ∀ i, c.e (correction g c K v i) + c.j (v i) - K i (state g c K i.val v) = 0) :
    v = 0 := by
  have hz (k : ℕ) (hk : k ≤ n) : state g c K k v = 0 := by
    induction k with
    | zero => simp [state]
    | succ k ih =>
      let i : Fin n := ⟨k,hk⟩
      have step := step_state g c K v i
      rw [sub_eq_zero.mp (h i),show state g c K i.val v = 0 from ih (by omega)] at step
      simpa using step
  funext i
  apply c.inj
  have hv := h i
  have he : correction g c K v i = 0 := by
    change c.read (K i (state g c K i.val v)) = 0
    simp [hz i.val i.isLt.le]
  simpa [he,hz i.val i.isLt.le] using hv

/-- Full-horizon second variation in actual dynamics. -/
def variation (Q : X →ₗ[ℝ] X) (D : W →ₗ[ℝ] W) (z : Seq n W) (x : ℕ → X) :=
  (∑ i, ⟪z i,D (z i)⟫) + ⟪x n,Q (x n)⟫

def joint (u : Seq n A) (v : Seq n B) : Seq n W := fun i => c.e (u i) + c.j (v i)

omit [FiniteDimensional ℝ W] [FiniteDimensional ℝ X] in
theorem variation_mono {Q Q' : X →ₗ[ℝ] X} {D D' : W →ₗ[ℝ] W}
    (hq : Below Q Q') (hd : Below D D') (z : Seq n W) (x : ℕ → X) :
    variation Q D z x ≤ variation Q' D' z x :=
  add_le_add (Finset.sum_le_sum fun _ _ => hd _) (hq _)

/-- Positive sign for free P1 deviations, negative for free P2 deviations.
The controls have arbitrary dimensions. -/
theorem strict_variation (P : ℕ → Quad X)
    (st : ∀ i : Fin n, Strict s (g.H (P (i.val+1))))
    (recursion : ∀ i : Fin n, (P i.val).P = (g.reduce (P (i.val+1)) (st i)).P)
    (r : ℝ)
    (sign : ∀ i : Fin n, ∀ w ∈ LinearMap.range c.j, w ≠ 0 →
      0 < r * ⟪w,g.H (P (i.val+1)) w⟫) :
    ∃ D : Seq n B →ₗ[ℝ] Seq n A, Causal D ∧
      ∀ v : Seq n B, v ≠ 0 → ∀ x : ℕ → X, x 0 = 0 →
        (∀ i : Fin n, x (i.val+1) = g.A (x i.val) + g.B (joint c (D v) v i)) →
        0 < r * variation (P n).P g.D (joint c (D v) v) x := by
  let L := fun i : Fin n => gain g (P (i.val+1)) (st i)
  let D := correction g c L
  refine ⟨D,causal_correction g c L,?_⟩
  intro v nv x init dyn
  have eq (k : ℕ) (hk : k ≤ n) : x k = state g c L k v := by
    induction k with
    | zero => simp [init,state]
    | succ k ih =>
      let i : Fin n := ⟨k,hk⟩
      exact (dyn i).trans (by rw [step_state g c L v i,show x i.val = _ from ih (by omega)]; rfl)
  let z := joint c (D v) v
  let d := fun i : Fin n => z i - L i (x i.val)
  have mem (i : Fin n) : d i ∈ LinearMap.range c.j := by
    unfold d
    rw [eq i.val i.isLt.le]
    exact c.residual (L i (state g c L i.val v)) (v i)
  have ne : ∃ i, d i ≠ 0 := by
    by_contra! h
    apply nv
    apply residual_injective g c L
    intro i
    specialize h i
    unfold d at h
    rw [eq i.val i.isLt.le] at h
    exact h
  let E := fun k => ⟪x k,(P k).P (x k)⟫
  let F := fun i : Fin n => ⟪d i,g.H (P (i.val+1)) (d i)⟫
  have each (i : Fin n) : F i = ⟪z i,g.D (z i)⟫ + (E (i.val+1) - E i.val) := by
    have a := stage_balance g (P (i.val+1)) (st i) (L i (x i.val)) (z i) (x i.val) rfl
    unfold E
    rw [recursion i,dyn i]
    change F i = _ + (⟪g.A (x i.val) + g.B (z i),(P (i.val+1)).P ((g.A (x i.val) + g.B (z i)))⟫ - _)
    unfold F d
    linarith
  have total : variation (P n).P g.D z x = ∑ i, F i := by
    have tel : (∑ i : Fin n, (E (i.val+1) - E i.val)) = E n - E 0 :=
      (Fin.sum_univ_eq_sum_range (fun k => E (k+1)-E k) n).trans (Finset.sum_range_sub E n)
    simp_rw [each]
    rw [Finset.sum_add_distrib,tel,show E 0 = 0 by simp [E,init],sub_zero]
    rfl
  rw [total,Finset.mul_sum]
  apply Finset.sum_pos'
  · intro i _
    by_cases a : d i = 0
    · simp [F,a]
    exact (sign i _ (mem i) a).le
  · obtain ⟨i,hi⟩ := ne
    exact ⟨i,Finset.mem_univ _,sign i _ (mem i) hi⟩
end Signaling
