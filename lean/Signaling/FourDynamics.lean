import Signaling.FourMove

noncomputable section
namespace Signaling.Example.Four

abbrev Pair := ℝ × ℝ
abbrev State := Pair × Pair × Pair × Pair

/-- Constant linear dynamics shift the four most recent control pairs. -/
def shift : (State × Pair) →ₗ[ℝ] State where
  toFun p := (p.2,p.1.1,p.1.2.1,p.1.2.2.1)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def finalState (r : Trace) : State :=
  let s₁ := shift (0,(r.x,r.b))
  let s₂ := shift (s₁,(r.y,r.a))
  let s₃ := shift (s₂,(r.z,r.d))
  shift (s₃,(r.w,r.h))

def terminal (θ : ℝ) (s : State) : ℝ :=
  let x := s.2.2.2.1
  let a := s.2.2.1.2
  let z := s.2.1.1
  let h := s.1.2
  θ*(x+a+2*h)-2*θ*a*z+3*a^2/2-1

def objective (θ : ℝ) (r : Trace) :=
  r.x^2+r.y^2+r.z^2+r.w^2-(r.b^2+r.a^2+r.d^2+r.h^2) + terminal θ (finalState r)

theorem objective_eq (k : Bool) (p : P1) (q : P2) (t : Bool) (ω : p.Ω × q.Ω) :
    objective (sign t) (play k p q t ω) = cost k p q t ω :=
  from_running _ _ _ _ _ _ _ _ _ (by cases t <;> norm_num [sign])

/-- Strict unilateral inequalities with the attained value recorded
so that each earlier stage uses the actual continuation value. -/
def StrictAt (f : ℝ → ℝ → ℝ) (u v V : ℝ) : Prop :=
  f u v = V ∧ (∀ x, x ≠ u → V < f x v) ∧ (∀ y, y ≠ v → f u y < V)

theorem strictAt_of_squares {f : ℝ → ℝ → ℝ} {u v V c : ℝ} (hc : 0 < c)
    (eq : ∀ x y, f x y = V + (x-u)^2 - c*(y-v)^2) :
    StrictAt f u v V := by
  refine ⟨by simp [eq],?_,?_⟩
  · intro x ne
    rw [eq]
    nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr ne)]
  · intro y ne
    rw [eq]
    have := mul_pos hc (sq_pos_of_ne_zero (sub_ne_zero.mpr ne))
    nlinarith

def first (θ x b : ℝ) := x^2 + θ*x - b^2 + θ^2/2
def second (θ x b y a : ℝ) := first θ x b + y^2 - (a-θ)^2/2
def third (θ x b y a z d : ℝ) := second θ x b y a + (z-θ*a)^2 - d^2

/-- Complete-information backward induction for every history and
both private types. P1 minimizes and P2 maximizes at every step. -/
theorem strict_stages (θ : ℝ) :
    StrictAt (first θ) (-θ/2) 0 (θ^2/4) ∧
    (∀ x b, StrictAt (second θ x b) 0 θ (first θ x b)) ∧
    (∀ x b y a, StrictAt (third θ x b y a) (θ*a) 0 (second θ x b y a)) ∧
    (∀ x b y a z d, StrictAt (fun w h => J θ x y z w b a d h)
      0 θ (third θ x b y a z d)) := by
  refine ⟨strictAt_of_squares (c := 1) (by norm_num) ?_,?_,?_,?_⟩
  · intro x b
    unfold first
    ring
  · intro x b
    apply strictAt_of_squares (c := 1/2) (by norm_num)
    intro y a
    unfold second
    ring
  · intro x b y a
    apply strictAt_of_squares (c := 1) (by norm_num)
    intro z d
    unfold third
    ring
  · intro x b y a z d
    apply strictAt_of_squares (c := 1) (by norm_num)
    intro w h
    unfold J third second first
    ring

end Signaling.Example.Four
