import Signaling.Orders

/-! The four-move counterexample, with arbitrary independent private seeds.
A plan can reconstruct its own controls from the seed, its information and
the opponent's observed prefixes. The plant has no other source of noise.
The final argument of each informed decision is the current P2 action in
lower play, and a constant in simultaneous play. -/
noncomputable section
namespace Signaling.Example.Four
open MeasureTheory

def seen (lower : Bool) (v : ℝ) : ℝ := if lower then v else 0

theorem seen_meas (lower : Bool) : Measurable (seen lower) := by
  cases lower
  · exact measurable_const
  · exact measurable_id

def sign (t : Bool) : ℝ := if t then 1 else -1

structure P1 where
  Ω : Type
  [m : MeasurableSpace Ω]
  μ : Measure Ω
  [probability : IsProbabilityMeasure μ]
  x : Bool → Ω × ℝ → ℝ
  y : Bool → Ω × ℝ × ℝ → ℝ
  z : Bool → Ω × ℝ × ℝ × ℝ → ℝ
  w : Bool → Ω × ℝ × ℝ × ℝ × ℝ → ℝ
  mx : ∀ t, Measurable (x t)
  my : ∀ t, Measurable (y t)
  mz : ∀ t, Measurable (z t)
  mw : ∀ t, Measurable (w t)
  ix : ∀ t b, MemLp (fun ω => x t (ω,b)) 2 μ
  iy : ∀ t b a, MemLp (fun ω => y t (ω,b,a)) 2 μ
  iz : ∀ t b a d, MemLp (fun ω => z t (ω,b,a,d)) 2 μ
  iw : ∀ t b a d h, MemLp (fun ω => w t (ω,b,a,d,h)) 2 μ

structure P2 where
  Ω : Type
  [m : MeasurableSpace Ω]
  μ : Measure Ω
  [probability : IsProbabilityMeasure μ]
  b : Ω → ℝ
  a : Ω × ℝ → ℝ
  d : Ω × ℝ × ℝ → ℝ
  h : Ω × ℝ × ℝ × ℝ → ℝ
  mb : Measurable b
  ma : Measurable a
  md : Measurable d
  mh : Measurable h
  ib : MemLp b 2 μ
  ia : ∀ x, MemLp (fun ω => a (ω,x)) 2 μ
  id₂ : ∀ x y, MemLp (fun ω => d (ω,x,y)) 2 μ
  ih : ∀ x y z, MemLp (fun ω => h (ω,x,y,z)) 2 μ

attribute [instance] P1.m P1.probability P2.m P2.probability

structure Trace where
  x : ℝ
  y : ℝ
  z : ℝ
  w : ℝ
  b : ℝ
  a : ℝ
  d : ℝ
  h : ℝ

variable (k : Bool) (p : P1) (q : P2)

def play (t : Bool) (s : p.Ω × q.Ω) : Trace :=
  let b := q.b s.2
  let x := p.x t (s.1,seen k b)
  let a := q.a (s.2,x)
  let y := p.y t (s.1,b,seen k a)
  let d := q.d (s.2,x,y)
  let z := p.z t (s.1,b,a,seen k d)
  let h := q.h (s.2,x,y,z)
  let w := p.w t (s.1,b,a,d,seen k h)
  ⟨x,y,z,w,b,a,d,h⟩

def cost (t : Bool) (s : p.Ω × q.Ω) : ℝ :=
  let r := play k p q t s
  J (sign t) r.x r.y r.z r.w r.b r.a r.d r.h

structure Compatible (t : Bool) : Prop where
  x : MemLp (fun s => (play k p q t s).x) 2 (p.μ.prod q.μ)
  y : MemLp (fun s => (play k p q t s).y) 2 (p.μ.prod q.μ)
  z : MemLp (fun s => (play k p q t s).z) 2 (p.μ.prod q.μ)
  w : MemLp (fun s => (play k p q t s).w) 2 (p.μ.prod q.μ)
  b : MemLp (fun s => (play k p q t s).b) 2 (p.μ.prod q.μ)
  a : MemLp (fun s => (play k p q t s).a) 2 (p.μ.prod q.μ)
  d : MemLp (fun s => (play k p q t s).d) 2 (p.μ.prod q.μ)
  h : MemLp (fun s => (play k p q t s).h) 2 (p.μ.prod q.μ)

theorem Compatible.integrable {t : Bool} (c : Compatible k p q t) :
    Integrable (cost k p q t) (p.μ.prod q.μ) :=
  payoff_int c.x c.y c.z c.w c.b c.a c.d c.h

def expected (t : Bool) := ∫ s, cost k p q t s ∂p.μ.prod q.μ

def game (j : ℝ) : Prop :=
  (∀ t, Compatible k p q t) ∧ j = (expected k p q true + expected k p q false)/2

def restrictP (t : Bool) (ω : p.Ω) : Input :=
  ⟨p.x t (ω,seen k 0),fun a => p.y t (ω,0,seen k a),fun a => p.z t (ω,0,a,seen k 0),
    fun a h => p.w t (ω,0,a,0,seen k h)⟩

def restrictQ (ω : q.Ω) : Reply :=
  ⟨q.b ω,fun x => q.a (ω,x),fun x => q.d (ω,x,0),fun x z => q.h (ω,x,0,z)⟩

theorem testsP (t : Bool) : P1Tests (restrictP k p t) p.μ := by
  refine ⟨(p.mx t).comp (measurable_id.prodMk measurable_const),p.ix t _,
    fun a => p.iy t _ _ ,?_,fun a => p.iz t _ _ _,?_,fun a b => p.iw t _ _ _ _⟩
  · intro a
    exact (p.mz t).comp (measurable_id.prodMk measurable_const)
  · intro a
    exact (p.mw t).comp (measurable_fst.prodMk (measurable_const.prodMk
      (measurable_const.prodMk (measurable_const.prodMk ((seen_meas k).comp measurable_snd)))))

theorem testsQ : P2Tests (restrictQ q) q.μ :=
  ⟨q.ib,q.ma.comp (measurable_id.prodMk measurable_const),q.ia _,q.id₂ _ _,
   q.mh.comp (measurable_fst.prodMk (measurable_const.prodMk
     (measurable_const.prodMk measurable_snd))),fun z => q.ih 0 0 z⟩

def rows : RowLaw := ⟨p.Ω,p.μ,restrictP k p true,restrictP k p false,
  testsP k p true,testsP k p false⟩

def cols : ColLaw := ⟨q.Ω,q.μ,restrictQ q,testsQ q⟩

end Signaling.Example.Four
