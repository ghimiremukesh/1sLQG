import Signaling.Comparison

noncomputable section
namespace Signaling
open scoped RealInnerProductSpace
variable {W X I : Type} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X] [FiniteDimensional ℝ W]
    [FiniteDimensional ℝ X] [Fintype I] {s : Players W}

structure Row (I : Type) [Fintype I] where
  p : I → ℝ
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

structure Between (g l h : Stage X W) : Prop where
  al : l.A = g.A
  ah : g.A = h.A
  bl : l.B = g.B
  bh : g.B = h.B
  low : Below l.D g.D
  high : Below g.D h.D

/-- The two extremal diagonal tests suffice even before either
comparison recursion has been solved. -/
theorem pivot {l h : Stage X W} {a b : Quad X} {γ : ℝ}
    (ord : Between l l h) (le : Below a.P b.P)
    (u : ∀ x ∈ s.U, γ * ‖x‖^2 ≤ ⟪x,l.H a x⟫)
    (v : ∀ x ∈ s.V, ⟪x,h.H b x⟫ ≤ -(γ * ‖x‖^2)) :
    Margin s (l.H a) γ ∧ Margin s (h.H b) γ := by
  have cmp := (compare_step (s := s) ord.ah ord.bh ord.high le).1
  exact ⟨⟨u,fun x hx => (cmp x).trans (v x hx)⟩,
    ⟨fun x hx => (u x hx).trans (cmp x),v⟩⟩

/-- Indices count the number of moves remaining. -/
structure Tower (s : Players W) (l h : Stage X W) (n : ℕ) where
  a : ℕ → Quad X
  b : ℕ → Quad X
  γ : ℕ → ℝ
  pos : ∀ k < n, 0 < γ k
  low : ∀ k, k < n → Margin s (l.H (a k)) (γ k)
  high : ∀ k, k < n → Margin s (h.H (b k)) (γ k)
  left : ∀ k (hk : k < n), (a (k+1)).P =
    (l.reduce (a k) ((low k hk).strict (pos k hk))).P
  right : ∀ k (hk : k < n), (b (k+1)).P =
    (h.reduce (b k) ((high k hk).strict (pos k hk))).P

variable {l h : Stage X W} {n : ℕ} (t : Tower s l h n)

inductive Tree (I : Type) [Fintype I] (l h : Stage X W) (a b : Quad X) : ℕ → Type
  | leaf (p : Row I) (q : I → Quad X)
      (lo : ∀ i, Below a.P (q i).P) (hi : ∀ i, Below (q i).P b.P) : Tree I l h a b 0
  | node {k} (p : Row I) (g : I → Stage X W) (ord : ∀ i, Between (g i) l h)
      (child : I → Tree I l h a b k) : Tree I l h a b (k+1)

inductive Solved : {k : ℕ} → Tree I l h (t.a 0) (t.b 0) k → Quad X → Prop
  | leaf (p q lo hi) : Solved (.leaf p q lo hi) (average p.p q)
  | node {k} (p : Row I) (g ord child) (q : I → Quad X)
      (sub : ∀ i, Solved (k := k) (child i) (q i))
      (lo : ∀ i, Below (l.H (t.a k)) ((g i).H (q i)))
      (hi : ∀ i, Below ((g i).H (q i)) (h.H (t.b k)))
      (st : ∀ i, Strict s ((g i).H (q i)))
      (inv : ∀ i x, ‖solver ((g i).symH (q i)) (st i) x‖ ≤ ‖x‖ / t.γ k) :
      Solved (.node p g ord child) (average p.p fun i => (g i).reduce (q i) (st i))

theorem uniform {k : ℕ} (hk : k ≤ n) (tree : Tree I l h (t.a 0) (t.b 0) k) :
    ∃ q, Solved t tree q ∧ Below (t.a k).P q.P ∧ Below q.P (t.b k).P := by
  induction tree with
  | leaf p q lo hi =>
    exact ⟨_,.leaf p q lo hi,below_average p.p p.nonneg p.total lo hi⟩
  | @node k p g ord child ih =>
    have kn : k < n := hk
    choose q sub L H using fun i => ih i (Nat.le_of_lt kn)
    have lc i := compare_step (s := s) (ord i).al (ord i).bl (ord i).low (L i)
    have hc i := compare_step (s := s) (ord i).ah (ord i).bh (ord i).high (H i)
    have m (i : I) : Margin s ((g i).H (q i)) (t.γ k) :=
      ⟨fun x hx => ((t.low k kn).pos x hx).trans ((lc i).1 x),
       fun x hx => ((hc i).1 x).trans ((t.high k kn).neg x hx)⟩
    let st i := (m i).strict (t.pos k kn)
    refine ⟨_,.node p g ord child q sub (fun i => (lc i).1) (fun i => (hc i).1) st
      (fun i => inverse_bound (m i) _ (t.pos k kn)),?_⟩
    rw [t.left k kn,t.right k kn]
    exact below_average p.p p.nonneg p.total (fun i => (lc i).2 _ _) (fun i => (hc i).2 _ _)

/-- Construct the full tower using only the two diagonal tests.
The equations for the next matrices are required only after the
corresponding pivot has been proved invertible. -/
theorem build_tower (a b : ℕ → Quad X) (γ : ℕ → ℝ)
    (sameA : l.A = h.A) (sameB : l.B = h.B) (stages : Below l.D h.D)
    (terminal : Below (a 0).P (b 0).P)
    (pos : ∀ k < n, 0 < γ k)
    (u : ∀ k < n, ∀ x ∈ s.U, γ k * ‖x‖^2 ≤ ⟪x,l.H (a k) x⟫)
    (v : ∀ k < n, ∀ x ∈ s.V, ⟪x,h.H (b k) x⟫ ≤ -(γ k * ‖x‖^2))
    (left : ∀ k < n, ∀ st : Strict s (l.H (a k)),
      (a (k+1)).P = (l.reduce (a k) st).P)
    (right : ∀ k < n, ∀ st : Strict s (h.H (b k)),
      (b (k+1)).P = (h.reduce (b k) st).P) :
    ∃ T : Tower s l h n, T.a = a ∧ T.b = b ∧ T.γ = γ := by
  have ord : Between l l h := ⟨rfl,sameA,rfl,sameB,fun _ => le_rfl,stages⟩
  have le (k : ℕ) (hk : k ≤ n) : Below (a k).P (b k).P := by
    induction k with
    | zero => exact terminal
    | succ k ih =>
      have kn : k < n := hk
      have le := ih kn.le
      obtain ⟨hl,hh⟩ := pivot ord le (u k kn) (v k kn)
      rw [left k kn (hl.strict (pos k kn)),right k kn (hh.strict (pos k kn))]
      exact (compare_step (s := s) sameA sameB stages le).2 _ _
  have m (k : ℕ) (hk : k < n) := pivot ord (le k hk.le) (u k hk) (v k hk)
  exact ⟨⟨a,b,γ,pos,fun k hk => (m k hk).1,fun k hk => (m k hk).2,
    fun k hk => left k hk _,fun k hk => right k hk _⟩,rfl,rfl,rfl⟩
end Signaling
