import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Analysis.Convex.Integral

/-! Finite-horizon causal feedback with arbitrary private seeds.
A strategy is specified on complete input strings with a proof that the
output at k sees only the prefix of length k. -/
noncomputable section
namespace Signaling
open MeasureTheory

variable {n : ℕ} {A B C Ω : Type*}
abbrev Seq (n : ℕ) (A : Type*) := Fin n → A

def Past (k : ℕ) (x y : Seq n A) := ∀ i : Fin n, i.val < k → x i = y i

def Causal (f : Seq n A → Seq n B) : Prop :=
  ∀ x y i, Past i.val x y → f x i = f y i

theorem Causal.prefix {f : Seq n A → Seq n B} (hf : Causal f)
    {k : ℕ} {x y} (h : Past k x y) : Past (k+1) (f x) (f y) := by
  intro i hi
  exact hf x y i fun j hj => h j (by omega)

theorem Past.restrict {k m : ℕ} {x y : Seq n A} (h : Past k x y)
    (le : m ≤ k) : Past m x y := fun i hi => h i (hi.trans_le le)

theorem Past.all {x y : Seq n A} (h : Past n x y) : x = y :=
  funext fun i => h i i.isLt

section Loop
variable [Add A] [Zero B]

def drive (f : Seq n A → Seq n B) (D : Seq n B → Seq n A) (u : Seq n A) :
    ℕ → Seq n B
  | 0 => 0
  | k+1 => f (u + D (drive f D u k))

def closeLoop (f : Seq n A → Seq n B) (D : Seq n B → Seq n A) (u : Seq n A) :=
  drive f D u n

variable {f : Seq n A → Seq n B} {D : Seq n B → Seq n A}

theorem close_eq (hf : Causal f) (hd : Causal D) (u : Seq n A) :
    closeLoop f D u = f (u + D (closeLoop f D u)) := by
  have step (k : ℕ) : Past k (drive f D u k) (drive f D u (k+1)) := by
    induction k with
    | zero => intro i hi; omega
    | succ k ih =>
      change Past (k+1) (f (u+D (drive f D u k))) (f (u+D (drive f D u (k+1))))
      apply hf.prefix
      intro i hi
      simp only [Pi.add_apply,(hd.prefix ih) i (by omega)]
  exact (step n).all

theorem close_unique (hf : Causal f) (hd : Causal D) (u : Seq n A)
    {v : Seq n B} (hv : v = f (u+D v)) : v = closeLoop f D u := by
  have eq (k : ℕ) : Past k v (drive f D u k) := by
    induction k with
    | zero => intro i hi; omega
    | succ k ih =>
      rw [hv,drive]
      apply hf.prefix
      intro i hi
      simp only [Pi.add_apply,(hd.prefix ih) i (by omega)]
  exact (eq n).all

theorem close_causal (hf : Causal f) (hd : Causal D) : Causal (closeLoop f D) := by
  have step (k : ℕ) : Causal (drive f D · k) := by
    induction k with
    | zero => intro x y i h; rfl
    | succ k ih =>
      intro x y i h
      simp only [drive]
      apply hf
      intro j hj
      have eq := hd.prefix (ih.prefix h)
      simp only [Pi.add_apply,h j hj,eq j (by omega)]
  exact step n
end Loop

variable [MeasurableSpace A] [MeasurableSpace B] [MeasurableSpace Ω]
  [Add A] [MeasurableAdd₂ A] [Zero B]

theorem close_measurable {f : Ω → Seq n A → Seq n B} {D : Seq n B → Seq n A}
    (hf : Measurable (Function.uncurry f)) (hd : Measurable D) :
    Measurable (fun p : Seq n A × Ω => closeLoop (f p.2) D p.1) := by
  have step (k : ℕ) : Measurable (fun p : Seq n A × Ω => drive (f p.2) D p.1 k) := by
    induction k with
    | zero => exact measurable_const
    | succ k ih =>
      exact hf.comp (measurable_snd.prodMk (measurable_fst.add (hd.comp ih)))
  exact step n

section Mean
variable {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y] [CompleteSpace Y]
    {μ : Measure Ω} {R : Ω → Seq n A → Seq n Y}

omit [MeasurableSpace A] [Add A] [MeasurableAdd₂ A] in
theorem mean_causal (hr : ∀ ω, Causal (R ω)) (hi : ∀ u, Integrable (R · u) μ) :
    Causal (fun u => ∫ ω, R ω u ∂μ) := by
  intro x y i h
  let L : Seq n Y →L[ℝ] Y := ContinuousLinearMap.proj i
  change L (∫ ω, R ω x ∂μ) = L (∫ ω, R ω y ∂μ)
  rw [← L.integral_comp_comm (hi x),← L.integral_comp_comm (hi y)]
  exact integral_congr_ae (Filter.Eventually.of_forall fun ω => hr ω x y i h)
end Mean
end Signaling
