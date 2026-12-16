import Signaling.Binary

noncomputable section
namespace Signaling.Binary
open Set

/-- One type's strategy responds to v before choosing its continuation.
P2 chooses v first and conditions its continuation on the observed u. -/
def extend {P Q U V : Type} (stage : U → V → ℝ) (J : U → V → P → Q → ℝ)
    (f : V → U × P) (g : V × (U → Q)) :=
  stage (f g.1).1 g.1 + J (f g.1).1 g.1 (f g.1).2 (g.2 (f g.1).1)

/-- Bellman equations at every history. The equations for min and max
are local control eliminations. Security over policies is the conclusion. -/
inductive Rec : {P Q : Type} → (P → Q → ℝ) → (P → Q → ℝ) → Poly → Prop
  | leaf (l r : ℝ) : Rec (P := Unit) (Q := Unit) (fun _ _ => l) (fun _ _ => r)
      ⟨(l+r)/2,(r-l)/2,0⟩
  | step {P Q U V : Type} (stage : U → V → ℝ)
      (J K : U → V → P → Q → ℝ) (N : U → V → Poly) (H : V → Poly) (L : Poly)
      (sub : ∀ u v, Rec (J u v) (K u v) (N u v))
      (low : ∀ v m, IsLeast (range (fun u => stage u v + (N u v).val m)) ((H v).val m))
      (high : ∀ m, IsGreatest (range (fun v => (H v).env.val m)) (L.val m)) :
      Rec (extend stage J) (extend stage K) L

variable {P Q : Type} {J K : P → Q → ℝ} {L : Poly}

theorem Rec.convex (game : Rec J K L) : 0 ≤ L.h := by
  cases game with
  | leaf => exact le_rfl
  | step stage J K N H L sub low high =>
    obtain ⟨v,eq⟩ := (high 0).1
    have a : (H v).env.val (-1) ≤ L.val (-1) := (high _).2 (mem_range_self v)
    have b : (H v).env.val 1 ≤ L.val 1 := (high _).2 (mem_range_self v)
    have c : 0 ≤ (H v).env.h := le_max_right ..
    simp only [Poly.val] at a b eq
    linarith

theorem Rec.upper (game : Rec J K L) (m : ℝ) (hm : m ∈ means) :
    ∃ p r : P, ∀ g : Q, avg m (J p g) (K r g) ≤ L.val m := by
  induction game generalizing m with
  | leaf l r => exact ⟨(),(),fun _ => by unfold Poly.val avg; apply le_of_eq; ring⟩
  | @step P Q U V stage J K N H L sub low high ih =>
    have localPlay (v : V) (s : ℝ) (hs : s ∈ means) :
        ∃ u : U, ∃ p r : P, ∀ q : Q,
          avg s (stage u v + J u v p q) (stage u v + K u v r q) ≤ (H v).val s := by
      obtain ⟨u,eq⟩ := (low v s).1
      obtain ⟨p,r,a⟩ := ih u v s hs
      refine ⟨u,p,r,fun q => ?_⟩
      specialize a q
      simp only [avg] at a eq ⊢
      linarith
    have one (v : V) : ∃ p r : U × P, ∀ g : U → Q,
        avg m (stage p.1 v + J p.1 v p.2 (g p.1))
          (stage r.1 v + K r.1 v r.2 (g r.1)) ≤ (H v).env.val m := by
      rcases le_total 0 (H v).h with pos | neg
      · obtain ⟨u,p,r,b⟩ := localPlay v m hm
        rw [retained _ pos]
        exact ⟨(u,p),(u,r),fun g => b (g u)⟩
      obtain ⟨u,p,_,a⟩ := localPlay v (-1) (by norm_num [means])
      obtain ⟨w,_,r,b⟩ := localPlay v 1 (by norm_num [means])
      refine ⟨(u,p),(w,r),fun g => ?_⟩
      rw [chord _ neg]
      apply avg_le hm
      · specialize a (g u); unfold avg at a; dsimp only; linarith
      · specialize b (g w); unfold avg at b; dsimp only; linarith
    choose p r h using one
    exact ⟨p,r,fun g => (h g.1 g.2).trans ((high m).2 (mem_range_self g.1))⟩

/-- The supporting-vector invariant. The same pure announcement works
for every current response, including after earlier deviations. -/
theorem Rec.lower (game : Rec J K L) (l r : ℝ)
    (safe : ∀ m ∈ means, avg m l r ≤ L.val m) :
    ∃ g : Q, ∀ p : P, l ≤ J p g ∧ r ≤ K p g := by
  induction game generalizing l r with
  | leaf x y =>
    refine ⟨(),fun _ => ?_⟩
    have a := safe (-1) (by norm_num [means])
    have b := safe 1 (by norm_num [means])
    unfold avg Poly.val at a b
    constructor <;> linarith
  | @step P Q U V stage J K N H L sub low high ih =>
    have continuous : Continuous (fun m => avg m l r - L.val m) := by
      unfold avg Poly.val; fun_prop
    obtain ⟨m,hm,best⟩ := (isCompact_Icc (a := (-1 : ℝ)) (b := 1)).exists_isMaxOn
      ⟨0,by norm_num⟩ continuous.continuousOn
    obtain ⟨v,eq⟩ := (high m).1
    have next (u : U) (s : ℝ) (hs : s ∈ means) :
        avg s (l-stage u v) (r-stage u v) ≤ (N u v).val s := by
      have a := carry L (H v).env (le_max_right ..) l r m hm
        (fun x => (high x).2 (mem_range_self v)) eq (fun _ h => best h) s hs
      have b : (H v).env.val s ≤ stage u v + (N u v).val s :=
        (minorant _ hs).trans ((low v s).2 (mem_range_self u))
      have c := safe m hm
      unfold avg at a c ⊢
      linarith
    choose g guarantee using fun u => ih u v _ _ (next u)
    refine ⟨(v,g),fun p => ?_⟩
    obtain ⟨a,b⟩ := guarantee (p v).1 (p v).2
    simp only [extend]
    constructor <;> linarith

theorem binary_value (game : Rec J K L) (m : ℝ) (hm : m ∈ means) :
    (∃ p r : P, ∀ g : Q, avg m (J p g) (K r g) ≤ L.val m) ∧
    (∃ g : Q, ∀ p r : P, L.val m ≤ avg m (J p g) (K r g)) := by
  let z := fun s => L.val m + L.slope m*(s-m)
  have a (s) : avg s (z (-1)) (z 1) = z s := by unfold avg z; ring
  obtain ⟨g,h⟩ := game.lower (z (-1)) (z 1) (fun s _ => (a s).le.trans (support _ game.convex _ _))
  refine ⟨game.upper m hm,g,fun p r => ?_⟩
  have b := avg_le hm (h p).1 (h r).2
  simpa [a,z] using b
end Signaling.Binary
