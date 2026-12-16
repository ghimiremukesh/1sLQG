import Signaling.FourMove

noncomputable section
namespace Signaling.Example.Four
open MeasureTheory Set

/-- P1 plays (x, 0, z(a), 0). Both choices may depend on the type.
Only the second P2 action, already public at move 2, enters z. -/
def respond (x : Bool → ℝ) (z : Bool → ℝ → ℝ) (m : ∀ t, Measurable (z t)) : P1 where
  Ω := Unit
  μ := Measure.dirac ()
  x t _ := x t
  y _ _ := 0
  z t s := z t s.2.2.1
  w _ _ := 0
  mx _ := measurable_const
  my _ := measurable_const
  mz t := (m t).comp (measurable_fst.comp (measurable_snd.comp measurable_snd))
  mw _ := measurable_const
  ix _ _ := memLp_const _
  iy _ _ _ := memLp_const _
  iz t _ a _ := memLp_const (z t a)
  iw _ _ _ _ _ := memLp_const _

variable (k : Bool) (q : P2) (x : Bool → ℝ) (z : Bool → ℝ → ℝ) (m : ∀ t, Measurable (z t))

theorem respond_finite (f : ∀ t, (range (z t)).Finite) (t : Bool) :
    Compatible k (respond x z m) q t := by
  have ma : Measurable (fun ω => q.a (ω,x t)) := q.ma.comp (measurable_id.prodMk measurable_const)
  have mz := (m t).comp ma
  have fz : (range (fun ω => z t (q.a (ω,x t)))).Finite :=
    (f t).subset (by rintro _ ⟨ω,rfl⟩; exact mem_range_self _)
  have mh : Measurable (fun p : q.Ω × ℝ => q.h (p.1,x t,0,p.2)) :=
    q.mh.comp (measurable_fst.prodMk (measurable_const.prodMk
      (measurable_const.prodMk measurable_snd)))
  have ih := lookup (R := fun ω w => q.h (ω,x t,0,w)) mz fz mh (q.ih (x t) 0)
  exact ⟨memLp_const (x t),memLp_const 0,(finite_lp mz fz).comp_snd _,memLp_const 0,
    q.ib.comp_snd _,(q.ia (x t)).comp_snd _,(q.id₂ (x t) 0).comp_snd _,ih.comp_snd (respond x z m).μ⟩

def realized (t : Bool) (ω : q.Ω) :=
  pay (restrictQ q ω) (sign t) (x t) (z t (q.a (ω,x t)))

theorem respond_eval (t : Bool) (h : Compatible k (respond x z m) q t) :
    Integrable (realized q x z t) q.μ ∧
    expected k (respond x z m) q t = ∫ ω, realized q x z t ω ∂q.μ := by
  have i := Compatible.integrable _ _ _ h
  have eq : (fun ω => ∫ u, cost k (respond x z m) q t (u,ω) ∂(respond x z m).μ) =
      realized q x z t := by
    funext ω
    change (∫ _ : (respond x z m).Ω, realized q x z t ω ∂(respond x z m).μ) = _
    rw [integral_const,probReal_univ,one_smul]
  exact ⟨eq ▸ i.integral_prod_right,(integral_prod_symm _ i).trans (congrArg (integral q.μ) eq)⟩

def signed (f : ℝ → ℝ) (t : Bool) (a : ℝ) := if t then f a else -(f a)

theorem signed_meas {f : ℝ → ℝ} (mf : Measurable f) (t : Bool) : Measurable (signed f t) := by
  cases t
  · exact mf.neg
  · exact mf

theorem signed_fin {f : ℝ → ℝ} (hf : (range f).Finite) (t : Bool) :
    (range (signed f t)).Finite := by
  cases t
  · apply (hf.image (fun a => -a)).subset
    rintro _ ⟨a,rfl⟩
    exact ⟨_,mem_range_self a,rfl⟩
  · exact hf

theorem threshold_meas : Measurable threshold :=
  Measurable.ite (measurableSet_le (show Measurable (fun a : ℝ => |a|) from
    continuous_abs.measurable) measurable_const) measurable_const measurable_id

def pool := respond (fun _ => 0) (signed threshold) (signed_meas threshold_meas)

theorem respond_pair (c : ∀ t, Compatible k (respond x z m) q t) :
    let f := fun ω => (realized q x z true ω + realized q x z false ω)/2
    Integrable f q.μ ∧ game k (respond x z m) q (∫ ω, f ω ∂q.μ) := by
  obtain ⟨ip,ep⟩ := respond_eval k q x z m true (c true)
  obtain ⟨im,em⟩ := respond_eval k q x z m false (c false)
  refine ⟨(ip.add im).div_const _,c,?_⟩
  dsimp only
  rw [integral_div,integral_add ip im,ep,em]

theorem truncated (δ : ℝ) (hd : 0 < δ) (M : ℕ) :
    ∃ p, game k p q (∫ ω, vsMenu δ M ((cols q).r ω) ∂(cols q).μ) := by
  obtain ⟨me,fi⟩ := menu_spec hd M
  exact ⟨_,(respond_pair k q (fun _ => 0) (signed (menu δ M)) (signed_meas me)
    (respond_finite k q _ _ _ (signed_fin fi))).2⟩

theorem onPool {j : ℝ} (h : game k pool q j) :
    Integrable (fun ω => thresholdCost ((cols q).r ω)) (cols q).μ ∧ j = (cols q).cost := by
  have a := respond_pair k q (fun _ => 0) (signed threshold) (signed_meas threshold_meas) h.1
  exact ⟨a.1,h.2.trans a.2.2.symm⟩

/-- The special case of a deterministic policy allows for an unused
random seed. It even suffices for the tested prefixes to be deterministic. -/
def Deterministic : Prop :=
  ∃ r : Reply, ∀ a b, ∀ᵐ ω ∂q.μ, q.b ω = r.b ∧ q.a (ω,a) = r.a a ∧
    q.d (ω,a,0) = r.d a ∧ q.h (ω,a,0,b) = r.h a b

theorem deterministic_ceiling (h : Deterministic q) :
    ∃ p j, game k p q j ∧ j ≤ -211/400 := by
  obtain ⟨r,hr⟩ := h
  obtain ⟨xp,zp,xm,zm,le⟩ := deterministic_gap r
  let u := fun t : Bool => if t then xp else xm
  let v := fun t : Bool => if t then zp else zm
  let a := respond u (fun t _ => v t) (fun _ => measurable_const)
  have c : ∀ t, Compatible k a q t :=
    respond_finite k q u _ _ (fun t => finite_range_const)
  have ev (t) : expected k a q t = pay r (sign t) (u t) (v t) := by
    refine (respond_eval k q u _ _ t (c t)).2.trans ?_
    have ae : (realized q u (fun t _ => v t) t) =ᵐ[q.μ]
        (fun _ => pay r (sign t) (u t) (v t)) := by
      filter_upwards [hr (u t) (v t)] with ω hω
      simp only [realized,pay,restrictQ,hω.1,hω.2.1,hω.2.2.1,hω.2.2.2]
    rw [integral_congr_ae ae,integral_const,probReal_univ,one_smul]
  refine ⟨a,_,⟨c,rfl⟩,?_⟩
  rw [ev,ev]
  exact le
end Signaling.Example.Four
