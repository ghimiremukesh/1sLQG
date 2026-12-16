import Signaling.CoinMove

noncomputable section
namespace Signaling.Example.Four
open MeasureTheory Set

variable (k : Bool) (p : P1) (f : ℝ → ℝ) (mf : Measurable f)

theorem draw_finite (hf : (range f).Finite) (t : Bool) : Compatible k p (draw f mf) t := by
  let a := fun s : p.Ω × ℝ => coin s.2 (p.x t (s.1,seen k 0))
  have ma : Measurable a := coin_meas.comp
    (measurable_snd.prodMk ((p.mx t).comp (measurable_fst.prodMk measurable_const)))
  have fa : (range a).Finite := coin_finite _ _
  let z := fun s : p.Ω × ℝ => p.z t (s.1,0,a s,seen k 0)
  have mz : Measurable z := (p.mz t).comp
    (measurable_fst.prodMk (measurable_const.prodMk (ma.prodMk measurable_const)))
  let h := fun s => f (a s * z s)
  have mh : Measurable h := mf.comp (ma.mul mz)
  have fh : (range h).Finite := hf.subset (by rintro _ ⟨s,rfl⟩; exact mem_range_self _)
  have iy : MemLp (fun s => p.y t (s.1,0,seen k (a s))) 2 (p.μ.prod uniform) :=
    finite_compatible _ fa (fun b s => p.y t (s.1,0,seen k b))
      (fun b => (p.iy t 0 (seen k b)).comp_fst uniform) _
      ((p.my t).comp (measurable_fst.prodMk
        (measurable_const.prodMk ((seen_meas k).comp ma)))) (fun s => ⟨_,mem_range_self s,rfl⟩)
  have iz : MemLp z 2 (p.μ.prod uniform) :=
    finite_compatible _ fa (fun b s => p.z t (s.1,0,b,seen k 0))
      (fun b => (p.iz t 0 b (seen k 0)).comp_fst uniform) _ mz (fun s => ⟨_,mem_range_self s,rfl⟩)
  have iw : MemLp (fun s => p.w t (s.1,0,a s,0,seen k (h s))) 2 (p.μ.prod uniform) :=
    finite_compatible _ (fa.prod fh) (fun b s => p.w t (s.1,0,b.1,0,seen k b.2))
      (fun b => (p.iw t 0 b.1 0 (seen k b.2)).comp_fst uniform) _
      ((p.mw t).comp (measurable_fst.prodMk (measurable_const.prodMk
        (ma.prodMk (measurable_const.prodMk ((seen_meas k).comp mh))))))
      (fun s => ⟨(a s,h s),⟨mem_range_self s,mem_range_self s⟩,rfl⟩)
  exact ⟨(p.ix t (seen k 0)).comp_fst uniform,iy,iz,iw,memLp_const 0,
    finite_lp ma fa,memLp_const 0,finite_lp mh fh⟩

theorem draw_eval (t : Bool) (h : Compatible k p (draw f mf) t) :
    Integrable (fun ω => against (sign t) (restrictP k p t ω) f) p.μ ∧
    expected k p (draw f mf) t = ∫ ω, against (sign t) (restrictP k p t ω) f ∂p.μ := by
  have i := Compatible.integrable _ _ _ h
  have eq : (fun ω => ∫ u, cost k p (draw f mf) t (ω,u) ∂(draw f mf).μ) =
      (fun ω => against (sign t) (restrictP k p t ω) f) := by
    funext ω
    let r := restrictP k p t ω
    let g := fun a => branch r (sign t) a (f (a * r.z a))
    change (∫ u, g (coin u r.x) ∂uniform) = against (sign t) r f
    rw [coin_integral]
    simp only [g,one_mul,neg_one_mul,against]
  exact ⟨eq ▸ i.integral_prod_left,(integral_prod _ i).trans (congrArg (integral p.μ) eq)⟩

theorem rounded_test (δ : ℝ) (hd : 0 < δ) :
    ∃ q, game k p q ((rows k p).cost (shot δ)) := by
  obtain ⟨me,fi⟩ := shot_spec hd
  have c := draw_finite k p _ me fi
  refine ⟨_,c,?_⟩
  rw [(draw_eval k p _ me true (c true)).2,(draw_eval k p _ me false (c false)).2]
  rfl

theorem onMix {j : ℝ} (h : game k p mixPlan j) :
    Integrable (fun ω => against 1 ((rows k p).fp ω) id) (rows k p).μ ∧
    Integrable (fun ω => against (-1) ((rows k p).fm ω) id) (rows k p).μ ∧
    j = (rows k p).cost id := by
  obtain ⟨ip,ep⟩ := draw_eval k p id measurable_id true (h.1 true)
  obtain ⟨im,em⟩ := draw_eval k p id measurable_id false (h.1 false)
  refine ⟨ip,im,?_⟩
  rw [h.2,mixPlan,ep,em]
  rfl
end Signaling.Example.Four
