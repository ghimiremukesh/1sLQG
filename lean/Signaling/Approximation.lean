import Signaling.Logits

noncomputable section
namespace Signaling.Logits
open Set Filter Topology
variable {I A J : Type} [Fintype I] [Fintype A] [Nonempty A] [Fintype J]

def simplex (I A : Type) [Fintype A] :=
  {z : I → A → ℝ | ∀ i, (∀ a, 0 ≤ z i a) ∧ ∑ a, z i a = 1}

omit [Fintype I] [Nonempty A] in
theorem compact_simplex : IsCompact (simplex I A) := by
  have cl : IsClosed (simplex I A) := by
    simp only [simplex,Set.ofPred_forall,Set.ofPred_and]
    apply isClosed_iInter
    intro i
    apply IsClosed.inter
    · apply isClosed_iInter
      intro a
      apply isClosed_le continuous_const; fun_prop
    · apply isClosed_eq _ continuous_const; fun_prop
  apply (isCompact_Icc (a := fun (_ : I) (_ : A) => (0:ℝ)) (b := fun _ _ => 1)).of_isClosed_subset cl
  intro z h
  refine ⟨fun i a => (h i).1 a,fun i a => ?_⟩
  exact (Finset.single_le_sum (f := z i) (fun b _ => (h i).1 b) (Finset.mem_univ a)).trans_eq
    (h i).2

variable (n : ℕ) (p : J → ℝ) (row : J → Fin n → I) (act : J → Fin n → A)

omit [Fintype J] [Fintype I] [Nonempty A] in
theorem compact_masses : IsCompact (range (mass n p row act)) := by
  let f := fun (z : I → A → ℝ) (j : J) => p j * ∏ k, z (row j k) (act j k)
  have h : range (mass n p row act) = f '' simplex I A := by
    ext b
    constructor
    · rintro ⟨law,rfl⟩
      exact ⟨fun i => (law i).p,fun i => ⟨(law i).nonneg,(law i).total⟩,rfl⟩
    · rintro ⟨z,hz,rfl⟩
      exact ⟨fun i => ⟨z i,(hz i).1,(hz i).2⟩,rfl⟩
  rw [h]
  exact compact_simplex.image (by unfold f; fun_prop)

def box (C : ℝ) (I A : Type) := Icc (fun (_ : I) (_ : A) => -C) (fun _ _ => C)

def fromLogit (z : I → A → ℝ) := mass n p row act (fun i => softRow (z i))

omit [Fintype I] [Fintype J] in
theorem continuous_mass : Continuous (fromLogit n p row act) := by
  have c (i : I) (a : A) : Continuous (fun z : I → A → ℝ => soft (z i) a) := by
    apply Continuous.div
    · fun_prop
    · fun_prop
    · exact fun z => (sum_pos _).ne'
  apply continuous_pi
  intro j
  exact continuous_const.mul (continuous_finsetProd _ (fun k _ => c _ _))

variable {S : Set (J → ℝ)} {M : ℝ} {F : (J → ℝ) → ℝ}

def Stable (F : (J → ℝ) → ℝ) (S : Set (J → ℝ)) (M : ℝ) :=
  ∀ a ∈ S, ∀ b ∈ S, F a - F b ≤ M * ∑ j, |a j-b j|

/-- Alternative boundary argument. Cross the two saddle feedbacks
and compare the two expectations of the resulting fixed path costs. -/
theorem crossed {P Q : Type} (pay : P → Q → J → ℝ)
    (u : (J → ℝ) → P) (v : (J → ℝ) → Q)
    (upper : ∀ a ∈ S, ∀ y, (∑ j, a j * pay (u a) y j) ≤ F a)
    (lower : ∀ a ∈ S, ∀ x, F a ≤ ∑ j, a j * pay x (v a) j)
    (bound : ∀ a ∈ S, ∀ b ∈ S, ∀ j, |pay (u b) (v a) j| ≤ M) :
    Stable F S M := by
  intro a ha b hb
  apply (sub_le_sub (lower a ha (u b)) (upper b hb (v a))).trans
  rw [← Finset.sum_sub_distrib,Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  rw [← sub_mul,mul_comm M]
  apply (le_abs_self _).trans
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (bound a ha b hb j) (abs_nonneg _)

theorem stable_cont (h : Stable F S M) : ContinuousOn F S := by
  intro a ha
  have small : Tendsto (fun b => M * ∑ j, |b j-a j|) (𝓝[S] a) (𝓝 0) := by
    have c : Continuous (fun b : J → ℝ => M * ∑ j, |b j-a j|) := by fun_prop
    simpa using c.continuousWithinAt (x := a) (s := S) |>.tendsto
  rw [ContinuousWithinAt,tendsto_iff_norm_sub_tendsto_zero]
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds small
  · exact Eventually.of_forall fun _ => norm_nonneg _
  filter_upwards [self_mem_nhdsWithin] with b hb
  rw [Real.norm_eq_abs,abs_le,neg_le]
  exact ⟨by simpa only [neg_sub,abs_sub_comm] using h a ha b hb,h b hb a ha⟩

omit [Fintype I] in
/-- Both minima are attained, including trees with zero-probability rows. -/
theorem approximation (hp : ∀ j, 0 ≤ p j)
    (total : ∀ law, ∑ j, mass n p row act law j = 1)
    (stable : Stable F (range (mass n p row act)) M) (pos : 0 ≤ M)
    {C : ℝ} (hc : 0 < C) :
    ∃ a ∈ range (mass n p row act), ∃ b ∈ fromLogit n p row act '' box C I A,
      IsMinOn F (range (mass n p row act)) a ∧
      IsMinOn F (fromLogit n p row act '' box C I A) b ∧
      0 ≤ F b - F a ∧ F b - F a ≤ 2*M*(1-retention C (Fintype.card A)^n) := by
  let f := fromLogit n p row act
  let D := f '' box C I A
  have ne : D.Nonempty := ⟨f 0,0,⟨fun _ _ => neg_nonpos.mpr hc.le,fun _ _ => hc.le⟩,rfl⟩
  have sub : D ⊆ range (mass n p row act) := by
    rintro _ ⟨z,_,rfl⟩; exact ⟨_,rfl⟩
  have cont := stable_cont stable
  obtain ⟨a,ha,hA⟩ := (compact_masses n p row act).exists_isMinOn (ne.mono sub) cont
  obtain ⟨b,hb,hB⟩ := (isCompact_Icc.image (continuous_mass n p row act)).exists_isMinOn ne
    (cont.mono sub)
  refine ⟨a,ha,b,hb,hA,hB,sub_nonneg.mpr (hA (sub hb)),?_⟩
  obtain ⟨law,rfl⟩ := ha
  let z := fun i => logits C (law i)
  have hz : f z ∈ D := ⟨z,⟨fun i a => (abs_le.mp (smooth_row hc (law i) a).1).1,
    fun i a => (abs_le.mp (smooth_row hc (law i) a).1).2⟩,rfl⟩
  have le : retention C (Fintype.card A) ≤ 1 := by
    have card : (1:ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos (α := A)
    unfold retention
    exact sub_le_self _ (div_nonneg (by linarith) (by linarith [Real.exp_pos (2*C)]))
  have vb := variation_bound (mass n p row act law) (f z) (total law)
    (total (fun i => softRow (z i))) (fun j => mul_nonneg (hp j)
      (Finset.prod_nonneg fun k _ => (law _).nonneg _)) _
    (pow_le_one₀ (retained_nonneg hc A) le) (overlap n p hp row act law hc)
  apply (sub_le_sub (hB hz) le_rfl).trans
  apply (stable _ (sub hz) _ (mem_range_self law)).trans
  simp_rw [abs_sub_comm (f z _)]
  exact (mul_le_mul_of_nonneg_left vb pos).trans_eq (by ring)
end Signaling.Logits
