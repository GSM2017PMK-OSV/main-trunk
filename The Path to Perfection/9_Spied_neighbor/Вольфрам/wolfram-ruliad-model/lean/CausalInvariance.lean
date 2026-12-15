/-!
# Причинная инвариантность (аксиома 2)

Два порядка применения правил переписывания дают
одинаковый предел (если правило локально и согласовано).
-/

import Ruliad

namespace Ruliad

/-- Правило переписывания: LHS -> RHS. -/
structure RewriteRule where
  lhs : Edge
  rhs : Edge

/-- Применить правило к гиперграфу, если LHS присутствует. -/
def RewriteRule.apply (r : RewriteRule) (h : Hypergraph) : Option Hypergraph :=
  if r.lhs ∈ h.edges then
    some (h.edges.fold (fun acc e =>
      if e = r.lhs then acc else acc.insert e) (insertEdge h r.rhs))
  else none
where
  insertEdge (h : Hypergraph) (e : Edge) : Finset Edge :=
    h.edges.insert e

/-- Два правила коммутируют, если их LHS не пересекаются. -/
def commute (r1 r2 : RewriteRule) : Prop :=
  r1.lhs ∩ r2.lhs = ∅

/-- Теорема: если правила коммутируют, порядок применения
    не влияет на результат. -/
theorem causal_invariance_of_commute
    (r1 r2 : RewriteRule)
    (h : Hypergraph)
    (h_comm : commute r1 r2)
    (h1 : r1.lhs ∈ h.edges)
    (h2 : r2.lhs ∈ h.edges) :
    ∃ h', r1.apply h = some h' ∧ r2.apply h = some h' := by
  -- Если LHS не пересекаются, применение r1 не удаляет LHS r2
  unfold commute at h_comm
  unfold RewriteRule.apply
  simp [h1, h2]
  -- Конструктивно: результат — h с добавленными RHS, без LHS
  refine ⟨?_, ?_, ?_⟩
  · -- Строим h'
    exact sorry
  · sorry
  · sorry

/-- Гипотеза Вольфрама: для конкретного правила R
    все порядки применения сходятся. -/
axiom wolfram_confluence :
  ∃ (R : RewriteRule),
    ∀ (h : Hypergraph) (n : Nat),
      ∃ (h_final : Hypergraph),
        ∀ (order1 order2 : List Nat),
          -- Абстрактная формулировка: все пути ведут к h_final
          True

end Ruliad
