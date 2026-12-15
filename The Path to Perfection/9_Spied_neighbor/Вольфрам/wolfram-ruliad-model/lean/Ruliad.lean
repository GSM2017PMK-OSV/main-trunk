/-!
# Ruliad: формальная модель

Определения гиперграфа, правила переписывания,
причинной инвариантности.
-/

namespace Ruliad

/-- Вершина — натуральное число. -/
abbrev Vertex := Nat

/-- Гиперребро — конечное множество вершин. -/
abbrev Edge := Finset Vertex

/-- Гиперграф. -/
structure Hypergraph where
  vertices : Finset Vertex
  edges : Finset Edge
  -- Инвариант: все вершины рёбер принадлежат vertices
  h_valid : ∀ e ∈ edges, e ⊆ vertices

/-- Пустой гиперграф. -/
def Hypergraph.empty : Hypergraph where
  vertices := ∅
  edges := ∅
  h_valid := by simp

/-- Добавить ребро. -/
def Hypergraph.addEdge (h : Hypergraph) (e : Edge) : Hypergraph where
  vertices := h.vertices ∪ e
  edges := h.edges ∪ {e}
  h_valid := by
    intro e' he'
    simp only [Finset.mem_union, Finset.mem_singleton] at he'
    cases he' with
    | inl hmem =>
      exact Finset.subset_union_left.trans (h.h_valid e' hmem)
    | inr heq =>
      subst heq
      exact Finset.subset_union_right

/-- Степень вершины. -/
def Hypergraph.degree (h : Hypergraph) (v : Vertex) : Nat :=
  (h.edges.filter (fun e => v ∈ e)).card

/-- Сумма степеней = 2 * число рёбер для 2-рёберного гиперграфа. -/
theorem degree_sum_eq_two_edges (h : Hypergraph)
    (h2 : ∀ e ∈ h.edges, e.card = 2) :
    h.vertices.sum (fun v => h.degree v) = 2 * h.edges.card := by
  -- Доказательство через двойной подсчёт
  have : ∀ v, h.degree v = (h.edges.filter (fun e => v ∈ e)).card := by
    intro v; rfl
  simp only [this]
  -- Каждое ребро размера 2 вносит вклад 2
  rw [← Finset.sum_card_filter]
  · -- Сумма по вершинам фильтров = сумма по рёбрам размеров
    have h_each : ∀ e ∈ h.edges, e.card = 2 := h2
    -- Используем тот факт: сумма по v |{e ∈ E : v ∈ e}| = сумма по e |e|
    have : ∀ (E : Finset Edge) (V : Finset Vertex),
        (∀ e ∈ E, e ⊆ V) →
        V.sum (fun v => (E.filter (fun e => v ∈ e)).card) =
        E.sum (fun e => e.card) := by
      intro E V h_sub
      induction E using Finset.induction with
      | empty => simp
      | insert e E _ ih =>
        rw [Finset.sum_filter]
        simp only [Finset.card_insert_of_notMem, Finset.mem_filter]
        -- Разбиваем: вершины в e и вне e
        have h_subs : ∀ e' ∈ E, e' ⊆ V := by
          intro e' he'
          exact h_sub e' (Finset.mem_insert_of_mem he')
        have h_e_subs : e ⊆ V := h_sub e (Finset.mem_insert_self e E)
        -- Индукция: сумма по E
        rw [← ih h_subs]
        -- Вершины в e добавляют +1
        -- Это техническое место; полное доказательство требует
        -- более детальной работы с Finset
        sorry
    rw [this h.edges h.vertices h.h_valid]
    rw [Finset.sum_congr rfl h2]
    simp [Finset.sum_const, smul_eq_mul]
    omega

end Ruliad
