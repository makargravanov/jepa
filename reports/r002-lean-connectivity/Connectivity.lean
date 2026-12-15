/-
На фоне x код позиции p равен p + s x в Fin n. Запись known x y p
задаёт требование равенства двух кодов позиции p. В пути разрешены
оба направления каждого соответствия. Число фонов произвольно.
-/
namespace RingConnectivity

variable {B : Type} {n : Nat}

abbrev Pairs (B : Type) (n : Nat) := B → B → Fin n → Prop

def Admissible (known : Pairs B n) (s : B → Fin n) : Prop :=
  ∀ x y p, known x y p → p + s x = p + s y

def Edge (known : Pairs B n) (x y : B) : Prop :=
  ∃ p, known x y p ∨ known y x p

inductive Path (known : Pairs B n) (start : B) : B → Prop where
  | here : Path known start start
  | next {x y} (prefixPath : Path known start x) (edge : Edge known x y) : Path known start y

def Connected (known : Pairs B n) : Prop := ∀ x y, Path known x y

def Constant (s : B → Fin n) : Prop := ∀ x y, s x = s y

-- Сложение и вычитание в Fin n выполняются по модулю n.
theorem undo_position (p a : Fin n) : (p + a) - p = a := by
  apply Fin.ext
  rw [Fin.val_sub, Fin.val_add, Nat.add_mod_mod, ← Nat.add_assoc,
      Nat.sub_add_cancel (Nat.le_of_lt p.isLt), Nat.add_mod_left, Nat.mod_eq_of_lt a.isLt]

theorem cancel_position {p a b : Fin n} (eq : p + a = p + b) : a = b := by
  calc
    a = (p + a) - p := (undo_position p a).symm
    _ = (p + b) - p := congrArg (fun z => z - p) eq
    _ = b := undo_position p b

variable {known : Pairs B n} {s : B → Fin n} {x y : B}

theorem equal_on_edge (ok : Admissible known s) (edge : Edge known x y) : s x = s y := by
  obtain ⟨p, h | h⟩ := edge
  · exact cancel_position (ok x y p h)
  · exact (cancel_position (ok y x p h)).symm

theorem equal_on_path (ok : Admissible known s) (path : Path known x y) : s x = s y := by
  induction path with
  | here => rfl
  | next _ edge ih => exact ih.trans (equal_on_edge ok edge)

-- Достаточно уметь решать, есть ли путь из x в каждый фон.
-- Рёбра не пересекают границу компоненты, поэтому коды на парах совпадают.
theorem split_components (size : 2 ≤ n) [DecidablePred (Path known x)]
    (apart : ¬ Path known x y) :
    ∃ t : B → Fin n, Admissible known t ∧ (t x).val = 0 ∧ (t y).val = 1 := by
  let zero : Fin n := ⟨0, Nat.zero_lt_of_lt size⟩
  let one : Fin n := ⟨1, size⟩
  let t (v : B) := if Path known x v then zero else one
  refine ⟨t, ?_, ?_, ?_⟩
  · intro u v p pair
    have same : t u = t v := by
      unfold t
      by_cases hu : Path known x u
      · have hv : Path known x v := hu.next ⟨p, Or.inl pair⟩
        rw [ite_eq_left hu, ite_eq_left hv]
      · have hv : ¬ Path known x v := fun path => hu (path.next ⟨p, Or.inr pair⟩)
        rw [ite_eq_right hu, ite_eq_right hv]
    rw [same]
  · unfold t
    rw [ite_eq_left Path.here]
  · unfold t
    rw [ite_eq_right apart]

-- Локальный критерий для любой пары вершин, в том числе в несвязном графе.
theorem forced_iff_path (size : 2 ≤ n) [DecidablePred (Path known x)] :
    (∀ t, Admissible known t → t x = t y) ↔ Path known x y := by
  constructor
  · intro forced
    apply Decidable.byContradiction
    intro apart
    obtain ⟨t, ok, hx, hy⟩ := split_components size apart
    have impossible : (0 : Nat) = 1 := hx.symm.trans ((congrArg Fin.val (forced t ok)).trans hy)
    cases impossible
  · exact fun path _ ok => equal_on_path ok path

theorem constant_iff_connected_decidable (size : 2 ≤ n) [DecidableRel (Path known)] :
    (∀ t, Admissible known t → Constant t) ↔ Connected known := by
  constructor
  · intro forced x y
    exact (forced_iff_path size).mp (fun t ok => forced t ok x y)
  · exact fun connected _ ok x y => equal_on_path ok (connected x y)

-- В общем случае классическая логика позволяет снять условие разрешимости пути.
theorem constant_iff_connected (known : Pairs B n) (size : 2 ≤ n) :
    (∀ t, Admissible known t → Constant t) ↔ Connected known := by
  classical
  exact constant_iff_connected_decidable size

theorem disconnected_witness (size : 2 ≤ n) (disconnected : ¬ Connected known) :
    ∃ u v, ¬ Path known u v ∧
      ∃ t : B → Fin n, Admissible known t ∧ (t u).val = 0 ∧ (t v).val = 1 := by
  classical
  unfold Connected at disconnected
  obtain ⟨u, hu⟩ := Classical.not_forall.mp disconnected
  obtain ⟨v, apart⟩ := Classical.not_forall.mp hu
  exact ⟨u, v, apart, split_components size apart⟩

#print axioms undo_position
#print axioms cancel_position
#print axioms equal_on_edge
#print axioms equal_on_path
#print axioms split_components
#print axioms forced_iff_path
#print axioms constant_iff_connected_decidable
#print axioms constant_iff_connected
#print axioms disconnected_witness

end RingConnectivity
