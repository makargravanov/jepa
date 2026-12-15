/-
Для любого целевого состояния есть последовательность размеченных действий,
доставляющая в него из всех стартов. Общая точная модель двух фонов тогда
допускает либо поточечно равные коды, либо непересекающиеся образы.
-/
namespace Walls

variable {X A Z : Type} {step : X → A → X} {pred : Z → A → Z} {f g : X → Z}

def Exact (step : X → A → X) (pred : Z → A → Z) (code : X → Z) : Prop :=
  ∀ x a, pred (code x) a = code (step x a)

def Reset (step : X → A → X) : Prop :=
  ∀ goal, ∃ word : List A, ∀ start, word.foldl step start = goal

theorem exact_word (hf : Exact step pred f) (x : X) (word : List A) :
    word.foldl pred (f x) = f (word.foldl step x) := by
  induction word generalizing x with
  | nil => rfl
  | cons a rest ih => rw [List.foldl_cons, hf x a, ih, List.foldl_cons]

-- Из любого кода данного фона достижим весь его образ, и выйти за образ нельзя.
theorem orbit (reset : Reset step) (hf : Exact step pred f) (x : X) (z : Z) :
    (∃ word : List A, word.foldl pred (f x) = z) ↔ ∃ y, f y = z := by
  constructor
  · rintro ⟨word, hw⟩
    exact ⟨word.foldl step x, (exact_word hf x word).symm.trans hw⟩
  · rintro ⟨y, hy⟩
    obtain ⟨word, hw⟩ := reset y
    exact ⟨word, by rw [exact_word hf, hw, hy]⟩

-- Общий код может изначально соответствовать разным физическим позициям.
theorem aligned (reset : Reset step) (hf : Exact step pred f) (hg : Exact step pred g)
    {x y : X} (meet : f x = g y) (goal : X) : f goal = g goal := by
  obtain ⟨word, hw⟩ := reset goal
  have eq := congrArg (fun z => word.foldl pred z) meet
  change word.foldl pred (f x) = word.foldl pred (g y) at eq
  rw [exact_word hf, exact_word hg, hw x, hw y] at eq
  exact eq

-- Сохранение меток действий сильнее сохранения немаркированного графа.
-- Даже без предположения биективности единственное такое отображение тождественно.
theorem rigid (reset : Reset step) (h : X → X) (commutes : Exact step step h) (x : X) :
    h x = x :=
  aligned reset commutes (g := id) (fun _ _ => rfl) (x := x) (y := h x) rfl x

-- Два непересекающихся образа. Метка фона сохраняется при любом действии.
theorem separate_copies (step : X → A → X) :
    ∃ p : Bool × X → A → Bool × X, ∃ l r : X → Bool × X,
      Exact step p l ∧ Exact step p r ∧ Function.Injective l ∧
      Function.Injective r ∧ (∀ x y, l x ≠ r y) := by
  refine ⟨fun z a => (z.1, step z.2 a), fun x => (false, x), fun x => (true, x),
    fun _ _ => rfl, fun _ _ => rfl, ?_, ?_, ?_⟩
  · exact fun _ _ h => (Prod.mk.inj h).2
  · exact fun _ _ h => (Prod.mk.inj h).2
  · intro x y h
    cases h

-- Полностью постоянное представление тоже даёт точный прогноз.
theorem collapse (step : X → A → X) : Exact step (fun _ _ => ()) (fun _ => ()) :=
  fun _ _ => rfl

inductive Move where | left | right

abbrev Line (n : Nat) := Fin (n + 1)

variable {n m : Nat}

-- Отрезок 0..n. Вычитание в Nat останавливается на 0.
def walk (x : Line n) : Move → Line n
  | .left => ⟨x.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) x.isLt⟩
  | .right => ⟨min (x.val + 1) n, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩

theorem walk_left (x : Line n) (k : Nat) :
    ((List.replicate k Move.left).foldl walk x).val = x.val - k := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih =>
    rw [List.replicate_succ, List.foldl_cons, ih]
    change x.val - 1 - k = x.val - (k + 1)
    rw [Nat.sub_sub, Nat.one_add]

theorem walk_right (x : Line n) (k : Nat) (fits : x.val + k ≤ n) :
    ((List.replicate k Move.right).foldl walk x).val = x.val + k := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih =>
    have inside : x.val + 1 ≤ n := Nat.le_trans (Nat.add_le_add_left (Nat.succ_le_succ
      (Nat.zero_le k)) x.val) fits
    have next : (walk x .right).val + k = x.val + k.succ := by
      change min (x.val + 1) n + k = x.val + k.succ
      rw [Nat.min_eq_left inside, Nat.add_assoc, Nat.one_add]
    rw [List.replicate_succ, List.foldl_cons, ih _ (next.symm ▸ fits), next]

theorem line_reset (n : Nat) : Reset (walk (n := n)) := by
  intro goal
  refine ⟨List.replicate n Move.left ++ List.replicate goal.val Move.right, ?_⟩
  intro x
  have wall : (List.replicate n Move.left).foldl walk x = 0 := by
    apply Fin.ext
    rw [walk_left, Nat.sub_eq_zero_of_le (Nat.le_of_lt_succ x.isLt), Fin.val_zero]
  apply Fin.ext
  have fits : (0 : Line n).val + goal.val ≤ n := by
    rw [Fin.val_zero, Nat.zero_add]
    exact Nat.le_of_lt_succ goal.isLt
  rw [List.foldl_append, wall, walk_right _ _ fits, Fin.val_zero, Nat.zero_add]

abbrev Grid (n m : Nat) := Line n × Line m

-- inl действует на горизонтальную координату, inr на вертикальную.
def gridWalk (xy : Grid n m) : Sum Move Move → Grid n m
  | .inl a => (walk xy.1 a, xy.2)
  | .inr a => (xy.1, walk xy.2 a)

theorem horizontal (x : Line n) (y : Line m) (word : List Move) :
    (word.map Sum.inl).foldl gridWalk (x, y) = (word.foldl walk x, y) := by
  induction word generalizing x with
  | nil => rfl
  | cons a rest ih => exact ih (walk x a)

theorem vertical (x : Line n) (y : Line m) (word : List Move) :
    (word.map Sum.inr).foldl gridWalk (x, y) = (x, word.foldl walk y) := by
  induction word generalizing y with
  | nil => rfl
  | cons a rest ih => exact ih (walk y a)

theorem grid_reset (n m : Nat) : Reset (gridWalk (n := n) (m := m)) := by
  rintro ⟨gx, gy⟩
  obtain ⟨wx, hx⟩ := line_reset n gx
  obtain ⟨wy, hy⟩ := line_reset m gy
  refine ⟨wx.map Sum.inl ++ wy.map Sum.inr, ?_⟩
  rintro ⟨x, y⟩
  rw [List.foldl_append, horizontal, vertical, hx, hy]

theorem grid_aligned {p : Z → Sum Move Move → Z} {l r : Grid n m → Z}
    (hl : Exact gridWalk p l) (hr : Exact gridWalk p r) {x y : Grid n m}
    (meet : l x = r y) (goal : Grid n m) : l goal = r goal :=
  aligned (grid_reset n m) hl hr meet goal

#print axioms exact_word
#print axioms orbit
#print axioms aligned
#print axioms rigid
#print axioms separate_copies
#print axioms collapse
#print axioms walk_left
#print axioms walk_right
#print axioms line_reset
#print axioms horizontal
#print axioms vertical
#print axioms grid_reset
#print axioms grid_aligned

end Walls
