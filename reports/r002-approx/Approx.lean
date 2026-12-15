/-
Единая динамика на двух фонах. Числовой тип D параметрический.
Требуются только порядковые свойства, перечисленные в Bounds.
В конце файла приведён проверенный экземпляр для рациональных чисел.
-/
namespace Approx

class Bounds (D : Type) [LE D] [LT D] [Add D] [Mul D] [OfNat D 0] : Prop where
  trans {u v w : D} : u ≤ v → v ≤ w → u ≤ w
  add {u v x y : D} : u ≤ v → x ≤ y → u + x ≤ v + y
  scale {u v k : D} : u ≤ v → 0 ≤ k → k * u ≤ k * v
  strict {u v : D} : (¬ v ≤ u) ↔ u < v

variable {D X A Z : Type} [LE D] [LT D] [Add D] [Mul D] [OfNat D 0]

structure Distance (Z D : Type) [LE D] [Add D] [OfNat D 0] where
  d : Z → Z → D
  nonneg : ∀ u v, 0 ≤ d u v
  symm : ∀ u v, d u v = d v u
  triangle : ∀ u v w, d u w ≤ d u v + d v w

structure Model (X A Z D : Type) [LE D] [Add D] [Mul D] [OfNat D 0] where
  metric : Distance Z D
  step : X → A → X
  left : X → Z
  right : X → Z
  pred : Z → A → Z
  errL : X → A → D
  errR : X → A → D
  lip : A → D
  lip_nonneg : ∀ a, 0 ≤ lip a
  lipschitz : ∀ u v a, metric.d (pred u a) (pred v a) ≤ lip a * metric.d u v
  left_error : ∀ x a, metric.d (pred (left x) a) (left (step x a)) ≤ errL x a
  right_error : ∀ x a, metric.d (pred (right x) a) (right (step x a)) ≤ errR x a

variable (m : Model X A Z D)

def gap (x : X) := m.metric.d (m.left x) (m.right x)

def update (x : X) (a : A) (r : D) := m.errL x a + (m.lip a * r + m.errR x a)

-- Действия исполняются слева направо. Ошибки зависят от состояния и действия.
def endState (x : X) (path : List A) := path.foldl m.step x

def budget (x : X) (r : D) : List A → D
  | [] => r
  | a :: rest => budget (m.step x a) (update m x a r) rest

variable [Bounds D]

theorem one_step {x : X} {r : D} (start : gap m x ≤ r) (a : A) :
    gap m (m.step x a) ≤ update m x a r := by
  have hL := m.left_error x a
  rw [m.metric.symm] at hL
  have hP := Bounds.trans (m.lipschitz (m.left x) (m.right x) a)
    (Bounds.scale start (m.lip_nonneg a))
  exact Bounds.trans (m.metric.triangle _ (m.pred (m.left x) a) _)
    (Bounds.add hL (Bounds.trans (m.metric.triangle _ (m.pred (m.right x) a) _)
      (Bounds.add hP (m.right_error x a))))

theorem path_bound {x : X} {r : D} (anchor : gap m x ≤ r) (path : List A) :
    gap m (endState m x path) ≤ budget m x r path := by
  induction path generalizing x r with
  | nil => exact anchor
  | cons a rest ih => exact ih (one_step m anchor a)

-- Конкурент на расстоянии больше двух радиусов от правильного прогноза
-- строго дальше от цели. Условие исключает и ничью.
theorem strict_margin (metric : Distance Z D) {correct other goal : Z} {radius : D}
    (near : metric.d correct goal ≤ radius)
    (apart : radius + radius < metric.d correct other) :
    metric.d correct goal < metric.d other goal := by
  apply Bounds.strict.mp
  intro tieOrBetter
  have far := Bounds.strict.mpr apart
  have close := Bounds.trans tieOrBetter near
  rw [metric.symm other goal] at close
  exact far (Bounds.trans (metric.triangle correct goal other) (Bounds.add near close))

-- Путь из якоря ведёт к цели. Старт планирования x может быть другой позицией.
theorem correct_is_closest {origin x : X} {r : D} {a : A} {path : List A}
    (anchor : gap m origin ≤ r)
    (hits : m.step x a = endState m origin path)
    (separated : ∀ b, b ≠ a →
      let radius := m.errL x a + budget m origin r path
      radius + radius < m.metric.d (m.pred (m.left x) a) (m.pred (m.left x) b)) :
    ∀ b, b ≠ a →
      m.metric.d (m.pred (m.left x) a) (m.right (endState m origin path)) <
      m.metric.d (m.pred (m.left x) b) (m.right (endState m origin path)) := by
  intro b different
  have h := m.left_error x a
  rw [hits] at h
  exact strict_margin m.metric
    (Bounds.trans (m.metric.triangle _ (m.left (endState m origin path)) _)
      (Bounds.add h (path_bound m anchor path))) (separated b different)

instance rationalBounds : Bounds Rat where
  trans := Rat.le_trans
  add h k := Rat.le_trans (Rat.add_le_add_right.mpr h) (Rat.add_le_add_left.mpr k)
  scale := Rat.mul_le_mul_of_nonneg_left
  strict := Rat.not_le

-- При равенстве на границе два прогноза могут быть одинаково близки к цели.
def line : Distance (Fin 3) Nat where
  d x y := (x.val - y.val) + (y.val - x.val)
  nonneg := by decide
  symm := by decide
  triangle := by decide

theorem boundary_tie : line.d 0 2 = 1 + 1 ∧ line.d 0 1 = 1 ∧ line.d 2 1 = 1 := by
  decide

#print axioms one_step
#print axioms path_bound
#print axioms strict_margin
#print axioms correct_is_closest
#print axioms rationalBounds
#print axioms line
#print axioms boundary_tie

end Approx
