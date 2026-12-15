/-
Модель ring_probe.py. X — позиции, A — действия, Z — коды. Фон меняет кодировщик,
но динамика step одинакова. Все условия точности относятся только к переходам
внутри одного фона. Якорь связывает коды одной физической позиции на двух фонах.
-/
namespace RingProbe

variable {X A Z : Type} {step : X → A → X} {left right : X → Z}
  {forward : Z → A → Z} {inverse : Z → Z → A}

def Predicts (step : X → A → X) (code : X → Z) (forward : Z → A → Z) : Prop :=
  ∀ x a, forward (code x) a = code (step x a)

def Recovers (step : X → A → X) (code : X → Z) (inverse : Z → Z → A) : Prop :=
  ∀ x a, inverse (code x) (code (step x a)) = a

inductive Reach (step : X → A → X) (start : X) : X → Prop where
  | here : Reach step start start
  | next {x} (path : Reach step start x) (a : A) : Reach step start (step x a)

-- Одно наблюдение со сменой фона и без движения даёт якорь из Python-проверки.
theorem anchor_of_idle (pl : Predicts step left forward) {origin : X} {idle : A}
    (fixed : step origin idle = origin)
    (anchor : forward (left origin) idle = right origin) : left origin = right origin := by
  rw [pl origin idle, fixed] at anchor
  exact anchor

-- Точный общий предиктор распространяет якорь вдоль любой цепочки действий.
theorem aligned (pl : Predicts step left forward) (pr : Predicts step right forward)
    {origin goal : X} (anchor : left origin = right origin) (path : Reach step origin goal) :
    left goal = right goal := by
  induction path with
  | here => exact anchor
  | @next x _ a ih => rw [← pl x a, ← pr x a, ih]

-- Для переноса достаточно точной обратной модели на фоне старта.
theorem transferred_action (pl : Predicts step left forward) (pr : Predicts step right forward)
    (il : Recovers step left inverse) {origin x : X} {a : A}
    (anchor : left origin = right origin) (path : Reach step origin (step x a)) :
    inverse (left x) (right (step x a)) = a := by
  rw [← aligned pl pr anchor path, il x a]

/- На кольце с полным набором поворотов любая цель достижима одним действием.
Для обратного направления дополнительно требуется, чтобы каждый код второго фона
встречался на первом. При этих условиях успех любой отдельной пары эквивалентен
якорю в произвольной фиксированной позиции. Поэтому доля успехов равна 0 или 1. -/
theorem success_iff_anchor (pl : Predicts step left forward) (pr : Predicts step right forward)
    (il : Recovers step left inverse) (full : ∀ x y, ∃ a, step x a = y)
    (covered : ∀ y, ∃ t, left t = right y) (origin x y : X) :
    step x (inverse (left x) (right y)) = y ↔ left origin = right origin := by
  constructor
  · intro success
    obtain ⟨t, ht⟩ := covered y
    obtain ⟨a, ha⟩ := full x t
    rw [← ht, ← ha, il x a] at success
    have atGoal : left y = right y := by
      rw [← success, ha] at ht ⊢
      exact ht
    obtain ⟨b, hb⟩ := full y origin
    exact aligned pl pr atGoal (hb ▸ Reach.next Reach.here b)
  · intro anchor
    obtain ⟨b, hb⟩ := full origin y
    have path : Reach step origin y := hb ▸ Reach.next Reach.here b
    obtain ⟨a, ha⟩ := full x y
    rw [← ha] at path ⊢
    rw [transferred_action pl pr il anchor path]

-- Две позиции с поворотами по модулю 2. На втором фоне коды переставлены.
-- Один и тот же XOR идеален в обеих задачах внутри фона, но перенос всегда ошибочен.
theorem flipped_ring :
    Predicts Bool.xor id Bool.xor ∧ Predicts Bool.xor Bool.not Bool.xor ∧
    Recovers Bool.xor id Bool.xor ∧ Recovers Bool.xor Bool.not Bool.xor ∧
    (∀ x y : Bool, Bool.xor x (Bool.xor x (!y)) ≠ y) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro x a; rfl
  · intro x a; cases x <;> cases a <;> rfl
  · intro x a; cases x <;> cases a <;> rfl
  · intro x a; cases x <;> cases a <;> rfl
  · intro x y h; cases x <;> cases y <;> cases h

end RingProbe
