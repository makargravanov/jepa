/-
Управляемая идентифицируемость латентного кода в детерминированном мире.

Мир задан переходами step : X → A → X и меткой label : X → Y.
На каждом фоне b действует кодировка code b : X → Z; общий предиктор
pred : Z → A → Z точен на фоне b, если pred (code b x) a = code b (step x a).
Общий декодер dec : Z → Y точен, если dec (code b x) = label x.

Файл самодостаточен, без Mathlib и пользовательских аксиом. Все теоремы
проверяются Lean 4.37.0; зависимости от стандартных аксиом напечатаны в конце.
-/
namespace Controlled

/-! ## Слова действий и точность -/

def run {X A : Type} (step : X → A → X) (x : X) (word : List A) : X :=
  word.foldl step x

@[simp] theorem run_nil {X A : Type} (step : X → A → X) (x : X) :
    run step x [] = x := rfl

@[simp] theorem run_cons {X A : Type} (step : X → A → X) (x : X) (a : A)
    (word : List A) : run step x (a :: word) = run step (step x a) word := rfl

theorem run_append {X A : Type} (step : X → A → X) (x : X) (u v : List A) :
    run step x (u ++ v) = run step (run step x u) v := by
  induction u generalizing x with
  | nil => rfl
  | cons a u ih =>
      change run step (step x a) (u ++ v) = run step (run step (step x a) u) v
      exact ih (step x a)

def Exact {X A Z : Type} (step : X → A → X) (code : X → Z)
    (pred : Z → A → Z) : Prop :=
  ∀ x a, pred (code x) a = code (step x a)

theorem exact_word {X A Z : Type} {step : X → A → X} {code : X → Z}
    {pred : Z → A → Z} (h : Exact step code pred) (x : X) (word : List A) :
    run pred (code x) word = code (run step x word) := by
  induction word generalizing x with
  | nil => rfl
  | cons a rest ih =>
      rw [run_cons, run_cons, h x a]
      exact ih (step x a)

/-! ## Якоря и достижимое покрытие -/

def Reach {X A : Type} (step : X → A → X) (S : X → Prop) (x : X) : Prop :=
  ∃ s : X, S s ∧ ∃ word : List A, run step s word = x

def Cover {X A : Type} (step : X → A → X) (S : X → Prop) : Prop :=
  ∀ x : X, Reach step S x

def Reset {X A : Type} (step : X → A → X) : Prop :=
  ∀ goal : X, ∃ word : List A, ∀ start : X, run step start word = goal

theorem aligned_orbit {X A Z : Type} {step : X → A → X} {pred : Z → A → Z}
    {code₁ code₂ : X → Z} (h₁ : Exact step code₁ pred) (h₂ : Exact step code₂ pred)
    {x y : X} (anchor : code₁ x = code₂ y) (word : List A) :
    code₁ (run step x word) = code₂ (run step y word) := by
  rw [← exact_word h₁ x word, ← exact_word h₂ y word, anchor]

theorem invariant_on_reach {X A Z : Type} {step : X → A → X} {pred : Z → A → Z}
    {code₁ code₂ : X → Z} {S : X → Prop}
    (h₁ : Exact step code₁ pred) (h₂ : Exact step code₂ pred)
    (anchors : ∀ s : X, S s → code₁ s = code₂ s) {x : X}
    (hx : Reach step S x) : code₁ x = code₂ x := by
  obtain ⟨s, hs, word, rfl⟩ := hx
  exact aligned_orbit h₁ h₂ (anchors s hs) word

theorem invariant_of_cover {X A Z : Type} {step : X → A → X} {pred : Z → A → Z}
    {code₁ code₂ : X → Z} {S : X → Prop}
    (h₁ : Exact step code₁ pred) (h₂ : Exact step code₂ pred)
    (cover : Cover step S) (anchors : ∀ s : X, S s → code₁ s = code₂ s) (x : X) :
    code₁ x = code₂ x :=
  invariant_on_reach h₁ h₂ anchors (cover x)

theorem invariant_of_reachable_all {X A Z : Type} {step : X → A → X}
    {pred : Z → A → Z} {code₁ code₂ : X → Z} {origin : X}
    (h₁ : Exact step code₁ pred) (h₂ : Exact step code₂ pred)
    (reach : ∀ x : X, ∃ word : List A, run step origin word = x)
    (anchor : code₁ origin = code₂ origin) (x : X) :
    code₁ x = code₂ x := by
  obtain ⟨word, hword⟩ := reach x
  have h := aligned_orbit h₁ h₂ anchor word
  rwa [hword] at h

theorem cover_of_reset {X A : Type} {step : X → A → X} (reset : Reset step)
    (origin : X) : Cover step (fun x => x = origin) := by
  intro x
  obtain ⟨word, hword⟩ := reset x
  exact ⟨origin, rfl, word, hword origin⟩

theorem aligned_reset {X A Z : Type} {step : X → A → X} {pred : Z → A → Z}
    {code₁ code₂ : X → Z} (reset : Reset step)
    (h₁ : Exact step code₁ pred) (h₂ : Exact step code₂ pred)
    {x y : X} (anchor : code₁ x = code₂ y) (goal : X) :
    code₁ goal = code₂ goal := by
  obtain ⟨word, hword⟩ := reset goal
  calc
    code₁ goal = run pred (code₁ x) word := by
      rw [exact_word h₁ x word, hword x]
    _ = run pred (code₂ y) word := by rw [anchor]
    _ = code₂ goal := by rw [exact_word h₂ y word, hword y]

theorem anchor_of_loop {X A Z : Type} {step : X → A → X} {pred : Z → A → Z}
    {code₁ code₂ : X → Z} (h₁ : Exact step code₁ pred) {x : X} {word : List A}
    (loop : run step x word = x) (agrees : run pred (code₁ x) word = code₂ x) :
    code₁ x = code₂ x := by
  rw [exact_word h₁ x word, loop] at agrees
  exact agrees

theorem anchor_of_idle {X A Z : Type} {step : X → A → X} {pred : Z → A → Z}
    {code₁ code₂ : X → Z} (h₁ : Exact step code₁ pred) {x : X} (idle : A)
    (fixed : step x idle = x) (agrees : pred (code₁ x) idle = code₂ x) :
    code₁ x = code₂ x :=
  anchor_of_loop h₁ (word := [idle]) fixed agrees

/-! ## Управляемая эквивалентность и звучание -/

def TraceEq {X A Y : Type} (step : X → A → X) (label : X → Y) (x y : X) : Prop :=
  ∀ word : List A, label (run step x word) = label (run step y word)

theorem traceEq_refl {X A Y : Type} (step : X → A → X) (label : X → Y) (x : X) :
    TraceEq step label x x :=
  fun _ => rfl

theorem traceEq_symm {X A Y : Type} {step : X → A → X} {label : X → Y} {x y : X}
    (h : TraceEq step label x y) : TraceEq step label y x :=
  fun word => (h word).symm

theorem traceEq_trans {X A Y : Type} {step : X → A → X} {label : X → Y} {x y z : X}
    (hxy : TraceEq step label x y) (hyz : TraceEq step label y z) :
    TraceEq step label x z :=
  fun word => (hxy word).trans (hyz word)

def Sound {X A Y Z : Type} (step : X → A → X) (label : X → Y) (code : X → Z) : Prop :=
  ∀ x y : X, code x = code y → TraceEq step label x y

def Separates {X A Y Z : Type} (step : X → A → X) (label : X → Y)
    (code : X → Z) : Prop :=
  ∀ x y : X, ¬ TraceEq step label x y → code x ≠ code y

def ControlFaithful {X A Y Z : Type} (step : X → A → X) (label : X → Y)
    (code : X → Z) : Prop :=
  Sound step label code ∧ Separates step label code

theorem sound_of_exact_decode {X A Y Z : Type} {step : X → A → X} {label : X → Y}
    {code : X → Z} {pred : Z → A → Z} {dec : Z → Y}
    (h : Exact step code pred) (decodes : ∀ x : X, dec (code x) = label x) :
    Sound step label code := by
  intro x y hxy word
  rw [← decodes (run step x word), ← decodes (run step y word)]
  rw [← exact_word h x word, ← exact_word h y word, hxy]

theorem separates_of_sound {X A Y Z : Type} {step : X → A → X} {label : X → Y}
    {code : X → Z} (hs : Sound step label code) : Separates step label code := by
  intro x y hne heq
  exact hne (hs x y heq)

theorem separates_of_exact_decode {X A Y Z : Type} {step : X → A → X} {label : X → Y}
    {code : X → Z} {pred : Z → A → Z} {dec : Z → Y}
    (h : Exact step code pred) (decodes : ∀ x : X, dec (code x) = label x) :
    Separates step label code :=
  separates_of_sound (sound_of_exact_decode h decodes)

theorem controlFaithful_of_exact_decode {X A Y Z : Type} {step : X → A → X}
    {label : X → Y} {code : X → Z} {pred : Z → A → Z} {dec : Z → Y}
    (h : Exact step code pred) (decodes : ∀ x : X, dec (code x) = label x) :
    ControlFaithful step label code :=
  ⟨sound_of_exact_decode h decodes, separates_of_exact_decode h decodes⟩

/-! ## Планирование в латенте и перенос -/

def PlanWins {X A Y : Type} (step : X → A → X) (label : X → Y)
    (goal : Y → Prop) (x : X) (word : List A) : Prop :=
  goal (label (run step x word))

def LatentPlanWins {A Z Y : Type} (pred : Z → A → Z) (dec : Z → Y)
    (goal : Y → Prop) (z : Z) (word : List A) : Prop :=
  goal (dec (run pred z word))

theorem planning_faithful {X A Y Z : Type} {step : X → A → X} {label : X → Y}
    {code : X → Z} {pred : Z → A → Z} {dec : Z → Y}
    (h : Exact step code pred) (decodes : ∀ x : X, dec (code x) = label x)
    (goal : Y → Prop) (x : X) (word : List A) :
    PlanWins step label goal x word ↔ LatentPlanWins pred dec goal (code x) word := by
  unfold PlanWins LatentPlanWins
  rw [exact_word h x word, decodes (run step x word)]

theorem latent_plan_transfer {A Z Y : Type} {pred : Z → A → Z} {dec : Z → Y}
    {goal : Y → Prop} {z₁ z₂ : Z} (anchor : z₁ = z₂) (word : List A) :
    LatentPlanWins pred dec goal z₁ word ↔ LatentPlanWins pred dec goal z₂ word := by
  rw [anchor]

theorem plan_transfer_of_reach {X A Z Y : Type} {step : X → A → X}
    {pred : Z → A → Z} {code₁ code₂ : X → Z} {origin x : X}
    {dec : Z → Y} {goal : Y → Prop}
    (h₁ : Exact step code₁ pred) (h₂ : Exact step code₂ pred)
    (anchor : code₁ origin = code₂ origin)
    (hx : ∃ pref : List A, run step origin pref = x) (word : List A) :
    LatentPlanWins pred dec goal (code₁ x) word ↔
    LatentPlanWins pred dec goal (code₂ x) word := by
  obtain ⟨pref, hpref⟩ := hx
  have hcode : code₁ x = code₂ x := by
    have h := aligned_orbit h₁ h₂ anchor pref
    rwa [hpref] at h
  exact latent_plan_transfer hcode word

/-! ## Планирование по кодам цели без смыслового декодера -/

def GoalSeparated {X Z : Type} (code : X → Z) (isGoal : X → Prop) : Prop :=
  ∀ x g : X, isGoal g → code x = code g → isGoal x

theorem goal_code_planning {X A Z : Type} {step : X → A → X} {code : X → Z}
    {pred : Z → A → Z} (h : Exact step code pred) {isGoal : X → Prop}
    (sep : GoalSeparated code isGoal) (x : X) (word : List A) :
    isGoal (run step x word) ↔
      ∃ g : X, isGoal g ∧ run pred (code x) word = code g := by
  constructor
  · intro hg
    exact ⟨run step x word, hg, exact_word h x word⟩
  · rintro ⟨g, hg, hit⟩
    have eq : code (run step x word) = code g := by
      rw [← exact_word h x word]
      exact hit
    exact sep (run step x word) g hg eq

/-! ## Несколько фонов и граф якорей -/

def BgEdge {X Z B : Type} (code : B → X → Z) (b c : B) : Prop :=
  ∃ x y : X, code b x = code c y

inductive BgPath {X Z B : Type} (code : B → X → Z) : B → B → Prop where
  | here (b : B) : BgPath code b b
  | next {b c d : B} (path : BgPath code b c) (edge : BgEdge code c d) :
      BgPath code b d

def BgConnected {X Z B : Type} (code : B → X → Z) : Prop :=
  ∀ b c : B, BgPath code b c

theorem equal_on_bg_edge {X A Z B : Type} {step : X → A → X} {pred : Z → A → Z}
    {code : B → X → Z} (reset : Reset step)
    (hexact : ∀ b : B, Exact step (code b) pred) {b c : B}
    (edge : BgEdge code b c) (z : X) :
    code b z = code c z := by
  obtain ⟨x, y, hxy⟩ := edge
  exact aligned_reset reset (hexact b) (hexact c) hxy z

theorem equal_on_bg_path {X A Z B : Type} {step : X → A → X} {pred : Z → A → Z}
    {code : B → X → Z} (reset : Reset step)
    (hexact : ∀ b : B, Exact step (code b) pred) {b c : B}
    (path : BgPath code b c) (z : X) :
    code b z = code c z := by
  induction path with
  | here => rfl
  | next _ edge ih => exact ih.trans (equal_on_bg_edge reset hexact edge z)

theorem family_invariant_of_connected {X A Z B : Type} {step : X → A → X}
    {pred : Z → A → Z} {code : B → X → Z} (reset : Reset step)
    (hexact : ∀ b : B, Exact step (code b) pred) (connected : BgConnected code)
    (b c : B) (z : X) :
    code b z = code c z :=
  equal_on_bg_path reset hexact (connected b c) z

theorem separate_copies_counterexample {X A : Type} (step : X → A → X) (x : X) :
    let pred : Bool × X → A → Bool × X := fun z a => (z.1, step z.2 a)
    let code : Bool → X → Bool × X := fun b y => (b, y)
    (∀ b, Exact step (code b) pred) ∧ ¬ BgEdge code false true ∧
      code false x ≠ code true x := by
  intro pred code
  refine ⟨?_, ?_, ?_⟩
  · intro b y a
    rfl
  · rintro ⟨y, z, h⟩
    cases h
  · intro h
    cases h

/-! ## Связка с наблюдениями и энкодерами -/

structure World (X A : Type) where
  step : X → A → X

structure LatentModel (X A B O Z Y : Type) (world : World X A) (label : X → Y) where
  obs : B → X → O
  encode : B → O → Z
  pred : Z → A → Z
  decode : Z → Y
  exact : ∀ b x a, pred (encode b (obs b x)) a = encode b (obs b (world.step x a))
  decodes : ∀ b x, decode (encode b (obs b x)) = label x

namespace LatentModel
variable {X A B O Z Y : Type} {world : World X A} {label : X → Y}

def code (m : LatentModel X A B O Z Y world label) (b : B) (x : X) : Z :=
  m.encode b (m.obs b x)

theorem exact_code (m : LatentModel X A B O Z Y world label) (b : B) :
    Exact world.step (m.code b) m.pred :=
  m.exact b

theorem decode_code (m : LatentModel X A B O Z Y world label) (b : B) (x : X) :
    m.decode (m.code b x) = label x :=
  m.decodes b x

theorem controlFaithful (m : LatentModel X A B O Z Y world label) (b : B) :
    ControlFaithful world.step label (m.code b) :=
  controlFaithful_of_exact_decode (m.exact_code b) (m.decode_code b)

theorem invariant_of_cover (m : LatentModel X A B O Z Y world label) {S : X → Prop}
    (cover : Cover world.step S)
    (anchors : ∀ b c : B, ∀ s : X, S s → m.code b s = m.code c s)
    (b c : B) (x : X) : m.code b x = m.code c x :=
  Controlled.invariant_of_cover (m.exact_code b) (m.exact_code c) cover (anchors b c) x

theorem planning_faithful (m : LatentModel X A B O Z Y world label) (b : B)
    (goal : Y → Prop) (x : X) (word : List A) :
    PlanWins world.step label goal x word ↔
      LatentPlanWins m.pred m.decode goal (m.code b x) word :=
  Controlled.planning_faithful (m.exact_code b) (m.decode_code b) goal x word

theorem plan_transfer_of_reach (m : LatentModel X A B O Z Y world label) {origin x : X}
    {b c : B} (anchor : m.code b origin = m.code c origin)
    (hx : ∃ pref : List A, run world.step origin pref = x)
    (goal : Y → Prop) (word : List A) :
    LatentPlanWins m.pred m.decode goal (m.code b x) word ↔
      LatentPlanWins m.pred m.decode goal (m.code c x) word :=
  Controlled.plan_transfer_of_reach (m.exact_code b) (m.exact_code c) anchor hx word

theorem workflow (m : LatentModel X A B O Z Y world label) {S : X → Prop}
    (cover : Cover world.step S)
    (anchors : ∀ b c : B, ∀ s : X, S s → m.code b s = m.code c s)
    (b c : B) :
    (∀ x : X, m.code b x = m.code c x) ∧
    ControlFaithful world.step label (m.code b) ∧
    (∀ (goal : Y → Prop) (x : X) (word : List A),
      PlanWins world.step label goal x word ↔
        LatentPlanWins m.pred m.decode goal (m.code c x) word) := by
  refine ⟨?_, m.controlFaithful b, ?_⟩
  · intro x
    exact m.invariant_of_cover cover anchors b c x
  · intro goal x word
    exact m.planning_faithful c goal x word

end LatentModel

/-! ## Канонический факторкод -/

def traceSetoid {X A Y : Type} (step : X → A → X) (label : X → Y) : Setoid X where
  r := TraceEq step label
  iseqv := ⟨traceEq_refl step label, traceEq_symm, traceEq_trans⟩

abbrev TraceQuot {X A Y : Type} (step : X → A → X) (label : X → Y) : Type :=
  Quotient (traceSetoid step label)

def factorCode {X A Y : Type} (step : X → A → X) (label : X → Y) (x : X) :
    TraceQuot step label :=
  Quotient.mk (traceSetoid step label) x

theorem trace_step {X A Y : Type} {step : X → A → X} {label : X → Y}
    {x y : X} (h : TraceEq step label x y) (a : A) :
    TraceEq step label (step x a) (step y a) := by
  intro word
  exact h (a :: word)

def factorPred {X A Y : Type} (step : X → A → X) (label : X → Y)
    (q : TraceQuot step label) (a : A) : TraceQuot step label :=
  Quotient.lift (fun x => Quotient.mk (traceSetoid step label) (step x a))
    (fun _ _ h => Quotient.sound (trace_step h a)) q

def factorDec {X A Y : Type} (step : X → A → X) (label : X → Y)
    (q : TraceQuot step label) : Y :=
  Quotient.lift label (fun x y h => (show TraceEq step label x y from h) []) q

theorem factorExact {X A Y : Type} (step : X → A → X) (label : X → Y) :
    Exact step (factorCode step label) (factorPred step label) := by
  intro x a
  rfl

theorem factorDec_code {X A Y : Type} (step : X → A → X) (label : X → Y) (x : X) :
    factorDec step label (factorCode step label x) = label x := rfl

theorem factorCode_eq_iff {X A Y : Type} (step : X → A → X) (label : X → Y)
    (x y : X) :
    factorCode step label x = factorCode step label y ↔ TraceEq step label x y := by
  constructor
  · intro h
    exact Quotient.exact h
  · intro h
    exact Quotient.sound h

theorem factor_sound {X A Y : Type} (step : X → A → X) (label : X → Y) :
    Sound step label (factorCode step label) :=
  sound_of_exact_decode (factorExact step label) (factorDec_code step label)

theorem factor_separates {X A Y : Type} (step : X → A → X) (label : X → Y) :
    Separates step label (factorCode step label) :=
  separates_of_exact_decode (factorExact step label) (factorDec_code step label)

abbrev CodeImage {X Z : Type} (code : X → Z) : Type :=
  {z : Z // ∃ x : X, code x = z}

theorem factor_universal {X A Y Z : Type} {step : X → A → X} {label : X → Y}
    {code : X → Z} (hs : Sound step label code) :
    ∃ π : CodeImage code → TraceQuot step label,
      (∀ x : X, π ⟨code x, ⟨x, rfl⟩⟩ = factorCode step label x) ∧
      Function.Surjective π := by
  classical
  let pre : CodeImage code → X := fun z => Classical.choose z.2
  have pre_spec : ∀ z : CodeImage code, code (pre z) = z.1 :=
    fun z => Classical.choose_spec z.2
  let π : CodeImage code → TraceQuot step label := fun z => factorCode step label (pre z)
  have π_code : ∀ x : X, π ⟨code x, ⟨x, rfl⟩⟩ = factorCode step label x := by
    intro x
    apply Quotient.sound
    apply hs
    exact pre_spec ⟨code x, ⟨x, rfl⟩⟩
  refine ⟨π, π_code, ?_⟩
  intro q
  refine Quotient.inductionOn q ?_
  intro x
  exact ⟨⟨code x, ⟨x, rfl⟩⟩, π_code x⟩

theorem quotient_universal {X A Y Z : Type} {step : X → A → X} {label : X → Y}
    {code : X → Z} (hs : Sound step label code) :
    ∃ π : CodeImage code → TraceQuot step label,
      (∀ x : X, π ⟨code x, ⟨x, rfl⟩⟩ = factorCode step label x) ∧
      Function.Surjective π :=
  factor_universal hs

theorem factor_trace_invariant_iso {X A Y Z : Type} {step : X → A → X}
    {label : X → Y} {code : X → Z}
    (h : ∀ x y : X, code x = code y ↔ TraceEq step label x y) :
    ∃ e : TraceQuot step label → Z,
      Function.Injective e ∧
      (∀ x : X, e (factorCode step label x) = code x) ∧
      (∀ z : Z, (∃ x : X, code x = z) → ∃ q : TraceQuot step label, e q = z) := by
  let e : TraceQuot step label → Z :=
    Quotient.lift code (fun x y hxy => (h x y).mpr hxy)
  have he : ∀ x : X, e (factorCode step label x) = code x := fun _ => rfl
  refine ⟨e, ?_, he, ?_⟩
  · intro q₁ q₂ heq
    revert heq
    refine Quotient.inductionOn q₁ ?_
    intro x
    refine Quotient.inductionOn q₂ ?_
    intro y
    intro heq
    apply Quotient.sound
    apply (h x y).mp
    change e (factorCode step label x) = e (factorCode step label y) at heq
    rw [he x, he y] at heq
    exact heq
  · intro z hz
    obtain ⟨x, rfl⟩ := hz
    exact ⟨factorCode step label x, he x⟩

theorem quotient_trace_invariant_iso {X A Y Z : Type} {step : X → A → X}
    {label : X → Y} {code : X → Z}
    (h : ∀ x y : X, code x = code y ↔ TraceEq step label x y) :
    ∃ e : TraceQuot step label → Z,
      Function.Injective e ∧
      (∀ x : X, e (factorCode step label x) = code x) ∧
      (∀ z : Z, (∃ x : X, code x = z) → ∃ q : TraceQuot step label, e q = z) :=
  factor_trace_invariant_iso h

theorem factorCode_const_label_collapse {X A Y : Type} (step : X → A → X)
    (y : Y) (x z : X) :
    factorCode step (fun _ : X => y) x = factorCode step (fun _ : X => y) z := by
  apply Quotient.sound
  intro word
  rfl

theorem traceEq_id_iff {X A : Type} (step : X → A → X) (x y : X) :
    TraceEq step (id : X → X) x y ↔ x = y := by
  constructor
  · intro h
    exact h []
  · intro hxy
    subst hxy
    intro word
    rfl

theorem factorCode_id_injective {X A : Type} (step : X → A → X) :
    Function.Injective (factorCode step (id : X → X)) := by
  intro x y h
  exact (traceEq_id_iff step x y).mp (Quotient.exact h)

/-! ## Контрпример к недостаточному покрытию -/

section InsufficientCoverage

def stayStep : Bool → Unit → Bool := fun x _ => x

def stayPred : Fin 3 → Unit → Fin 3 := fun z _ => z

def codeA : Bool → Fin 3 := fun x => if x then 0 else 1

def codeB : Bool → Fin 3 := fun x => if x then 0 else 2

def stayDecode : Fin 3 → Bool := fun z => z.val = 0

theorem run_stay (x : Bool) (word : List Unit) : run stayStep x word = x := by
  induction word generalizing x with
  | nil => rfl
  | cons a rest ih => exact ih (stayStep x a)

theorem exact_codeA : Exact stayStep codeA stayPred := by
  intro x a
  rfl

theorem exact_codeB : Exact stayStep codeB stayPred := by
  intro x a
  rfl

theorem decode_codeA : ∀ x : Bool, stayDecode (codeA x) = x := by
  intro x
  cases x <;> decide

theorem decode_codeB : ∀ x : Bool, stayDecode (codeB x) = x := by
  intro x
  cases x <;> decide

theorem insufficient_coverage_counterexample :
    Exact stayStep codeA stayPred ∧
    Exact stayStep codeB stayPred ∧
    (∀ x, stayDecode (codeA x) = x) ∧
    (∀ x, stayDecode (codeB x) = x) ∧
    codeA true = codeB true ∧
    codeA false ≠ codeB false ∧
    ¬ Cover stayStep (fun x => x = true) := by
  refine ⟨exact_codeA, exact_codeB, decode_codeA, decode_codeB, ?_, ?_, ?_⟩
  · decide
  · decide
  · intro cover
    obtain ⟨s, hs, word, hword⟩ := cover false
    rw [hs] at hword
    rw [run_stay true word] at hword
    cases hword

end InsufficientCoverage

/-! ## Проверка зависимостей от аксиом -/

#print axioms run_append
#print axioms exact_word
#print axioms aligned_orbit
#print axioms invariant_on_reach
#print axioms invariant_of_cover
#print axioms invariant_of_reachable_all
#print axioms cover_of_reset
#print axioms aligned_reset
#print axioms anchor_of_loop
#print axioms anchor_of_idle
#print axioms traceEq_refl
#print axioms traceEq_symm
#print axioms traceEq_trans
#print axioms sound_of_exact_decode
#print axioms separates_of_sound
#print axioms separates_of_exact_decode
#print axioms controlFaithful_of_exact_decode
#print axioms planning_faithful
#print axioms latent_plan_transfer
#print axioms plan_transfer_of_reach
#print axioms goal_code_planning
#print axioms equal_on_bg_edge
#print axioms equal_on_bg_path
#print axioms family_invariant_of_connected
#print axioms separate_copies_counterexample
#print axioms LatentModel.exact_code
#print axioms LatentModel.decode_code
#print axioms LatentModel.controlFaithful
#print axioms LatentModel.invariant_of_cover
#print axioms LatentModel.planning_faithful
#print axioms LatentModel.plan_transfer_of_reach
#print axioms LatentModel.workflow
#print axioms trace_step
#print axioms factorExact
#print axioms factorDec_code
#print axioms factorCode_eq_iff
#print axioms factor_sound
#print axioms factor_separates
#print axioms factor_universal
#print axioms quotient_universal
#print axioms factor_trace_invariant_iso
#print axioms quotient_trace_invariant_iso
#print axioms factorCode_const_label_collapse
#print axioms traceEq_id_iff
#print axioms factorCode_id_injective
#print axioms run_stay
#print axioms exact_codeA
#print axioms exact_codeB
#print axioms decode_codeA
#print axioms decode_codeB
#print axioms insufficient_coverage_counterexample

end Controlled
