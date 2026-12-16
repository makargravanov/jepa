# Независимая рецензия `r007-controlled-identifiability`

Рецензируемая рабочая копия: `C:\Users\Alex\rust-projects\ai\jepa\.worktrees\r007-controlled-identifiability`
(HEAD `86d3306`, база `3ce9996`).

**Вердикт: `пропустить`.** Математическое содержание, Lean-формализация и отчёт проверены; существенных ошибок, тривиализаций и несоответствий коду не найдено. Ниже есть неблокирующие замечания (в основном по именам и редакционным формулировкам), которые желательно учесть при публикации.

## Выполненные проверки

### 1. Артефакты и история

- Проверены `reports/r007-controlled-identifiability/PLAN.md`, `Controlled.lean`, `REPORT.md`.
- История: `9ec9816` — первичная регистрация плана, `70510d6` — правка плана, `86d3306` — Lean-файл; правка плана по времени предшествует доказательству. Ссылки в `REPORT.md` на коммиты `70510d6` и `86d3306` верны.
- `git diff --name-status 3ce9996..HEAD` показывает только два новых файла: `PLAN.md` и `Controlled.lean`. Геометрия и кольцо не менялись; обучений и численных результатов в раунде нет.
- `Reset` из `reports/r003-walls-lean/Walls.lean` (`word.foldl step start = goal`) совпадает по определению с `Controlled.Reset` (поскольку `run step start word = word.foldl step start`), так что утверждение отчёта о связи с `r003` корректно. Ссылки на `r002-lean-connectivity`, `r002-approx`, `r003-walls-lean` ведут на существующие файлы.
- `python tools/check_text.py` и `python tools/check_text.py --ref HEAD` завершились с кодом 0.

### 2. Компиляция Lean

Команда из корня рабочей копии:

```powershell
& '..\..\lean-4.37.0-windows\bin\lean.exe' -DwarningAsError=true reports/r007-controlled-identifiability/Controlled.lean
```

- Версия: Lean 4.37.0, commit `8ace68f13a4e75a6379035dc8cb6366221ca8c1d`.
- Код возврата `0`, ошибок и предупреждений нет.
- Mathlib не импортируется; файл использует только стандартную библиотеку Lean.

### 3. Отсутствие `sorry`, `admit`, пользовательских аксиом и зависимости

- Поиск по `Controlled.lean` показал, что слова `sorry`/`admit`/`axiom` встречаются только внутри строк `#print axioms`; объявлений `axiom`, `sorry` и `admit` в файле нет.
- Вывод `#print axioms` для всех 49 перечисленных в конце файла теорем сверен с `REPORT.md`:
  - без аксиом — 36 теорем (включая все базовые `run_*`, `aligned_orbit`, `invariant_*`, `aligned_reset`, `anchor_*`, `sound/separates_of_exact_decode`, `planning_faithful`, `latent_plan_transfer`, `plan_transfer_of_reach`, `goal_code_planning`, `equal_on_bg_*`, `family_invariant_of_connected`, `separate_copies_counterexample`, все 7 `LatentModel.*`, `trace_step`, `factorDec_code`, `traceEq_id_iff`, `run_stay`);
  - `Quot.sound` — `factorExact`, `factor_sound`, `factor_separates`, `factor_trace_invariant_iso`, `factorCode_const_label_collapse`;
  - `propext`, `Quot.sound` — `factorCode_eq_iff`;
  - `Classical.choice`, `Quot.sound` — `factor_universal`;
  - `propext` — `factorCode_id_injective`, `exact_codeA`, `exact_codeB`, `decode_codeA`, `decode_codeB`, `insufficient_coverage_counterexample`.
- Категории и состав полностью совпадают с отчётом; `sorryAx` и пользовательских аксиом нет.

### 4. Содержательная проверка формулировок и доказательств

- `aligned_orbit`: из точности обоих кодов относительно общего `pred` и якоря `code₁ x = code₂ y` следует совпадение на любом слове; доказательство использует `exact_word` с обеих сторон. Корректно, условие якоря не подменено.
- `invariant_on_reach` / `invariant_of_cover`: `Reach` определён как достижимость из некоторого состояния `S` любым словом; `Cover` — то, что каждое состояние достижимо из `S`. Теоремы действительно распространяют якоря с `S` на весь мир и не тривиальны (без покрытия ложны, что подтверждено контрпримером).
- `invariant_of_reachable_all`: корректно заменяет синхронизацию на достижимость всех состояний из одной точки `origin` с якорем в `origin`; условие достижимости существенно и используется в доказательстве.
- `cover_of_reset`, `aligned_reset`: `cover_of_reset` строит покрытие из `Reset` для синглтона `{origin}`. `aligned_reset` обобщает прежний `Walls.aligned`: якорь может связывать разные физические `x, y`, а общее синхронизирующее слово для произвольной цели `goal` даёт поточечное равенство кодов; вычисление через `exact_word` и `hword x/hword y` корректно.
- `anchor_of_loop`, `anchor_of_idle`: требуют точности только первого кода (`h₁`), петлю `run step x word = x` и совпадение `run pred (code₁ x) word = code₂ x`; подстановка `exact_word` и петли действительно даёт `code₁ x = code₂ x`. `anchor_of_idle` — корректный частный случай для слова `[idle]`. Тривиализации нет; второе условие `agrees` существенно.
- `TraceEq`, `Sound`, `Separates`: `TraceEq` включает пустое слово (поэтому влечёт равенство текущих меток); рефлексивность/симметричность/транзитивность доказаны. `sound_of_exact_decode` доказывает `code x = code y → TraceEq` через `exact_word` и общий декодер; `Separates` корректно выводится из `Sound` без classical-аксиом. Обратное (что код может различать эквивалентные состояния) в отчёте верно не приписывается теореме.
- `planning_faithful`: эквивалентность `PlanWins` и `LatentPlanWins` непосредственно следует из `exact_word` и `decodes`; подмены цели нет, `goal : Y → Prop` произвольна.
- `latent_plan_transfer` корректен (совпадение латентных кодов), `plan_transfer_of_reach` содержательно использует достижимость `x` из `origin` и якорь в `origin`; при отсутствии достижимости перенос не утверждается.
- `goal_code_planning`: при точном коде и `GoalSeparated code isGoal` (запрет склеивания цели с не-целью) доказаны обе стороны эквивалентности «истинное достижение цели ↔ латентный rollout попал в код некоторой цели». Смысловой декодер не используется, условие `sep` применяется в обратную сторону корректно.
- `BgEdge`/`BgPath`/`BgConnected`: индуктивное определение пути согласовано с направлением доказательства `equal_on_bg_path` (ребро `BgEdge code c d` даёт равенство `code c z = code d z` по `aligned_reset`). `family_invariant_of_connected` действительно требует `Reset` и общей точности `pred` на всех фонах; без них не утверждается.
- `separate_copies_counterexample`: для любого `step` и выбранного `x : X` коды `code b y = (b, y)` и общий `pred z a = (z.1, step z.2 a)` точны, но `BgEdge code false true` невозможно, и коды различаются. Проверено также на примере мира с `Reset` (действие `a : Bool` устанавливает состояние в `a`): конструкция работает и там, то есть отсутствие связей действительно существенно, а не только отсутствие синхронизации.
- `LatentModel`: структура явно содержит общие `pred`, `decode` и точность/декодирование по фонам; `code b x := encode b (obs b x)`. `exact_code`, `decode_code`, `controlFaithful` корректно выводятся из полей. `LatentModel.workflow` собирает в конъюнкцию инвариантность к фону (по `Cover` и якорям на `S`), `ControlFaithful` для `m.code b` и перенос проверки плана для `m.code c`; все три компоненты действительно доказаны, скрытых допущений нет.
- Канонический факторкод: `traceSetoid` корректен; `factorPred` определён через `Quotient.lift` с well-definedness из `trace_step` (добавление действия в начало слова сохраняет `TraceEq`), `factorDec` — через `Quotient.lift label` с использованием пустого слова. `factorExact` и `factorDec_code` доказаны через `rfl` — это законное вычисление `Quotient.lift` на `Quotient.mk`, а не подмена утверждения. `factorCode_eq_iff` даёт `factorCode x = factorCode y ↔ TraceEq x y`.
- `factor_sound`/`factor_separates` следуют из `sound_of_exact_decode`/`separates_of_exact_decode`. `factor_universal`: для любой звуковой кодировки строится сюръекция из `CodeImage code` на `TraceQuot` с сохранением классов; выбор прообраза через `Classical.choose` корректен, потому что звуковость гарантирует независимость класса от выбора прообраза. Утверждение отчёта «самая грубая звуковая кодировка» соответствует сюръекции образа на факторкод и ядру `TraceEq`.
- `factor_trace_invariant_iso`: при условии `code x = code y ↔ TraceEq x y` строится инъективное `e : TraceQuot → Z` с `e (factorCode x) = code x` и попаданием в образ `code`; вместе это даёт биекцию `TraceQuot` с образом `code` (т. е. единственность с точностью до биекции на образе). Третья конъюнкта о попадании в образ избыточна (следует из второй и сюръективности `factorCode` на классы), но утверждению не вредит.
- `factorCode_id_injective`: при `label = id` из `TraceEq` по пустому слову следует равенство состояний; инъективность доказана через `Quotient.exact`. `factorCode_const_label_collapse` корректен.
- Контрпример `insufficient_coverage_counterexample` проверен независимо (вычисления на `Bool` и `Fin 3`): `stayStep x () = x`, `stayPred z () = z`, `codeA true = 0`, `codeA false = 1`, `codeB true = 0`, `codeB false = 2`, `stayDecode z = (z.val = 0)` даёт `decode_codeA`/`decode_codeB` (`true ↦ true`, `false ↦ false`), обе кодировки точны, совпадают на `true` (`0 = 0`) и различаются на `false` (`1 ≠ 2`); из `true` достижим только `true`, поэтому `¬ Cover stayStep (fun x => x = true)` доказано верно.

### 5. Сверка отчёта с Lean

- Таблица «Что именно доказано» в целом точно соответствует формулировкам Lean: проверены условия и выводы всех перечисленных строк, включая `aligned_orbit`, `invariant_of_cover`, `aligned_reset`, `anchor_of_loop`, `sound_of_exact_decode`, `separates_of_exact_decode`, `planning_faithful`, `plan_transfer_of_reach`, `goal_code_planning`, `family_invariant_of_connected`, `LatentModel.workflow`, факторкод, контрпримеры.
- Раздел о зависимостях от аксиом дословно совпадает с фактическим выводом `#print axioms`.
- Утверждения об отсутствии обучения и численных сравнений соответствуют содержимому рабочей копии.
- Нет утверждений, приписывающих Lean-коду больше того, что доказано (в частности, о приблизительных якорях, шуме, обучении и минимальности условий отчёт явно говорит как об ограничениях).

## Замечания (неблокирующие)

1. **Имена теорем в плане и Lean различаются.** В `PLAN.md` (и в критерии приёмки) теоремы названы `quotient_universal` и `quotient_trace_invariant_iso`, а в `Controlled.lean` они называются `factor_universal` и `factor_trace_invariant_iso`; в `REPORT.md` переименование явно не отмечено. По смыслу обе теоремы присутствуют и полностью соответствуют плану, но для буквального выполнения критерия «все перечисленные теоремы присутствуют» стоит либо добавить в Lean алиасы `quotient_universal`/`quotient_trace_invariant_iso`, либо явно зафиксировать переименование в отчёте/плане.
2. **Редакционная неточность в разделе отклонений.** `goal_code_planning`, `family_invariant_of_connected` и `separate_copies_counterexample` уже были добавлены в `PLAN.md` коммитом `70510d6` до написания Lean-файла (одним коммитом с поправкой п. 6). Формулировка отчёта «дополнительно к исходному плану» верна относительно первой версии плана `9ec9816`, но создаёт впечатление, что эти теоремы не входили в зафиксированный план. Лучше явно сказать, что они были внесены в план до доказательства, а дополнительно к плану формализованы только `LatentModel`/`LatentModel.workflow` и `factorCode_const_label_collapse`.
3. **`REPORT.md` пока не отслеживается Git** (`?? reports/r007-controlled-identifiability/REPORT.md`), тогда как `Controlled.lean` уже в коммите `86d3306`. Это нормально для промежуточной рабочей копии, но перед публикацией отчёт нужно закоммитить вместе с рецензией/правками.
4. **Мелкие редакционные детали:**
   - в таблице отчёта не перечислены отдельной строкой `latent_plan_transfer` и некоторые вспомогательные леммы (`run_append`, `traceEq_*`), хотя они есть в Lean и упомянуты в списке аксиом; это не искажает содержание;
   - `separate_copies_counterexample` в Lean принимает точку `x : X`, поэтому формулировка «любой мир» в таблице неявно предполагает выбранную точку (непустоту мира) — для пустого `X` утверждение о различии кодов в `x` просто не формулируется;
   - `factor_trace_invariant_iso` содержит избыточную третью конъюнкту о попадании в образ, что безвредно.
5. **Нюанс про `factor_universal`.** Теорема даёт сюръекцию из **образа** кодировки (`CodeImage code`), а не тотальное отображение из всего `Z`; отчёт это корректно оговаривает в таблице и тексте, поэтому замечание только для точности чтения.

## Итог

Критерии приёмки по компиляции, отсутствию `sorry`/`admit`/пользовательских аксиом и стандартным зависимостям выполнены; ключевые теоремы и контрпримеры проверены независимо, отчёт в основном точно соответствует Lean-коду. Вердикт: **`пропустить`**; замечания 1–3 желательно устранить или явно зафиксировать при подготовке публикации, они не затрагивают корректность доказательств.
