# Ресерч: что делать в проекте по дисбалансу классов

**Дата:** 12 ноября 2026  
**Контекст работы:** ВКР «Разработка предметно-ориентированных подходов к задачам с дисбалансом классов» (кредитный скоринг как основной домен; открытые данные обязательно, банк — если дадут).  
**Цель файла:** не «обзор ради обзора», а выбор **одного конкретного решения**, которое можно защитить, закодить и сравнить с baseline.

---

## 1. Зачем этот документ

Сейчас в тексте ВКР решение звучит как «предметно-ориентированный подход»: resampling + cost-sensitive + калибровка порога + MLOps. Это связка известных приёмов, а не метод.

После просмотра обзоров 2024–2026 и свежих работ по агентам/harness становится ясно:

1. Новых SMOTE уже слишком много; ещё один вариант resampling **не новость**.
2. В кредите выигрыш чаще даёт не синтез строк, а **стоимость ошибок и порог**.
3. LLM **как классификатор таблиц** при дисбалансе обычно проигрывает AutoML и бустингу.
4. LLM **как инженер пайплайна** (агент + harness + поиск по экспериментам) — живая линия 2025–2026, но почти никто не заточил её именно под дисбаланс + кредитную экономику.

Ниже: ландшафт → 10 конкретных решений → сужение → одно выбранное.

---

## 2. Что говорит литература 2024–2026

### 2.1. Обзоры (обязательный фон главы 1)

| Работа | Год | Что важно для нас |
|---|---|---|
| Chen et al., *A survey on imbalanced learning* (Artif. Intell. Review) | 2024 | Классическая таксономия: data-level / algorithm-level / hybrid / ensembles / streams / long-tail. Cost-sensitive — отдельная ветка, не «ещё resampling». |
| De Alvis & Seneviratne, *Survey of Deep Long-Tail Classification* | 2024 | Deep long-tail в основном **картинки**. На табличный скоринг переносится слабо. |
| Zhang et al., *A Comprehensive Survey on Imbalanced Data Learning*, arXiv:2502.08960 | 2025 (v3: сен 2025) | Самый полный свежий обзор. Подчёркивает разрыв «академический IR vs промышленный drift + стоимость». |
| *A Systematic Review on Long-Tailed Learning*, IEEE TNNLS | 2025 | Таксономия из 8 осей (balancing, architecture, logits, loss, post-hoc…). Long-tail ≠ бинарный дефолт: у нас 2 класса, не 1000 хвостов. |
| *Class-Imbalance Learning Through the Lens of Class Priors and Data Distributions*, Appl. Sci. 16(20):10308 | 2026 | **Самая полезная рамка.** Делит вмешательства на: (a) меняют частоты классов, (b) меняют class-conditional распределение, (c) меняют objective / границу / калибровку, (d) учитывают train≠deploy. Шесть типичных провалов — см. ниже. |

### 2.2. Шесть провалов, которые нельзя повторить в экспериментах

По обзору 2026 (priors + distributions):

1. **Prior distortion** — resampling ломает реальный prior, вероятности перестают быть калиброваны.
2. **Synthetic overlap** — SMOTE/GAN клеят точки в зону пересечения классов.
3. **Minority-noise amplification** — редкий класс шумный, синтез размножает выбросы.
4. **Unreliable high-dimensional neighborhoods** — kNN-SMOTE в широких таблицах (TabReD: сотни фичей) бессмысленен.
5. **Miscalibration** — F1-порог на кривых, которые нельзя интерпретировать как риск дефолта.
6. **Evaluation leakage** — resampling / синтез / подбор порога на test; random split вместо temporal.

Практический вывод для ВКР: **протокол оценки — часть метода**, не «приложение».

### 2.3. Resampling в 2024–2026: не умирает, но и не ядро

- Sakho, Malherbe, Scornet, arXiv:2402.03819 (ред. 17.03.2026): при дефолтном K SMOTE **асимптотически копирует** меньшинство; плотность у границы support падает. На 13 табличных наборах **«ничего не делать» конкурентоспособно** с LightGBM, настроенным случайным лесом и логистической регрессией.
- Когда IR искусственно раздувают, лучше ведёт себя модификация вроде Multivariate Gaussian SMOTE, а не глубокая генерация.
- VAE/GAN/diffusion (CTVAE 2025, Diffusion-GAN oversampling TKDE 2025) выигрывают на сложных плотностях и достаточном объёме. На малых кредитных выборках часто проигрывают SMOTE или no-resample.
- Сравнительное исследование 2026 (Electronics): на Bank Marketing SMOTE дал лучший recall меньшинства, Gaussian Copula — лучшую fidelity; CTGAN/TVAE при дефолтных настройках слабее. **Fidelity ≠ качество классификации** (корреляция около −0.30).

Вывод: resampling — **baseline и абляция**, не диссертационный вклад.

### 2.4. Кредит: стоимость, не F1

Свежие работы прямо говорят «from scores to decisions»:

- *A novel financial performance metric (FPM)* (Ann. Oper. Res., 2025): class-independent матрица недооценивает деньги. Example-dependent стоимость FN/FP по продукту (кредитная карта vs ипотека) меняет выбор модели. CSEDCM может **занижать** стоимость ложных прогнозов на порядки относительно FPM.
- Instance-dependent cost-sensitive LR/NN для дефолта (Research in Int. Business and Finance, 2024): своя стоимость на объект + свой порог.
- ECS-SDE (2025): example-dependent cost + TabNet + селективный ансамбль. Сильнее CCS (одна цена на весь класс), но тяжелее воспроизвести и объяснить.
- *From Scores to Decisions* (2025): XGBoost + калибровка + порог при \(C_{FN}=5 C_{FP}\). Сдвиг порога logit с 0.5 до 0.2 поднимает recall с ~17% до ~78%. Это ровно тот эффект, который должен быть в главе 3.
- Flexible multi-class cost-sensitive thresholding (Adv. Data Analysis and Classification, 2025): порог/отказ («doubt») при стоимости анализа заявки.

Вывод: для скоринга **ядро — score + порог + деньги**, модель — средство получить ranking.

### 2.5. Tabular foundation models (TabPFN и родственники)

- TabPFN v2 в «открытой среде» (arXiv:2505.16226): силён на малых, относительно сбалансированных, covariate-shift задачах. На промышленных таблицах GBDT всё ещё чаще лучше.
- *Beyond Rebalancing* (arXiv:2509.07605): без resampling TabPFN и бустинг держатся при сильном IR лучше классики.
- *Correcting Class Imbalance in PFNs* (arXiv:2605.21742, 2026): loss-reweighting для in-context PFN нельзя; работают **thresholding** и **majority downsampling**. Синтетический oversampling портит ICL-контекст.
- Документация Prior Labs: `balance_probabilities=True` улучшает balanced accuracy, портит logloss (сдвиг prior).
- Клинический эмпирик 2026 (Sci. Rep.): TabPFN/TabICL vs XGBoost — победитель **зависит от датасета**. Универсального короля нет.

Вывод: TabPFN — сильный **конкурент/baseline на малых таблицах**, не замена банковскому бустингу на сотнях тысяч строк.

### 2.6. LLM как генератор меньшинства

- Prompting LLM для синтетических minority-строк (arXiv:2404.12404): CSV + явный баланс классов + mapping переменных улучшает sensitivity. GReaT/TabDDPM часто дают высокую specificity и **провал по чувствительности**.
- GReaT / TabuLa / REaLTabFormer — генерация таблиц текстом; TabuLa быстрее GReaT.
- *In-Context Bias Propagation* (arXiv:2506.09630): даже слабый перекос few-shot примеров **размножается** в синтетике. Для дисбаланса это критично: LLM усиливает тот prior, который видит.
- На реальном кредите: риск регулятора (синтетический клиент) + leakage схемы признаков.

Вывод: интересный абляционный baseline, опасный как основной вклад.

### 2.7. LLM-агенты и AutoML на таблицах (2025–2026)

| Система | Что делает | Отношение к дисбалансу |
|---|---|---|
| LightAutoDS-Tab (arXiv:2507.13413, Сбер) | LLM пишет ранний код пайплайна + оркеструет несколько AutoML | Общий tabular AutoML, не cost/IR |
| SAGE-Loop (arXiv:2609.12455) | Closed-loop trial-and-correction + адаптивный ансамбль | Надёжность пайплайна, не экономика ошибок |
| FMM-Agent (Frontiers of Eng. Mgmt, 2026) | LLM эволюционирует **признаки** в meta-model space; скорит relevance + стабильность распределения | **Прямо про industrial imbalance**: растут balanced accuracy, G-mean, recall меньшинства |
| MALLM vs AutoML (ACL Findings 2026) | Мультиагентный LLM-классификатор vs AutoGluon/H2O/MLJAR | На post-cutoff данных LLM **проигрывает**. TABLET схлопывается в majority (высокий accuracy, нулевой recall редкого класса). Калибровка у AutoML лучше |
| AIDE + MLE-bench (OpenAI, 2024–2025) | Дерево поиска Draft / Debug / Improve по Kaggle | Общий ML-engineering, метрика — leaderboard, не cost |
| AIRA-dojo / AIRA² (Meta, 2025–2026) | Harness: operators × search (Greedy/MCTS/Evo), hidden-consistent eval | Показывает, что **качество сигнала оценки** важнее «ещё одного агента» |
| *How Much of a Harness Does a Strong Agent Need?* (arXiv:2609.40303) | На MLE-bench сильный coding-агент с bash ≈ сложный multi-agent harness | Нельзя продавать «оркестратор из 7 агентов» как новизну. Новизна — **операторы и метрика**, не число ролей |

Ключевой факт: **агент, который сам предсказывает дефолт по строке, — плохая идея.**  
Агент, который **ищет конфигурацию** (веса, порог, resampling, модель) под метрику стоимости — пустая ниша, если операторы заточены под дисбаланс.

FMM-Agent ближе всех, но бьёт в **feature evolution**, не в decision rule / cost threshold / leakage-free protocol.

### 2.8. Протокол данных: TabReD

TabReD (ICLR 2025, Rubachev et al., arXiv:2406.19380): 8 промышленных таблиц, **time-based split**, богатый feature set. Ранжирование методов на random split ≠ temporal split. GBDT и простые MLP выигрывают чаще «модных» tabular DL.

Для ВКР это готовый внешний тест устойчивости. Кредитный домен дополняем Give Me Some Credit / Home Credit / аналогами; банк — опционально тем же протоколом.

### 2.9. Post-hoc границы (logit adjustment)

Additive/multiplicative logit adjustment (Menon 2020 → MLA, ICLR 2025) и Prior2Posterior (2024/25): поправить prior **после** обучения, не ломая фичи. На vision long-tail это SOTA-ветка. На бинарном скоринге это почти то же, что **сдвиг порога / сдвиг logit на \(\log(N_+/N_-)\)** плюс калибровка.

Не стоит делать из этого «глубокую теорию нейроколлапса» — для двух классов достаточно cost-consistent threshold (Elkan).

---

## 3. Десять конкретных решений

Каждое сформулировано как продукт: вход → выход → чем бьём baseline → риск.

### R1. Cost-aware threshold на GBDT

**Что:** CatBoost/XGBoost (+ class weights) → калибровка вероятностей → порог \(t^*\) минимизирует \(C_{FN}\mathrm{FN}+C_{FP}\mathrm{FP}\) на temporal validation при ограничении (max FPR / min recall).

**Почему живое:** FPM 2025, From Scores to Decisions 2025, Elkan 2001.

**Риск:** научная новизна слабая («правильно применили известное»). Для магистратуры ок, для «вау» мало.

### R2. Example-dependent cost-sensitive модель

**Что:** стоимость зависит от суммы кредита / LGD / PD×EAD. Свой порог на объект. Ансамбль в духе ECS-SDE.

**Риск:** без реальных сумм кредита на открытых данных приходится **симулировать** деньги (как в FPM). Легко обвинить в искусственности. Сложный код.

### R3. Политика выбора resampling (meta-method)

**Что:** по IR, overlap, размерности, PSI выбираем none / undersample / SMOTE / weights. Матрицы выбора из обзора 2026.

**Риск:** на 4–6 датасетах «адаптивность» неотличима от шума. Авторы 2402.03819 уже показали, что none часто достаточно.

### R4. Генеративный oversampling (CTVAE / diffusion-GAN)

**Что:** синтез меньшинства глубокой моделью, затем бустинг.

**Риск:** SOTA-гонки на KEEL-датасетах; на широких промышленных таблицах и маленьком minority — overlap и compute. Слабо бьётся с формулировкой «предметно-ориентированный».

### R5. LLM-синтез minority-строк

**Что:** few-shot/CSV prompting или GReaT/TabuLa, докидываем дефолты, учим бустинг.

**Риск:** bias propagation; регуляторика; дорого; на post-cutoff/уникальных схемах фичей качество падает. Хороший **раздел сравнения**, плохой единственный вклад.

### R6. TabPFN + thresholding / majority downsample

**Что:** foundation model как скорер, порог или downsample вместо SMOTE.

**Риск:** лимит строк; на TabReD-масштабе может не влезть. «Взяли TabPFN» — чужой метод. Имеет смысл как **обязательный современный baseline**.

### R7. Logit adjustment / Prior2Posterior на табличном скорере

**Что:** пост-хок сдвиг границы под целевой prior или cost ratio.

**Риск:** для бинарного случая почти совпадает с R1. Трудно объяснить, чем это не «подобрали порог».

### R8. AutoGluon/H2O «из коробки» под PR-AUC / balanced metrics

**Что:** промышленный AutoML, метрика не accuracy.

**Риск:** ACL 2026 показывает, что это очень сильный baseline. Как «наш метод» не защищается. Нужен как оппонент агенту.

### R9. Мультиагентный LLM-классификатор (строка → дефолт)

**Что:** агенты-аналитики смотрят заявку и голосуют.

**Риск:** прямо опровергается ACL Findings 2026: majority collapse, плохая калибровка, memorization на старых бенчмарках. **Не делаем.**

### R10. Imbalance-MLE Harness: агент ищет стратегию борьбы с дисбалансом, а не предсказывает класс

**Что:** coding/research-агент в узком harness (не 7 ролей «для красоты»). Пространство поиска — **операторы дисбаланса**. Награда — **ожидаемые потери + ограничение**, не Kaggle-accuracy. Классификатор внутри — GBDT/TabPFN (R1/R6), не LLM.

Это пересечение:

- AIDE/AIRA (поиск по коду/конфигам, Draft–Debug–Improve);
- выводы *How Much Harness* (не раздувать оркестратор);
- FMM-Agent (агент помогает при industrial IR, но у них фичи, у нас — **decision pipeline**);
- LightAutoDS-Tab (LLM+AutoML), но метрика и операторы — **кредитный cost + temporal split**;
- обзор 2026 (диагностика prior/overlap/drift → выбор вмешательства).

**Почему это не «просто AutoML»:** AutoGluon не знает \(C_{FN}, C_{FP}\), не обязан соблюдать leakage-free resampling, не логирует *почему* выбран undersample vs threshold. Harness делает **явный поиск по предметным операторам** с воспроизводимым логом.

---

## 4. Сведение: от 10 к 3, затем к 1

Критерии (ВКР + реалистичный объём + ваш интерес к агентам):

| ID | Защищаемость | Реализуемость без банка | Новизна 2026 | Связь с «предметностью» | Интерес (агенты) |
|---|---|---|---|---|---|
| R1 | высокая | высокая | низкая | высокая | нет |
| R2 | средняя | средняя (симуляция денег) | средняя | очень высокая | нет |
| R3 | средняя | высокая | низкая | средняя | нет |
| R4 | низкая | средняя | низкая (много клонов) | низкая | нет |
| R5 | низкая | средняя | средняя | низкая | частично |
| R6 | средняя | высокая на малых таблицах | средняя | низкая | нет |
| R7 | средняя | высокая | низкая на 2 классах | средняя | нет |
| R8 | низкая как «наш метод» | высокая | нет | низкая | нет |
| R9 | провал по литературе | — | — | — | да, но вредно |
| R10 | высокая, если узко | высокая | высокая (дыра в литературе) | высокая (cost-операторы) | **да** |

**Финал тройки:** R1, R6 (как baseline), R10 (как метод).

**Выбор: R10, внутри которого обязательный цикл — R1, а R6/R8 — соперники.**

Иначе агент будет «махать руками» по всему sklearn. Harness без cost-threshold внутри — пустой AIDE. Threshold без harness — вчерашний pipeline, который вам уже казался размытым.

---

## 5. Выбранное решение (конкретно)

### Название рабочего продукта

**ImbHarness** — harness для агентного поиска **cost-aware стратегии** на задачах классификации с дисбалансом (кредитный дефолт).

Не путать с:

- LLM-скорингом заявки;
- универсальным Kaggle-агентом MLE-bench;
- очередным SMOTE.

### Одна фраза для защиты

> Мы не предлагаем новый алгоритм синтеза меньшинства. Мы предлагаем агентный контур поиска, который по диагностике дисбаланса и стоимости ошибок кредита выбирает и калибрует стратегию (веса / resampling / порог / модель) и проверяет её на будущем периоде времени без утечки.

### Вход

1. Таблица с меткой дефолта и **временем** (для split).
2. Предметная спецификация:
   - \(C_{FN}, C_{FP}\) (класс-зависимые; example-dependent — опциональное расширение);
   - ограничение продукта: например \(\mathrm{FPR} \le \alpha\) или \(\mathrm{recall} \ge \beta\).
3. Бюджет поиска: число trial / лимит минут.
4. Разрешённые операторы (закрытый список, не «любой код»).

### Выход

1. Лучшая **конфигурация**: модель + гиперпараметры + правило порога.
2. Лог поиска (как в AIDE: дерево Draft/Debug/Improve).
3. Отчёт: PR-AUC, ROC-AUC, recall@fixed precision, ожидаемые потери на **temporal test** (порог заморожен после val).
4. Диагноз датасета: IR, overlap proxy, PSI/drift train→test, калибровка.

### Операторы (это и есть «метод», не роли агентов)

Минимальный набор, иначе повторим вывод 2609.40303 «harness не нужен»:

| Оператор | Что меняет | Зачем |
|---|---|---|
| `diagnose` | ничего; пишет карточку данных | prior, overlap, drift, размер minority |
| `set_weights` | `class_weights` / `scale_pos_weight` | algorithm-level imbalance |
| `set_resample` | none / random undersample / SMOTE (только train) | data-level; часто проигрывает none |
| `fit_model` | logit / CatBoost / (опц.) TabPFN | скорер, не LLM |
| `calibrate` | Platt/isotonic на val | вероятности для стоимости |
| `tune_threshold` | \(t^*\) по expected cost + constraint | предметное ядро |
| `debug_leakage` | запрет resample/threshold на test | против failure #6 |
| `improve` | локальный шаг (вес↑, порог↓, смена модели) | AIDE-Improve |

Поиск: **жадный AIDE** (один лучший trial → Improve/Debug). MCTS не нужен в первой версии.

Награда trial:

\[
J = \underbrace{C_{FN}\mathrm{FN}_{val} + C_{FP}\mathrm{FP}_{val}}_{\text{ожидаемые потери}} + \lambda\cdot\mathrm{Penalty}(\text{нарушение ограничения}).
\]

Test считается **один раз** для выбранной конфигурации (как hidden-consistent eval в AIRA²: не крутить test в поиске).

### Архитектура (простая)

```
spec.yaml  →  Harness
               ├─ Diagnose
               ├─ Search loop (LLM предлагает следующий оператор/конфиг)
               │    └─ Runner: train on past, score on val
               ├─ Freeze best
               └─ Evaluate on future split → report.json
```

LLM **не видит test**. LLM **не классифицирует строки**. LLM предлагает следующий шаг из списка операторов, читая диагноз и историю \(J\).

Это согласуется с 2609.40303: сложный multi-agent оркестратор не обязателен; нужен сильный backbone + **правильный scorer и ограничения**.

### Чем это «борьба с дисбалансом», а не «поиграли в агентов»

Дисбаланс ломает три места: обучение, порог, оценку. Harness закрывает все три **явно**:

1. Обучение — веса/resampling только если диагноз сказал, что minority support позволяет.
2. Порог — оптимизация под FN/FP кредита, не под F1.
3. Оценка — temporal split, запрет leakage, сравнение с «человек зафиксировал CatBoost+F1».

Агент нужен, потому что пространство комбинаций (IR × overlap × drift × cost ratio × модель) **не имеет универсального победителя** — это прямо пишут обзоры 2024–2026 и TabReD. Вклад — не «LLM умнее XGBoost», а **воспроизводимый поиск стратегии под предметную метрику**.

### Обязательные соперники в главе 3

1. CatBoost, порог 0.5.
2. CatBoost, порог max F1.
3. CatBoost + SMOTE, порог F1.
4. CatBoost + weights, порог F1.
5. **R1 вручную** (вы сами подобрали веса и cost-threshold без агента) — чтобы показать, что harness не хуже эксперта и стабильнее на нескольких датасетах.
6. AutoGluon (R8) и TabPFN (R6), если размер позволяет.
7. ImbHarness (поиск).

Гипотеза, которую можно подтвердить или честно опровергнуть:

> На наборе кредитных/TabReD задач агентный поиск с cost-scorer снижает ожидаемые потери на temporal test относительно F1-пайплайна и не хуже ручного R1, при этом конфиг выбирается автоматически по диагнозу.

Если harness ≈ ручной R1 — это всё равно результат: автоматизация предметного протокола. Если хуже — в диссертации честно пишем границы (как AIRA: виноват шум val, overfitting поиска).

### Данные

- Обязательно: ≥2 кредитных открытых набора + ≥1 задача TabReD с temporal split.
- Банк: тот же spec.yaml. Не блокер.
- Не тащить GraphLand в ядро.

### Что сознательно не обещаем

- Мультиагентный «комитет» из аналитика/риск-офицера/кодера.
- LLM-предсказание дефолта.
- Новый SMOTE.
- Fairness, bandits, tabular FM как основной метод.
- Обязательные данные партнёра.

---

## 6. План работ (чтобы файл кончался действием)

1. Зафиксировать spec: метрики, cost ratio по умолчанию \(C_{FN}:C_{FP}=5:1\) (как в нескольких кредитных papers; чувствительность 2:1 и 10:1).
2. Написать **без LLM** runner операторов (это уже воспроизводимый experimental complex главы 2).
3. Навесить агента: один цикл Propose → Run → Log → Improve (OpenAI-совместимый API / любой backbone).
4. Сравнить с таблицей соперников на 3 датасетах.
5. Перенести формулировку метода в `parts/Chapter2.tex`; обзор — в главу 1 из этого файла.

Минимально жизнеспособный вклад существует уже на шаге 2 (R1+протокол). Агент — надстройка, которая делает работу современной и совпадает с вашим интересом к harness.

---

## 7. Источники

### Обзоры и рамки выбора метода

1. Chen W. et al. A survey on imbalanced learning: latest research, applications and future directions. *Artificial Intelligence Review*, 2024. https://doi.org/10.1007/s10462-024-10759-6
2. Zhang et al. A Comprehensive Survey on Imbalanced Data Learning. arXiv:2502.08960, 2025. https://arxiv.org/abs/2502.08960
3. A Systematic Review on Long-Tailed Learning. *IEEE TNNLS*, 2025. https://doi.org/10.1109/tnnls.2025.3539314
4. Class-Imbalance Learning Through the Lens of Class Priors and Data Distributions. *Applied Sciences*, 16(20):10308, 2026. https://doi.org/10.3390/app162010308
5. De Alvis C., Seneviratne S. A Survey of Deep Long-Tail Classification Advancements. arXiv:2404.15593, 2024. https://arxiv.org/abs/2404.15593

### Данные, split, промышленные таблицы

6. Rubachev I. et al. TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks. ICLR 2025. arXiv:2406.19380. https://arxiv.org/abs/2406.19380  
   Репозиторий: https://github.com/yandex-research/tabred
7. Lemaître G., Nogueira F., Aridas C. Imbalanced-learn. *JMLR*, 2017. (инструмент baseline)

### Resampling и генерация

8. Sakho A., Malherbe E., Scornet E. Do We Need Rebalancing Strategies? A Theoretical and Empirical Study around SMOTE and Its Variants. arXiv:2402.03819, 2024, ред. 17.03.2026. https://arxiv.org/abs/2402.03819
9. CTVAE: Contrastive Tabular VAE for imbalance data. *KAIS*, 2025. https://doi.org/10.1007/s10115-025-02377-7
10. Improving SMOTE via fusing conditional VAE. *Applied Intelligence*, 2025. https://doi.org/10.1007/s10489-025-06692-y
11. Diffusion GAN-Based Oversampling for Imbalanced Tabular Data. *IEEE TKDE*, 2025. https://doi.org/10.1109/tkde.2025.3639433
12. Synthetic Data Augmentation for Imbalanced Tabular Data: A Comparative Study. *Electronics*, 2026. https://doi.org/10.3390/electronics15040883
13. Exploring Prompting Methods for Mitigating Class Imbalance through Synthetic Data Generation with LLMs. arXiv:2404.12404. https://arxiv.org/abs/2404.12404
14. Zhao Z. et al. TabuLa: Harnessing Language Models for Tabular Data Synthesis. arXiv:2310.12746. https://arxiv.org/abs/2310.12746
15. In-Context Bias Propagation in LLM-Based Tabular Data Generation. arXiv:2506.09630, 2025. https://arxiv.org/abs/2506.09630

### Cost-sensitive кредит и пороги

16. Elkan C. The Foundations of Cost-Sensitive Learning. IJCAI, 2001. (классика порога)
17. A novel financial performance metric to minimize misclassification costs. *Annals of Operations Research*, 2025. https://doi.org/10.1007/s10479-025-06514-x
18. Instance-dependent misclassification cost-sensitive learning for default prediction. *Research in International Business and Finance*, 2024.
19. Example-dependent cost-sensitive selective deep ensemble (ECS-SDE). 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC11836470/
20. From Scores to Decisions: LR vs RF vs XGBoost, calibrated cost-sensitive default prediction. 2025. https://doi.org/10.54254/2754-1169/2025.bl29296
21. Flexible multi-class cost-sensitive thresholding. *ADAC*, 2025. https://doi.org/10.1007/s11634-025-00651-8

### TabPFN / foundation tabular

22. Realistic Evaluation of TabPFN v2 in Open Environments. arXiv:2505.16226. https://arxiv.org/abs/2505.16226
23. Beyond Rebalancing: Benchmarking Binary Classifiers Under Class Imbalance Without Rebalancing. arXiv:2509.07605. https://arxiv.org/abs/2509.07605
24. Correcting Class Imbalance in Prior-Data Fitted Networks. arXiv:2605.21742, 2026. https://arxiv.org/abs/2605.21742
25. Prior Labs docs: handling imbalanced data (`balance_probabilities`, majority downsample). https://docs.priorlabs.ai/improving-performance/model-parameters
26. Empirical study of robustness on imbalanced clinical tabular data (TabPFN, TabICL, XGBoost). *Scientific Reports*, 2026. https://doi.org/10.1038/s41598-026-56413-9

### Logit adjustment (для главы 1, не ядро)

27. Menon A. et al. Long-tail learning via logit adjustment. 2020.
28. Multiplicative Logit Adjustment… ICLR 2025. arXiv:2409.17582. https://arxiv.org/abs/2409.17582
29. Prior2Posterior: Model Prior Correction for Long-Tailed Learning. arXiv:2412.16540. https://arxiv.org/abs/2412.16540

### Агенты, harness, AutoML

30. Chan J. et al. MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering. OpenAI, 2024. https://openai.com/index/mle-bench/
31. AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench (AIRA-dojo). arXiv:2507.02554, 2025. https://arxiv.org/abs/2507.02554  
    Код: https://github.com/facebookresearch/aira-dojo
32. AIRA²: Overcoming Bottlenecks in AI Research Agents. arXiv:2603.26499, 2026. https://arxiv.org/abs/2603.26499
33. How Much of a Harness Does a Strong Agent Need for Autonomous ML Engineering? arXiv:2609.40303, 2026. https://arxiv.org/abs/2609.40303
34. LightAutoDS-Tab: Multi-AutoML Agentic System for Tabular Data. arXiv:2507.13413, 2025. https://arxiv.org/abs/2507.13413  
    Код: https://github.com/sb-ai-lab/LADS
35. SAGE-Loop: Reliable Closed-Loop LLM-Driven AutoML. arXiv:2609.12455. https://arxiv.org/abs/2609.12455
36. FMM-Agent: Evolving feature meta-models for industrial imbalanced scenarios via LLMs. *Frontiers of Engineering Management*, 2026. https://doi.org/10.1007/s42524-026-6014-5
37. Generalization or Memorization? Multi-Agent vs. Baseline LLMs and AutoML Models for Tabular Classification. ACL Findings 2026. https://aclanthology.org/2026.findings-acl.1994.pdf
38. Inspect Evals: MLE-bench implementation. https://ukgovernmentbeis.github.io/inspect_evals/evals/mle_bench/index.html
39. DSPy Evaluate harness (метрика как то, что оптимайзер гоняет). https://dspy.ai/current/diving-deeper/metrics-and-evaluation/

### Классика, без которой нельзя писать главу 1

40. Chawla N. et al. SMOTE. *JAIR*, 2002.
41. He H., Garcia E. Learning from Imbalanced Data. *IEEE TKDE*, 2009.
42. Krawczyk B. Learning from imbalanced data: open challenges and future directions. 2016.
43. Prokhorenkova L. et al. CatBoost. NeurIPS, 2018.

---

## 8. Решение одной строкой

**Делаем ImbHarness (R10): узкий агентный harness, который ищет cost-aware стратегию (R1 внутри) против дисбаланса на кредитных таблицах с temporal split; LLM не классифицирует клиентов.**

Если позже окажется, что агент не даёт выигрыша над ручным R1, диссертация всё равно жива: тогда вклад — формализованный протокол + эмпирический отрицательный результат по агентному поиску, что тоже соответствует духу AIRA/MLE-bench. Основной путь — доказать выигрыш хотя бы в **автоматизации и стабильности выбора конфига** на нескольких задачах.
