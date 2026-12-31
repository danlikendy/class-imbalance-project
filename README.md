# Class Imbalance Lab

**When does class weighting leave a classifier unchanged?** For binary labels, the balanced weight of class *c* is *n / (2 n_c)*. Equal class counts give unit weights. With the same training rows and solver settings, the weighted and unweighted objectives coincide. Changing the sampled rows can still change the model.

[Experiment](examples/balanced.py) · [Paired results](results/balanced.csv) · [Leakage control](results/leakage.csv) · [Calibration and thresholds](results/risk.csv)

Across 30 seeds on each of two datasets, all **120 fully balanced pairs** had zero recorded differences in parameters, probabilities and threshold decisions. This is an empirical check of a known identity. It says nothing about which sampling method generalizes best.

### Can a model appear predictive on random labels?

Mean balanced accuracy over ten seeds, using 1-nearest neighbour on noise:

| Resampler | Before splitting | Inside each training fold |
|---|---:|---:|
| RandomOverSampler | 0.967 | 0.500 |
| SMOTE | 0.905 | 0.501 |

Resampling before splitting also changes the validation population. The contrast illustrates a broken evaluation protocol. It does not estimate bias on real data.

### Reproduce

Use Python 3.12 and the commands below. The paired experiment needs no external dataset. The additional risk experiment uses a separate requirements file and overwrites its result CSVs. The Russian sections document the controls, data splits and measurement limits.

## Эксперимент с весами классов

Эксперимент с логистической регрессией в scikit-learn. Проверяем, как меняются коэффициенты, вероятности и решения при включении `class_weight="balanced"` после случайного ресемплинга.

## Запуск

Проверено на Python 3.12.16. Данные входят в scikit-learn или генерируются локально.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.balanced --seeds 1
python -m examples.balanced > run.csv
```

В PowerShell окружение активируется командой `.venv\Scripts\Activate.ps1`.

## Что проверяет эксперимент

[Скрипт](examples/balanced.py) перебирает три способа подготовки данных и два значения `class_weight`. Внутри каждой пары обе модели получают одни и те же строки в одном порядке. Скрипт проверяет все 15 пар из шести моделей по коэффициентам, свободному члену и вероятностям на валидации. Абсолютный допуск равен 1e-12, относительный равен нулю.

| Режим | Что происходит с обучающими данными | Изменилось решений из 800 при seed=0 на синтетике |
|---|---|---:|
| none | Исходные строки | 182 |
| undersample | Сокращаем класс 0 до размера класса 1 | 0 |
| oversample | Повторяем объекты класса 1 до размера класса 0 | 0 |
| partial | Контроль с отношением 2 к 1 | 98 |
| other_seed | Контроль со сменой подвыборки класса 0 при равном числе объектов обоих классов | 51 |

[Результаты](results/balanced.csv) содержат 300 парных сравнений. Для каждого seed от 0 до 29 создаётся новая синтетическая выборка (2400 строк для обучения, 800 для валидации, 800 отложены) и новое стратифицированное разбиение одного набора Digits (цифра 9 против остальных, 1257 и 540 строк). Последние два режима служат контролем и в шесть конфигураций не входят.

`n0` и `n1` задают численность классов на входе в fit, `w0` и `w1` показывают автоматические веса. `max_param_diff` и `max_prob_diff` содержат максимальные абсолютные разности параметров и вероятностей класса 1. `flips` считает изменения решения при пороге 0,5.

Во всех 60 запусках получились четыре разные модели. После выравнивания численности классов оба автоматических веса равны единице. Сам ресемплинг меняет состав данных. Эксперимент не определяет лучший способ обучения.

## Поиск порога

`python -m imbharness.cli` отдельно запускает все шесть конфигураций на синтетических данных, выбирает порог по минимуму 5 × FN + FP на валидации и оценивает выбранную модель на отложенных данных. Стоимости условные. Параметры заданы в [Spec](imbharness/spec.py) и [CLI](imbharness/cli.py).

## Порог, калибровка и утечка данных

Запуск в отдельном окружении Python 3.12 под Linux из корня проекта (перезаписывает два CSV с результатами).

```bash
python -m pip install -r requirements-risk.txt
python -m examples.risk
python -m examples.report
```

[Код](examples/risk.py) и [200 оценок](results/risk.csv). На каждом из 10 seed все 20 вариантов используют одни данные. Генератор создаёт 6000 строк с 16 признаками, долей положительных около 6% с учётом шума. Четыре непересекающиеся части в исходном порядке:

* 3000 строк для стандартизации и обучения. Сравниваем исходную выборку, встроенные веса классов, RandomOverSampler, RandomUnderSampler и SMOTE. Алгоритмы используют собственную реализацию весов.
* 900 для логистической калибровки по логиту вероятности с отсечением на 1e-8 и 1−1e-8.
* 900 для выбора порога по исходным оценкам. Минимизируем 5 FN + FP при recall ≥ 0,75. При равенстве берём наибольший допустимый порог.
* 1200 для финальной оценки. half_cost и half_recall относятся к порогу 0,5. mean_p и mean_cal сравниваются с prevalence. brier и calibrated содержат ошибку Брайера до и после калибровки. AP измеряет качество ранжирования. hit в отчёте показывает долю запусков, где выполнено ограничение.

Время ms включает ресемплинг и fit без стандартизации, создания модели, прогнозов и калибровки. Потоки ограничены одним для обучения. Память измеряется через psutil каждые 2 мс и на границах замера. rss_mib отражает наблюдаемый пик всего процесса, growth_mib – прирост относительно старта. Порядок запусков фиксирован, процесс общий, библиотеки повторно используют выделенную память. Краткие пики можно пропустить. Эти числа зависят от машины и не измеряют размер модели.

[Отрицательный контроль](results/leakage.csv) использует независимые шумовые признаки и случайные метки, 100 положительных из 2000. Сравниваем 1-NN на пяти стратифицированных фолдах с ресемплингом до разделения и внутри обучающей части каждого фолда. В ошибочном варианте меняется и валидационный набор. Сравнение демонстрирует сбой протокола, а не величину смещения на прикладных данных.

Все стоимости условные. Результаты описывают генератор и фиксированные параметры, без оптимизации гиперпараметров. Сценарии внутри одного seed зависимы.

Дополнительный анализ после первого просмотра результатов повторяет выбор порога на тех же данных с ограничением 0,85 на валидации. Поля guard_* показывают тест при этом пороге. Цель на тесте остаётся 0,75. Это анализ чувствительности, для подтверждения выбранного запаса нужны новые данные.
