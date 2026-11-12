# class-imbalance-project

ВКР: **Разработка предметно-ориентированных подходов к задачам с дисбалансом классов**.

Метод работы: **ImbHarness** - узкий harness поиска cost-aware стратегии (class weights / resampling на train / threshold) на credit scoring. LLM не классифицирует заявки. Выбор обоснован в `docs/research/imbalance-solutions-2026.md`.

**Автор:** Цыганцов Артём Сергеевич, МО26-1м, ОП «Инженер машинного обучения», Финансовый университет.

**Научный руководитель:** д.т.н., проф. Емельянов Виталий Александрович.

## Цель

Реализовать и сравнить ImbHarness с F1-pipeline и ручным cost-threshold на открытых таблицах и TabReD (temporal split).

## Состав

| Компонент | Описание |
|-----------|----------|
| `main.tex`, `parts/`, `include/` | Текст ВКР |
| `references.bib` | Библиография |
| `imbharness/` | Runner операторов (без LLM) |
| `docs/research/` | Ресерч и выбор метода |
| `docs/reference/` | Методичка, заявление |

PDF: `make` (XeLaTeX). Runner: `python -m imbharness.cli`.
