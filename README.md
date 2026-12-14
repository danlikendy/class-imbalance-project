# class-imbalance-project

ВКР: **Разработка предметно-ориентированных подходов к задачам с дисбалансом классов**.

[ВКР в Google Docs](https://docs.google.com/document/d/1HdKnim0ANJns3NaAn67Wz5r-fPVBmTR48bM1Eyv4lhk/edit) · [План-задание](https://docs.google.com/document/d/13k9tKQYy-s30D_luBJKJzwAKWfrquSBicUBQALBZoPg/edit) · [Дорожная карта и регламенты](docs/reference/README.md)

Формат работы — ВКР как проект. Доступ к документам на Диске ограничен.

Метод: **ImbHarness** — поиск cost-aware стратегии (веса, перевыборка на train, порог) при дисбалансе. LLM заявки не классифицирует. Обоснование выбора: `docs/research/imbalance-solutions-2026.md`.

**Автор:** Цыганцов Артём Сергеевич, МО26-1м, ОП «Инженер машинного обучения», Финансовый университет.  
**Научный руководитель:** д.т.н., проф. Емельянов Виталий Александрович.

## Что уже считается

`python -m imbharness.cli` — runner без LLM на синтетике: диагноз, логистическая регрессия, веса, undersample/oversample, порог по стоимости и по F1, temporal split, одна оценка test.

CatBoost, SMOTE, калибровка и агентный поиск в runner пока не входят.

## Состав

| Путь | Что это |
|---|---|
| `imbharness/` | Runner и спецификация стоимости |
| `docs/research/` | Ресерч, из которого выбран метод |
| `docs/reference/` | Бланк плана-задания, методичка, сроки и ссылки на регламенты |
