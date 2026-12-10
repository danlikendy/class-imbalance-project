# class-imbalance-project

ВКР: **Разработка предметно-ориентированных подходов к задачам с дисбалансом классов**.

Текст работы ведётся в Google Doc:  
https://docs.google.com/document/d/1MJsiNSS40Awlf-u8cwWGXgz5fwjttnRmHw5xBRmPG-w/edit

Метод: **ImbHarness** — поиск cost-aware стратегии (веса, перевыборка на train, порог) при дисбалансе. LLM заявки не классифицирует. Обоснование выбора: `docs/research/imbalance-solutions-2026.md`.

**Автор:** Цыганцов Артём Сергеевич, МО26-1м, ОП «Инженер машинного обучения», Финансовый университет.  
**Научный руководитель:** д.т.н., проф. Емельянов Виталий Александрович.

## Что уже считается

`python -m imbharness.cli` — синтетика с меткой времени: логистическая регрессия, веса, undersample/oversample, порог по цене и по F1, одна оценка будущего среза.

Открытые таблицы, без даты заявки, разрез стратифицированный 60/20/20:

```bash
python -m imbharness.cli --dataset giveme \
  --resamples none,undersample,oversample,smote \
  --out results/giveme.json

python -m imbharness.cli --dataset credit-g \
  --models logit,catboost \
  --resamples none,undersample,oversample,smote \
  --out results/credit-g.json
```

Give Me Some Credit — обучающая часть Kaggle, файл OpenML 45577. Немецкий кредит — OpenML 31 (`credit-g`). На большой таблице в этом прогоне только логистическая регрессия. CatBoost проходит ту же сетку на `credit-g`. Калибровки и языковой модели в прогоне нет. При равной цене на проверке остаётся настройка без копирования строк.

## Состав

| Путь | Что это |
|---|---|
| `imbharness/` | Runner и спецификация стоимости |
| `docs/research/` | Ресерч, из которого выбран метод |
| `docs/reference/` | Методичка кафедры по ВКР |
