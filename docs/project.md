# Карта проекта

Тема ВКР: **Разработка предметно-ориентированных подходов к задачам с дисбалансом классов**.

Автор: Цыганцов Артём Сергеевич, группа МО26-1м, Финансовый университет. Руководитель: д.т.н., профессор Емельянов Виталий Александрович.

Этот файл фиксирует то, что обсуждалось в рабочих чатах и не должно снова теряться при смене агента.

## Что считается источником правды

| Что | Где |
|---|---|
| Рабочий текст ВКР | [Google Doc](https://docs.google.com/document/d/1HdKnim0ANJns3NaAn67Wz5r-fPVBmTR48bM1Eyv4lhk/edit) |
| Старый контур ВКР (не смешивать цифры) | [Google Doc](https://docs.google.com/document/d/1MJsiNSS40Awlf-u8cwWGXgz5fwjttnRmHw5xBRmPG-w/edit) |
| План-задание | [Google Doc](https://docs.google.com/document/d/13k9tKQYy-s30D_luBJKJzwAKWfrquSBicUBQALBZoPg/edit) |
| Семинар, слайды | [Google Slides](https://docs.google.com/presentation/d/1ZpW1jlzV_eQtNWndheezbo-7PaMDdMtHqKI260a-FA0/edit) |
| Семинар, записка на один лист | [Google Doc](https://docs.google.com/document/d/1J2JhAHnTvRzVG3QWecyRbnuSq_hVLp2uytie2GpyBAQ/edit) |
| Код и JSON прогонов | этот репозиторий |
| Правила набора текста | `.cursor/rules/vkr-writing.mdc` |
| Кафедральные бланки и сроки | [docs/reference](reference/README.md) |

Формулировки на слайдах и в записке берутся из рабочего текста ВКР, а не наоборот.

## Что делает ImbHarness

ImbHarness не ставит класс заявке. Класс ставит классификатор, в зафиксированных прогонах - логистическая регрессия. Обвязка выбирает веса, состав обучающей выборки и порог по цене ошибок на проверочной части и один раз считает потери на контрольной. Языковая модель, если появится, предлагает следующий шаг сетки, а не выдаёт «дефолт / не дефолт».

Цена пропуска события по умолчанию равна 5, цена ложной тревоги равна 1. Эти числа задаются до поиска и не подгоняются по контролю.

Порядок поиска описан в [protocol.md](protocol.md). Схема: [docs/figures/risunok-1-1-imbharness.png](figures/risunok-1-1-imbharness.png). Вариант со слайда 10 семинара: [docs/figures/risunok-1-imbharness-seminar.png](figures/risunok-1-imbharness-seminar.png).

## Что уже посчитано в git

1. Парный контроль `class_weight` после выравнивания классов: `examples/balanced.py`, `results/balanced.csv`. После undersample и oversample веса становятся единицами, модели совпадают. Это тождество, не метод.
2. Порог, калибровка и утечка на синтетике: `examples/risk.py`, `results/risk.csv`, `results/leakage.csv`.
3. Сетка ImbHarness на Give Me Some Credit и credit-g: `results/giveme.json`, `results/credit-g.json`. Один стратифицированный разрез 60/20/20, seed 0, \(C_{\mathrm{FN}}=5\), \(C_{\mathrm{FP}}=1\).
   - Give Me Some Credit: порог 0,61, потери на контроль 0,246 против 0,315 при пороге 0,5 и 0,247 при пороге по F1.
   - credit-g: порог по цене 0,31, потери 0,500; порог 0,5 дал 0,585; порог по F1 дал 0,465.
4. Синтетический CLI: `python -m imbharness.cli`.

Выигрыш совместного поиска весов и перевыборки перед настройкой одного порога **не установлен**. На семинаре и в заключении это нужно говорить прямо.

## Чего в git нет и нельзя дописывать от себя

- Полный `.docx` ВКР. Текст живёт в Google Docs.
- Дамп Lending Club. Если в рабочем документе есть временной разрез, цифры оттуда не копировать в README, пока в репозитории нет воспроизводимого JSON.
- Калибровка, CatBoost на Give Me Some Credit и агентный поиск как «уже сделанные» результаты.
- Формулы картинками: PNG `f-1-*.png` из старой ветки не возвращались.

## Документы на Диске

Папки:

- Семинар и копии: [ВКР и дисбаланс классов](https://drive.google.com/drive/folders/1_JLi7AiPG6D2QPSvZztoy8RyT8VRhomT)
- Рабочие Google Docs ВКР: [Voicaj](https://drive.google.com/drive/folders/1qnFtnE1cp__b26QdrumSY1p88Sxn9PSx)
- Кафедра: [документы и план-задание](https://drive.google.com/drive/folders/1XMxJL3pgvWPr1z-uWixruGEJ8xmtWuaG)

Доступ закрытый. Публичный репозиторий хранит только бланк, методичку и ссылки.
