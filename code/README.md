# Вычислительный эксперимент

Из корня репозитория:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
.venv/bin/python code/run.py
```

Один запуск заново обучает weak-error, direct и rescue/harm роутеры и сравнивает их с confidence. Две фиксированные пары: TF-IDF→BERT-tiny и TF-IDF→frozen MiniLM. Размеры fit 200/500/1000, dev=fit/2, 10 подвыборок, квоты 10/20/40%, естественное обучение. Параметры собраны в `experiment.CONFIG`. Все 1440 строк accuracy/rescue/harm/MSE и выбранная регуляризация сверяются с исходным опытом.

Результаты — `code/results/metrics.csv` и `run.json`; повторный запуск воспроизводит и перезаписывает только этот производный output. Вычисления находятся в `experiment.py`, рисунки — в `plot.py`. Для изменения оформления без обучения:

```bash
.venv/bin/python code/run.py --plots-only
```

Рисунки и TeX-таблица генерируются из сохранённого результата в `paper/figures/` и `paper/generated/`. Для сборки PDF после запуска:

```bash
.venv/bin/python code/build_documents.py
```

Нужны LuaLaTeX, BibTeX, fontspec/polyglossia/beamer и шрифты Liberation Serif, DejaVu Sans. Pandoc включён в зависимость `pypandoc_binary`. Готовые PDF уже включены. Сборка создаёт текущие `paper/main.pdf` и `slides/final_slides.pdf`, добавленные Markdown-разделы метода и заключения и дополнение к экспериментам. Предыдущие презентации `slides/main.pdf` и `slides/one_slide.pdf` сохранены и не пересобираются автоматически.

Исходники прежних разделов находятся в `paper/paper_sections/`: `abstract.tex`, `introduction.tex`, `related_works.tex`, `problem_statement.tex` и `experiments.tex`. Они сохранены дословно; обзор идёт сразу после введения. Новые разделы находятся в `paper/additions/`. Markdown предназначен для чтения на GitHub. Сборка не переписывает прежние аннотацию, введение, обзор и постановку; старый текст экспериментов остаётся неизменным префиксом перед новым блоком. `--refresh-markdown` обновляет только добавленные представления. Исторический сборщик сохранён в `code/archive/` для справки.

Для отдельной сборки используйте `python3 code/build_documents.py --target article` или `--target slides`.

## Данные

В `data/banking77.npz` — компактный производный кэш:6080 строк, дешёвые признаки, парная правильность и разбиения. Исходные эксперты фиксированы и заново не обучаются; это повтор именно базового router-эксперимента, а не новый независимый test. Сеть/GPU/API-ключи не нужны. Ни correctness, ни label_id не являются входными признаками роутера.

Источник: [PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets), revision `57ec275d8078af65b7731c2a98be812d844a6d6b`. Атрибуция: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, NLP4ConvAI2020, [DOI](https://doi.org/10.18653/v1/2020.nlp4convai-1.5). Данные/кэш: **CC BY4.0**, см. `data/BANKING77_LICENSE`; код — MIT. Параметры экспертов и SHA исходного результата — `data/manifest.json`.

Это воспроизводимая базовая конфигурация исследования. Таблицы профилей описательные; статистическая значимость их компонентов не заявляется. Подробное описание данных, настройки и результатов находится в [разделе экспериментов](../paper/paper_sections/вычислительные%20эксперименты.md).

## Расширенное исследование

[code/research](research/README.md) содержит полный набор восьми методов, панели из 21 BANKING77 и 6 CLINC150 пар, обучение при известном отборе, оба критерия настройки CLINC, статистические процедуры, многоклассовые метрики и проверенные таблицы результатов. Кэши фиксированных экспертов включены; новые полные модели и scores создаются повторным запуском и игнорируются Git.
