# Прикладное машинное обучение

Каждая работа находится в собственной ветке от `main`. В отчётах есть методика, графики, результаты и выводы. В таблице приведены ссылки на решения и код.

| ДЗ | Отчёт и данные | Код | Основной результат |
|---|---|---|---|
| 1 | [Обучение с частичной разметкой][hw1] | [train.py][code1] | ResNet с псевдометками — 90,45% accuracy в среднем по трём запускам |
| 2 | [Оценки асессоров][hw2] · [Четыре случая][cases] | [aggregate.py][code2] | Weighted Majority Vote — 86,67% accuracy и F1 0,838 |
| 3 | [Квантизация векторов][hw3] | [quantize.py][code3] | Среди трёх требуемых методов наименьшая NMSE у Additive на всех трёх наборах |
| 4 | [Разметка отзывов с LLM][hw4] | [benchmark.py][code4] · [windows.py][windows] | В пакетном режиме 11 из 12 верных меток за 18,08 мс, 385 токенов |

## Задания

### 1. Обучение нейросетей

Найти датасет из открытых источников. Обучить как минимум две разные архитектуры сетей. Использовать итеративную аугментацию, итеративную разморозку слоёв с адаптивным LR и псевдолейблинг.

[Решение ДЗ №1][hw1] · `hw1-fashion-mnist`

### 2. Агрегация оценок

Сгенерировать или найти датасет асессорских оценок, посчитать по нему разные статистики и описать, почему они похожи на реальные данные. Применить Majority Vote, Weighted Majority Vote и Dawid–Skene. Замерить качество и сделать выводы.

Построить графики по асессорам, показать распределение числа оценок на асессора. Разобрать 3–4 случая, где большинство выбрало «релевантен», а Dawid–Skene — «нерелевантен». Показать ID асессоров, их голоса, оба решения и эталон. По матрицам ошибок объяснить влияние голосов и указать, где смена метки помогла, а где привела к ошибке.

[Решение ДЗ №2][hw2] · `hw2-annotator-aggregation`

### 3. Квантизация

Взять три датасета.

- Случайные векторы.
- Эмбеддинги слов или текстов, которые по построению должны хорошо кластеризоваться.
- Случайно выбранные центры кластеров со случайным шумом, также хорошо кластеризуемые по построению.

Для каждого датасета выполнить Product, Additive и Tree Quantization. Посчитать ошибку представления для каждого метода и сделать выводы.

[Решение ДЗ №3][hw3] · `hw3-vector-quantization`

### 4. Разметка данных с LLM

Выбрать задачу разметки датасета, решаемую с помощью LLM. Применить подходы для повышения качества и экономии токенов.

- Запрос на английском языке.
- Обвязки вроде Ponytail и другие способы сокращения расходов.
- Использование лимитов в часы низкой нагрузки на серверы.
- Выбор модели по соотношению цены и качества.
- Автотюнинг промптов с помощью GEPA.
- Дополнительные методы оптимизации.

Сравнить качество решений на небольшом размеченном вручную бенчмарке. Замерить время, качество и расход токенов для всех улучшений. Сделать выводы о том, что влияет сильнее всего.

[Решение ДЗ №4][hw4] · `hw4-llm-labeling`. Замеры нагрузки выполнены на локальной GPU с контролируемой очередью. По ним нельзя определить часы наименьшей нагрузки облачного сервиса.

## Быстрый тест

Нужны Git и Python 3.12. Пример для Linux и ДЗ №1. Для остальных работ подставьте имя ветки из раздела с заданием. После установки зависимостей проверка сохранённых результатов выполняется без сети и GPU.

```bash
git clone https://github.com/SomeRandomDude1897/spbu_ml_tasks.git
cd spbu_ml_tasks
git switch hw1-fashion-mnist
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -W error verify.py
```

Ожидаемый вывод для первой работы — `1 · 18 test accuracies and validation checkpoints OK`. Скрипт проверяет данные текущей ветки. В `main` находятся только общие файлы курса.

## Полный запуск

В активированном окружении выполните команды выбранной работы из корня репозитория. Запуск обновляет локальные таблицы и SVG. Для ДЗ №1 и №3 при первом запуске нужны открытые датасеты, скрипты загружают их автоматически. ДЗ №2 генерирует данные локально. ДЗ №4 скачивает веса Qwen с Hugging Face и требует CUDA с поддержкой BF16 и команду `nvidia-smi`.

Для ДЗ №1 и №4 на тестовой машине использованы Linux, RTX 5060 Ti 16 ГБ и PyTorch с CUDA 12.8. Для повторения этой конфигурации перед установкой зависимостей работы выполните команду ниже. Для запуска ДЗ №1 на CPU этот шаг можно пропустить.

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

| Ветка | Зависимости | Запуск по порядку |
|---|---|---|
| `hw1-fashion-mnist` | `python -m pip install -r hw1/requirements.txt` | `python hw1/train.py` |
| `hw2-annotator-aggregation` | `python -m pip install -r hw2/requirements.txt` | `python hw2/aggregate.py` |
| `hw3-vector-quantization` | `python -m pip install -r hw3/requirements.txt` | `python hw3/quantize.py` |
| `hw4-llm-labeling` | `python -m pip install -r hw4/requirements.txt` | `python hw4/benchmark.py`, затем `python hw4/windows.py` |

Для замера времени освободите GPU от посторонних вычислений. Скрипт `windows.py` сам создаёт фоновую нагрузку и ожидает свободного минутного окна до двух минут. После запуска повторите `python -W error verify.py`. При смене оборудования возможны отличия метрик и времени.

[hw1]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw1-fashion-mnist/hw1/README.md
[hw2]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw2-annotator-aggregation/hw2/README.md
[hw3]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw3-vector-quantization/hw3/README.md
[hw4]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw4-llm-labeling/hw4/README.md
[code1]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw1-fashion-mnist/hw1/train.py
[code2]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw2-annotator-aggregation/hw2/aggregate.py
[code3]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw3-vector-quantization/hw3/quantize.py
[code4]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw4-llm-labeling/hw4/benchmark.py
[windows]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw4-llm-labeling/hw4/windows.py
[cases]: https://github.com/SomeRandomDude1897/spbu_ml_tasks/blob/hw2-annotator-aggregation/hw2/cases.md
