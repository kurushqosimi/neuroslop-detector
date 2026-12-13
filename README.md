# Детектор сгенерированных веб-страниц

[Скачать веса, 1,13 ГБ](https://github.com/kurushqosimi/neuroslop-detector/releases/download/v1.0.0/weights.zip) · [Отчёт](REPORT.md) · [Карточка корпуса](DATA_CARD.md) · [Доли по годам](cc_share.csv) · [Сравнение методов](runs/comparison.csv)

Ансамбль обучен для распознавания сгенерированных и переписанных веб-страниц. На 4 113 документах публичной выборки при групповой кросс-валидации AP составила **0,886**, F1 — **0,808**. Оценки для каждого документа получены с исключением его группы из обучения и подбора порога. Результаты закрытой проверки неизвестны.

## Как получить разметку

Запускайте команды из каталога с `predict.py`. Основной вариант усредняет вероятности символьной логистической регрессии, CatBoost и дообученного XLM-R. Порог равен 0,5. На вход моделей попадает только текст после нормализации внешних пробелов и переносов. На этапе предсказания нет запросов к API или загрузки моделей из сети.

1. Скачайте [weights.zip из релиза v1.0.0](https://github.com/kurushqosimi/neuroslop-detector/releases/download/v1.0.0/weights.zip). Распакуйте архив в корень репозитория рядом с `predict.py`. Проверьте наличие `models/encoder/weights/model.safetensors`, `models/style/model.cbm` и `models/tfidf/model.joblib`. Две последние модели входят в репозиторий. SHA-256 архива указан в [weights.sha256](weights.sha256).
2. Используйте Linux, Python 3.12 и одну GPU. Эксперимент проведён на RTX 4090 24 ГБ с PyTorch 2.14.1+cu132 и CUDA 13.2. Для проверки достаточно одной A100/H100 80 ГБ и 32 ГБ системной памяти. Сначала установите совместимую с драйвером сборку [PyTorch](https://pytorch.org/get-started/locally/). На исходной машине она уже была в образе.
3. Установите зависимости и запустите разметку.

```bash
curl -fL --retry 3 -o weights.zip https://github.com/kurushqosimi/neuroslop-detector/releases/download/v1.0.0/weights.zip
sha256sum -c weights.sha256
python -m zipfile -e weights.zip .
python -m pip install -r requirements-gpu.txt
python predict.py --input input.jsonl --output predictions.csv
```

Каждая строка входного UTF-8 JSONL содержит строковые поля `id` и `text`. Результат — CSV с полями `id,score,pred`. Порядок идентификаторов сохраняется. Повторяющиеся идентификаторы вызывают ошибку. Ограничение длины применяется внутри моделей, без изменения исходного JSONL.

### Резервный режим CPU

Работает без скачивания большого архива весов, CUDA и PyTorch. Усредняются TF-IDF и CatBoost. На локальной машине с 16 ГБ RAM два прогона на 4 113 записях дали одинаковые ответы.

```bash
python -m pip install -r requirements.txt
python predict.py --model models/cpu_mean --input input.jsonl --output predictions.csv
```

### Проверка

Положите выданные организаторами `public.parquet`, `sample_input.jsonl` и `sample_predictions.csv` в `data/`. В комплекте уже есть скрипт `evaluate.py` из материалов курса. Для проверки рекомендуем следующие команды.

```bash
python audit.py
python predict.py --input data/sample_input.jsonl --output runs/sample.csv
python predict.py --input data/public.jsonl --output runs/full.csv
python evaluate.py --labels data/public.parquet --predictions runs/full.csv
python evaluate.py --labels data/public.parquet --predictions runs/mean/oof.csv
python -m unittest -v test_solution
python verify.py
```

Последние две команды проверяют контракты данных и воспроизводимость CPU. Итоговые веса обучены на всём public. Метрики `full.csv` служат проверкой интерфейса. Для оценки обобщения используйте прогнозы `oof.csv`, полученные на исключённых группах.

## Воспроизведение исследования

Проверенные исходные версии моделей и данных перечислены в карточке корпуса. Для обучения и сбора данных нужен доступ к Hugging Face. Выделите около 55 ГБ диска. Запускать GPU-эксперименты по очереди. В коде установлен seed 42. Версии драйвера и библиотек могут влиять на переобучение. Файлы прогнозов сохранены отдельно.

```bash
python audit.py
python train.py --method style --logo
python train.py --method tfidf --logo
python encoder.py --batch 16 --epochs 2
python llm.py judge --batch 12
python surprise.py --batch 6
python train.py --method surprise --logo
python compare.py
python evaluate.py --labels data/public.parquet --predictions runs/mean/oof.csv --out runs/mean/official.json
```

`compare.py` вызывает функцию из официального скрипта для каждой модели. Итоги находятся в `runs/comparison.csv` и `runs/slices.csv`. Для каждой серии исключения генераторов сохраняется `logo.json`. Признаки Qwen в `runs/surprise/features.parquet` рассчитаны без меток. При смене данных их нужно построить заново. Финальный ансамбль не требует Qwen.

### Парный корпус

Для анализа готовых пар распакуйте приложенный к сдаче архив `corpus.zip` в корень репозитория и запустите `python pairs_test.py`. Ниже приведены команды для повторной генерации. Для разметки закрытой выборки этот архив не нужен.

```bash
python corpus.py prepare --per-lang 96 --generators Qwen/Qwen2.5-3B-Instruct mistralai/Mistral-7B-Instruct-v0.3 Qwen/Qwen3-4B
python llm.py generate --batch 8
python corpus.py assemble
python pairs_test.py
```

Генерация дописывает отсутствующие ответы по ID. Для независимого повторения используйте пустую директорию или новый путь через `--dir` во всех трёх командах. Для повторного анализа уже полученного корпуса достаточно последней команды.

### Срезы Common Crawl и устойчивость

```bash
python crawl.py --files 4
python controls.py prepare
python llm.py generate --dir data/controls --max-new 448 --batch 24
python controls.py evaluate
python adapt.py
python share.py
```

Для пересчёта долей из сохранённых прогнозов достаточно последней команды. Нужны также `public.parquet`, `models/style/config.json` и `runs/style/oof.csv`. Сырые страницы FineWeb повторно загружаются скриптом, в архиве сохранены оценки и идентификаторы. `cc_share.csv` содержит строку ALL для каждого языка и года и отдельные строки для представленных в соответствующем году крупнейших хостов. Отсутствие домена в конкретном срезе означает отсутствие наблюдений.
