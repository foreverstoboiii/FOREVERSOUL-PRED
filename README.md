# Instagram Post Reach Predictor

End-to-end ML-пайплайн для прогнозирования относительного охвата (`reach`) постов в Instagram (карусели, Reels, фото) и объяснения прогноза на уровне отдельных черновиков через **SHAP**.

> **Приватность:** сырые выгрузки (`data/`), локальный конфиг (`configs/config.yaml`), обученная модель (`models/`) и подробный аудит сматчивания (`reports/match_report.md`) исключены из репозитория через `.gitignore`. В репозитории хранятся только код, шаблон конфига, тесты и агрегированный отчёт о метриках.

---

## Что внутри

- **Ингест и очистка данных** — парсинг CSV из Meta Business Suite (с нормализацией таймзоны), очистка и нечёткая дедупликация JSON-экспорта Telegram-архива, индексирование локальных рендеров и кэшируемый OCR (`EasyOCR`) для ранних публикаций из Canva.
- **Гибридный матчинг (4 этапа)** — связывает публикации из Meta CSV с исходными текстами слайдов без общего ID:
  1. якоря по подписям из черновиков (`INSTAGRAM DRAFT`),
  2. глобальное назначение 1-к-1 (`linear_sum_assignment`) по времени, лексике и формату в эпохе Telegram-архива,
  3. глобальное назначение по OCR-текстам Canva для более раннего периода,
  4. фолбэк на `caption` для старых постов.
- **Честный таргет без утечки** — `y = log(reach / rolling_median_N)` относительно **строго прошлых** постов (`shift(1)`) того же формата, чтобы убрать влияние роста канала и разницы алгоритмов между каруселями, Reels и фото.
- **Хронологическая валидация** — отложенный тест на будущих 20% постов + 5-фолдовый `TimeSeriesSplit(gap=5)`. `TF-IDF + TruncatedSVD` обучается строго внутри каждого фолда.
- **Интерпретируемость и UI** — CLI (`fsp predict`) и локальный веб-интерфейс Streamlit, которые переводят SHAP-вклады в проценты (`+6%`, `−22%`), склеивают технические признаки времени в понятное *«Время публикации (19:00)»* и дают рекомендации по доработке черновика.

---

## Структура

```text
configs/
  config.example.yaml          # шаблон конфигурации (скопируйте в config.yaml)
reports/
  model_report.md              # агрегированные метрики CV/Test и важность SHAP
src/fsp/
  config.py                    # загрузка YAML-конфига (с фолбэком на example)
  text_utils.py                # нормализация текста, разметка акцентов, фильтр мусора
  ingest/meta.py               # парсинг Meta CSV и конвертация таймзоны
  ingest/telegram.py           # парсинг и нечёткая дедупликация Telegram JSON
  ingest/verst.py              # индексирование сессий локальных рендеров
  ingest/canva.py              # скан Canva-архивов и кэшируемый EasyOCR
  match/matcher.py             # 4-этапный гибридный матчер
  target.py                    # относительный лог-таргет (rolling median, shift(1))
  features/builder.py          # табличные/стилевые фичи и TF-IDF + SVD
  model/train.py               # TimeSeriesSplit CV, holdout 20%, обучение и SHAP
  model/predict.py             # скоринг черновика, вердикт, % вклады и советы
  app/streamlit_app.py         # локальный веб-интерфейс Streamlit
  cli.py                       # CLI: python -m fsp <command>
tests/                         # unit-тесты (pytest)
```

---

## Результаты на отложенном тесте

Обучение / CV (`TimeSeriesSplit`, 5 фолдов, gap=5): `363` зрелых поста.  
Отложенный тест (будущие 20%): `91` зрелый пост. Подробнее: [reports/model_report.md](reports/model_report.md).

| Модель | CV OOF Spearman | CV OOF MAE | CV Top-33% | Test Spearman | Test MAE | Test Top-33% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | +0.000 | 0.706 | 42.0% | +0.000 | 0.645 | 43.3% |
| `ridge` | -0.049 | 0.774 | 31.0% | +0.068 | 0.729 | 46.7% |
| `catboost_rmse` | -0.029 | 0.737 | 37.0% | +0.030 | 0.671 | 43.3% |
| `catboost_huber` | -0.038 | 0.730 | 36.0% | +0.097 | 0.649 | 43.3% |
| **`lightgbm`** | **-0.010** | **0.769** | **33.0%** | **+0.164** | **0.675** | **46.7%** |

На небольшой выборке (~450 постов) с высоким шумом виральности ключевая ценность модели — честное ранжирование (`Spearman`, `Top-33% Hit Rate`) и интерпретируемые факторы SHAP, а не подгонка точного абсолютного охвата.

---

## Быстрый старт

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

cp configs/config.example.yaml configs/config.yaml
```

Запуск тестов (не требует реальных данных):

```bash
pytest -q
```

Полный прогон пайплайна на собственных выгрузках (после заполнения `configs/config.yaml` и `data/raw/`):

```bash
python -m fsp ingest
python -m fsp target
python -m fsp match
python -m fsp train
```

Оценка нового черновика через CLI:

```bash
python -m fsp predict \
  --text "[HOOK]\nТекст первого слайда.\n[1]\nОсновная мысль.\n[FINAL]\nФинальный вывод." \
  --format carousel \
  --datetime "2026-12-20 19:00"
```

Локальный веб-интерфейс Streamlit:

```bash
streamlit run src/fsp/app/streamlit_app.py
```
