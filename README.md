# Reach Studio — Instagram Post Reach Predictor (v2.5)

End-to-end ML-пайплайн и студийный веб-интерфейс (**FastAPI + Split-Screen UI**) для прогнозирования относительного охвата (`reach`) постов в Instagram, проверки весов модели (`SHAP` vs `Permutation Importance`), детекции новизны (`OOD`) и генерации брифов для LLM-редактора.

> **Приватность:** сырые выгрузки (`data/`), локальный конфиг (`configs/config.yaml`), обученная модель (`models/`) и аудит сматчивания (`reports/match_report.md`) исключены через `.gitignore`.

---

## Что внутри v2.5

- **Студийный UI без скролла на ПК (`Reach Studio`):**
  - FastAPI + чистый нативный HTML/CSS/SVG-фронтенд (`src/fsp/web/static/index.html`) — без тяжёлого Streamlit, работает одинаково гладко на ПК (Split-Screen `100vh`) и на телефоне.
  - Интерактивный график SHAP с раскрытием каждой группы до конкретных признаков и значений.
  - Вкладка **«Проверка модели»**: **SHAP vs Permutation Importance** на отложенном тесте, эволюция `Spearman`, слоты времени суток и гистограмма ошибок (коридор 70%).
- **Чистый ML-пайплайн без утечек:**
  - Хронологический `TimeSeriesSplit(gap=5)` + будущий `Holdout Test` (20%).
  - Относительный лог-таргет `log(reach / rolling_median_N)` строго через `shift(1)` по форматам.
  - Раздельные признаки **Хук / Тело**, гладкий слот времени (`time_slot_ord`, `is_prime_time`), unsupervised эмбеддинги `paraphrase-multilingual-MiniLM-L12-v2` (`fastembed`, ONNX) + `PCA(4)` и k-NN `NoveltyDetector` (OOD).
- **Мост ML → LLM:** копирование готового брифа в один клик и `--json` в CLI.

---

## Результаты (v2.0 → v2.3)

| Эксперимент | Модель | Emb | Half-life | TG-CV Sp | TG-CV MAE | Test Sp | Test MAE | Test Top-33% |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2.0_naive` | `naive` | — | — | +0.000 | 0.719 | +0.000 | 0.645 | 43.3% |
| `v2.0_clean_base_lgb` | `lightgbm` | — | — | +0.047 | 0.767 | +0.096 | 0.681 | 43.3% |
| `v2.1_pruned_lgb` | `lightgbm` | — | — | +0.088 | 0.737 | +0.135 | 0.653 | 43.3% |
| `v2.2_gentle_w_lgb` | `lightgbm` | — | 365d | +0.045 | 0.749 | +0.043 | 0.674 | 33.3% |
| **`v2.3_unsup_emb_lgb`** | `lightgbm` | ✓ | — | **+0.095** | 0.742 | **+0.167** | 0.654 | 36.7% |
| `v2.3_unsup_emb_cb` | `catboost_huber` | ✓ | — | +0.069 | **0.726** | +0.127 | **0.639** | 33.3% |

---

## Запуск

### Локальный веб-интерфейс (Reach Studio)

```bash
pip install -r requirements.txt
pip install -e .
python -m fsp serve --port 7860
```

Открыть в браузере: `http://127.0.0.1:7860`.

### CLI (включая JSON для LLM)

```bash
python -m fsp predict \
  --text "[HOOK]\nТекст первого слайда.\n[FINAL]\nФинальный вывод." \
  --format carousel \
  --datetime "2026-12-22 21:00" \
  --json
```

### Тесты и переобучение

```bash
pip install -r requirements-dev.txt
pytest -q

python -m fsp ingest
python -m fsp target
python -m fsp match
python -m fsp train
```

### Деплой на телефон (Hugging Face Spaces, Docker)

Пошаговая инструкция простым языком: [docs/DEPLOY_HF_SPACES.md](docs/DEPLOY_HF_SPACES.md).
