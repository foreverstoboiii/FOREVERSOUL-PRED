# Instagram Post Reach Predictor (v2)

End-to-end ML-пайплайн для прогнозирования относительного охвата (`reach`) постов в Instagram (карусели, Reels, фото), детекции новизны (OOD) и генерации брифов для LLM-редактора на основе **SHAP**.

> **Приватность:** сырые выгрузки (`data/`), локальный конфиг (`configs/config.yaml`), обученная модель (`models/`) и аудит сматчивания (`reports/match_report.md`) исключены через `.gitignore`. В репозитории — только код, шаблон конфига, тесты, инструкция по деплою на Hugging Face Spaces и агрегированный отчёт о метриках.

---

## Что улучшено в v2

- **Чистый фундамент:** из текстов удалены буквальные теги движка (`HOOK`/`FINAL`/`[1]`), OCR-артефакты и шаблонные дубликаты (`is_boilerplate`). Все посты разделены на **Хук (1-й слайд)** и **Тело**.
- **Сбалансированные признаки (без переобучения на часах):** сырые `hour_local`, `hour_sin/cos` и шумный `hours_since_prev_post` заменены на гладкий слот времени (`time_slot_ord`, `is_prime_time`) и раздельные стилевые признаки хука и тела.
- **Unsupervised эмбеддинги (`fastembed`, ONNX):** `paraphrase-multilingual-MiniLM-L12-v2` + `PCA(4)` строго внутри каждого фолда — **без target-encoding утечки** и без тяжёлого PyTorch в инференсе.
- **Детектор новизны (OOD):** k-NN косинусная дистанция до прошлых постов канала предупреждает, если черновик сильно выбивается из привычного стиля.
- **Калиброванный шанс попасть в топ-33%** + **готовый бриф для LLM-редактора** в Streamlit и `--json` в CLI.

---

## Результаты (v2.0 → v2.3)

Обучение / CV (`TimeSeriesSplit`, 5 фолдов, `gap=5`): `363` зрелых поста. Отложенный тест (будущие 20%): `91` пост.  
Калибровка вероятности Top-33% (`v2.3_unsup_emb_lgb`, порог `y ≥ +0.28`): **Test Brier = `0.218`**.  
Полный отчёт: [reports/model_report.md](reports/model_report.md).

| Эксперимент | Модель | Emb | Half-life | TG-CV Sp | TG-CV MAE | Test Sp | Test MAE | Test Top-33% |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2.0_naive` | `naive` | — | — | +0.000 | 0.719 | +0.000 | 0.645 | 43.3% |
| `v2.0_clean_base_lgb` | `lightgbm` | — | — | +0.047 | 0.767 | +0.096 | 0.681 | 43.3% |
| `v2.1_pruned_cb_huber` | `catboost_huber` | — | — | +0.034 | 0.731 | +0.050 | 0.652 | 33.3% |
| `v2.1_pruned_lgb` | `lightgbm` | — | — | +0.088 | 0.737 | +0.135 | 0.653 | 43.3% |
| `v2.2_gentle_w_lgb` | `lightgbm` | — | 365d | +0.045 | 0.749 | +0.043 | 0.674 | 33.3% |
| `v2.2_gentle_w_cb` | `catboost_huber` | — | 365d | +0.031 | 0.731 | +0.066 | 0.665 | 33.3% |
| **`v2.3_unsup_emb_lgb`** | `lightgbm` | ✓ | — | **+0.095** | 0.742 | **+0.167** | 0.654 | 36.7% |
| `v2.3_unsup_emb_cb` | `catboost_huber` | ✓ | — | +0.083 | **0.723** | **+0.196** | **0.634** | 40.0% |

---

## Быстрый старт

### Локальный запуск (инференс)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
cp configs/config.example.yaml configs/config.yaml

streamlit run app.py
```

### CLI (включая JSON для LLM)

```bash
python -m fsp predict \
  --text "[HOOK]\nТекст первого слайда.\n[1]\nОсновная мысль.\n[FINAL]\nФинальный вывод." \
  --format carousel \
  --datetime "2026-12-20 21:00" \
  --json
```

### Разработка, OCR и переобучение

```bash
pip install -r requirements-dev.txt
pytest -q

python -m fsp ingest
python -m fsp target
python -m fsp match
python -m fsp train
```

### Деплой на Hugging Face Spaces

Подробная инструкция: [docs/DEPLOY_HF_SPACES.md](docs/DEPLOY_HF_SPACES.md).
