# Деплой на Hugging Face Spaces (Streamlit)

Проект подготовлен для бесплатного хостинга на Hugging Face Spaces без тяжёлых OCR/PyTorch зависимостей.

## 1. Создайте Space

1. Зайдите на [huggingface.co/new-space](https://huggingface.co/new-space).
2. Выберите **SDK: Streamlit**, **Hardware: CPU basic (free)**.
3. Укажите Visibility: **Public** или **Private**.

## 2. Залейте файлы

Нужно загрузить:
- `app.py` (точка входа в корне)
- `requirements.txt` (только лёгкие зависимости для инференса)
- `src/fsp/`
- `configs/config.example.yaml`
- `models/model_bundle.joblib` (обезличен: содержит только веса модели, центроиды и L2-нормированные векторы для OOD-детектора, **без сырых текстов и статистики**)

В README.md самого Space добавьте YAML-заголовок:

```yaml
---
title: Instagram Post Reach Predictor
emoji: "✦"
colorFrom: gray
colorTo: slate
sdk: streamlit
app_file: app.py
pinned: false
---
```

## 3. Проверка

После сборки (1–2 мин) Space откроет веб-интерфейс, готовый к оценке черновиков и генерации брифов для LLM-редактора.
**Сырые данные (`data/`, `result.json`, CSV, `configs/config.yaml`) загружать не нужно.**
