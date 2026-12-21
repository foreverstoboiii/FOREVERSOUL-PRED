# Как бесплатно задеплоить Reach Studio на телефон (5 простых шагов)

Займёт около 5 минут. Команды в терминале не нужны — всё делается в браузере.

### Шаг 1. Создай Space на Hugging Face
1. Зайди на [huggingface.co/new-space](https://huggingface.co/new-space) (если нет аккаунта — зарегистрируйся бесплатно).
2. Придумай имя, например `reach-studio`.
3. Выбери **SDK: Docker** (шаблон **Blank**).
4. Железо оставь **CPU basic · Free**.
5. Нажми **Create Space**.

### Шаг 2. Загрузи файлы проекта
В созданном Space открой вкладку **Files** → **Add file** → **Upload files** и перетащи:
- `Dockerfile`
- `requirements.txt`
- папку `src/`
- папку `configs/` (только `config.example.yaml` — **НЕ** `config.yaml`!)
- файл `models/model_bundle.joblib` (весит ~1.5 МБ, внутри **нет** твоих текстов и статистики)

Нажми **Commit changes to main**.

### Шаг 3. Подожди сборку
На странице Space появится статус `Building` → через 2–3 минуты сменится на **`Running`**.

### Шаг 4. Открой с телефона
Скопируй ссылку вида `https://<твой-ник>-reach-studio.hf.space` и открой в браузере на телефоне.  
Нажми **«Поделиться» → «На экран Домой»** (iOS / Android) — откроется как отдельное приложение без адресной строки.

### Что НЕ загружать (для приватности)
- папку `data/` (сырые выгрузки CSV и `result.json`)
- `configs/config.yaml` (локальные пути)
- `reports/match_report.md` (примеры твоих постов)
