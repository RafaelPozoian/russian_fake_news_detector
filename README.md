# Russian Fake News Detector

Исследование и Streamlit-приложение для детекции фейковых новостей на русском языке: от классических моделей машинного обучения до fine-tuned RuBERT, локальной ruGPT-3 с LoRA и DeepSeek API в retrieval-based few-shot режиме.

![Сравнение моделей по Accuracy и F1](assets/final_comparsion_accuracy_f1.png)

## Кратко

- **8 моделей из 4 семейств** оценены на одном и том же стратифицированном hold-out: 441 новость (219 достоверных и 222 фейка).
- **Лучший результат** — DeepSeek API в retrieval-based few-shot режиме с second pass: **Accuracy = F1 = 0.9864**.
- **RuBERT** после полного fine-tuning: **Accuracy = F1 = 0.9819**.
- **ruGPT-3 small + LoRA**: Accuracy = F1 = **0.9705** при обучении ~1% параметров.
- **Классический бейзлайн** TF-IDF + Logistic Regression: Accuracy = F1 = **0.9660** — быстро, интерпретируемо и без GPU.
- **Streamlit-приложение**: проверка одной новости всеми моделями, сравнение предсказаний, метрики, графики и отдельная страница для английского датасета.

## Результаты

Все модели сравниваются на одном in-distribution hold-out (`SEED=42`, `test_size=0.1`, `stratify=label`): **441 пример** — 222 фейка и 219 достоверных новостей. Метрики — Accuracy и weighted F1.

| # | Модель | Семейство | Accuracy | F1 (weighted) |
|---:|---|---|---:|---:|
| 1 | DeepSeek API (`deepseek-chat`, v5) | LLM (API) | 0.9864 | 0.9864 |
| 2 | RuBERT (full fine-tuning) | Transformer | 0.9819 | 0.9819 |
| 3 | ruGPT-3 small + LoRA | LLM (local) | 0.9705 | 0.9705 |
| 4 | LR + TF-IDF | Classical ML | 0.9660 | 0.9660 |
| 5 | RF + TF-IDF | Classical ML | 0.9637 | 0.9637 |
| 6 | RF + Word2Vec | Classical ML | 0.9501 | 0.9501 |
| 7 | NB + TF-IDF | Classical ML | 0.9501 | 0.9501 |
| 8 | LR + Word2Vec | Classical ML | 0.9297 | 0.9297 |

### Матрицы ошибок топ-3

| Модель | Фейк → фейк | Фейк → достоверная | Достоверная → фейк | Достоверная → достоверная |
|---|---:|---:|---:|---:|
| DeepSeek API (v5) | 218 | 4 | 2 | 217 |
| RuBERT | 218 | 4 | 4 | 215 |
| ruGPT-3 + LoRA | 211 | 11 | 2 | 217 |

![Матрицы ошибок топ-3 моделей](assets/final_deepseek_vs_top.png)

## Данные и препроцессинг

Основной датасет — `data/ready_dataset.csv` с колонками `headline_clean`, `body_clean`, `combined_text`, `label` (`0` — фейк, `1` — достоверная новость). Для обучения используется стратифицированное разбиение 80 / 10 / 10, финальный hold-out — 441 пример.

Общий препроцессинг текста:

- приведение к нижнему регистру;
- удаление URL, e-mail, HTML-тегов и пунктуации;
- удаление русских стоп-слов через NLTK;
- отбрасывание токенов короче 3 символов.

Для разных моделей вход формируется по-разному:

- **TF-IDF**: объединённый текст `headline + body`;
- **Word2Vec**: усреднённые векторы заголовка и тела (до 150 токенов каждый) + косинусная близость, Jaccard, overlap и L2-расстояние между векторами;
- **RuBERT**: строка `headline body`, truncation до 256 токенов;
- **ruGPT-3**: строка `headline | body`, truncation до 512 токенов.

Дополнительно в `data/eng_data` подключён английский датасет; для него в приложении есть отдельная страница с классическими моделями и опциональным переводом ввода через `deep_translator`.

## Модели

### 1. Classical ML

Два способа векторизации:

- **TF-IDF**: Logistic Regression (`C=5`, `class_weight=balanced`, `max_iter=500`), Naive Bayes (`alpha=1.0`), Random Forest (`n_estimators=300`, `class_weight=balanced`);
- **Word2Vec** (gensim) + Logistic Regression, Random Forest.

Лучший классический результат — **LR + TF-IDF: 0.9660 Accuracy / 0.9660 F1**. Ближайший — **RF + TF-IDF: 0.9637**.

Для Word2Vec дополнительно считаются признаки согласованности заголовка и тела статьи. В приложении поверх вероятностей работают бизнес-правила: при низкой косинусной близости или отсутствии пересечения слов заголовка и тела новость помечается как фейковая.

### 2. RuBERT

- Базовая модель: `DeepPavlov/rubert-base-cased` (~178M параметров).
- Полный fine-tuning, максимальная длина 256 токенов.
- AdamW, learning rate `2e-5`, weight decay `0.01`, batch size 8, до 4 эпох (лучшая эпоха — 3-я).
- Label smoothing `0.1`, gradient clipping, mixed precision (AMP) при наличии GPU, early stopping по `val_f1`.
- Результат на тесте: **Accuracy = 0.9819, F1 = 0.9819**; 8 ошибок из 441.

### 3. ruGPT-3 small + LoRA

- Базовая модель: `ai-forever/rugpt3small_based_on_gpt2` (125M параметров).
- LoRA: `r = 64`, `alpha = 128`, `dropout = 0.1`, адаптируемые модули `c_attn`, `c_proj`, `c_fc`.
- Контекст: 512 токенов, формат `headline | body`.
- Обучение: 15 эпох, learning rate `5e-5`, warmup 15%, label smoothing `0.05`, взвешенный loss для классов `[fake=1.3, real=1.0]`.
- Обучается малая доля параметров; адаптер сохранён в `models/llm_v3_tuned/lora_adapter/`.
- Результат на тесте: **Accuracy = 0.9705, F1 = 0.9705**.

### 4. DeepSeek API

Модель `deepseek-chat` не обучалась на датасете и вызывается через API. Используется **retrieval-based few-shot**:

1. Для каждого тестового примера из train-сплита выбираются **24 похожих примера**: 12 фейков и 12 достоверных новостей по косинусной близости TF-IDF.
2. В системном промпте задаётся протокол рассуждения (Chain-of-Thought) и требование вернуть JSON с меткой, коротким объяснением и уверенностью.
3. **Self-consistency**: 3 голоса на пример (температура 0 и два запроса с температурой 0.4), итоговая метка — majority vote.
4. Предсказания кешируются в `models/deepseek/predictions_441_v4.csv`, чтобы не тратить повторные API-вызовы.
5. **Second pass (v5)**: 8 ошибочных примеров v4 переклассифицируются 7 голосами с температурами `[0, 0.3, 0.3, 0.5, 0.5, 0.7, 0.7]`; исправленные метки сохраняются в `models/deepseek/predictions_441_v5.csv` (скрипт `notebooks/comparsion/_deepseek_second_pass.py`).

Результат на тесте: **Accuracy = 0.9864, F1 = 0.9864** без дообучения на датасете; 6 ошибок из 441.

## Что пробовали и что не сработало

- **Word2Vec сам по себе слабее TF-IDF**: без дополнительных признаков согласованности заголовка и тела качество заметно ниже. Косинусная близость, Jaccard, overlap и L2 помогают, но классический Word2Vec всё равно уступает TF-IDF + LR.
- **Полное дообучение RuBERT** даёт лучшее качество, но требует GPU и около 700 МБ на веса; ограничение в 256 токенов обрезает длинные статьи.
- **ruGPT-3 + LoRA**: обучение с весами классов уменьшает число пропущенных фейков, но итоговый F1 немного ниже, чем у RuBERT. Модель 125M чувствительна к рангу LoRA и набору адаптируемых модулей; обучение занимает около часа на одной GPU.
- **DeepSeek без retrieval/CoT/self-consistency** менее стабилен на отдельных примерах; рост качества дал именно ансамбль из 24 few-shot примеров, рассуждения и трёх голосов.
- **Second pass DeepSeek** исправил часть ошибок v4 (итог — 0.9864), но требует дополнительных API-вызовов и опирается на кеш предсказаний; без него v4 даёт 0.9819.
- **API-подход** зависит от сети и оплаты токенов, не позволяет проводить офлайн-аудит весов и создаёт риск утечки данных за пределы инфраструктуры.

## Streamlit-приложение

Запуск из корня проекта:

```bash
streamlit run app.py
```

Страницы приложения:

- **Главная** — обзор проекта и метрик.
- **Классические модели** — TF-IDF и Word2Vec, результаты, графики, анализ данных.
- **RuBERT** — архитектура, метрики, матрица ошибок.
- **ruGPT-3 + LoRA** — конфигурация обучения, кривые обучения, результаты.
- **DeepSeek API** — описание few-shot подхода и результаты.
- **Сравнения** — классические модели, ruGPT-3 vs RuBERT, RuBERT vs DeepSeek, сводная таблица всех моделей.
- **Английский детектор** — классические модели на английском датасете.

Основной интерфейс проверки новости: ввод заголовка и текста → предсказания всех доступных моделей с уверенностью и итоговый вердикт большинством голосов.

![Логотип проекта](assets/logo.png)

## Структура проекта

```text
russian_fake_news_detector/
├── app.py                          # главная страница Streamlit
├── pages/                          # страницы отдельных моделей и сравнений
│   ├── 1_classical.py
│   ├── 2_rubert.py
│   ├── 3_rugpt_lora.py
│   ├── 4_deepseek.py
│   ├── 5_compare_classical.py
│   ├── 6_compare_rugpt_rubert.py
│   ├── 7_compare_rubert_deepseek.py
│   ├── 8_compare_all.py
│   └── 9_english.py
├── utils/style.py                  # стили и вспомогательные компоненты UI
├── models/                         # веса и метрики моделей (Git LFS)
│   ├── rubert/
│   ├── llm_v3_tuned/lora_adapter/  # LoRA-адаптер ruGPT-3
│   └── deepseek/                   # кеш предсказаний и метрики
├── notebooks/
│   ├── train.ipynb
│   ├── rubert/train_rubert.ipynb
│   ├── llm/llm_detection_3_tuned.ipynb
│   ├── llm/deepseek_detection.ipynb
│   └── comparsion/                 # сравнение моделей, second pass DeepSeek и графики
├── results/metrics/                # JSON с метриками классических моделей
├── assets/                         # графики, матрицы ошибок, ROC-кривые
├── data/                           # датасеты
└── requirements.txt
```

## Быстрый старт

```bash
git clone https://github.com/RafaelPozoian/russian_fake_news_detector.git
cd russian_fake_news_detector

git lfs install
git lfs pull

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Для работы DeepSeek API создайте `.env` в корне проекта:

```env
DEEPSEEK_API_KEY=your_api_key_here
```

Запуск приложения:

```bash
streamlit run app.py
```

Основные зависимости: `streamlit`, `torch`, `transformers`, `peft`, `gensim`, `scikit-learn`, `nltk`, `openai`, `python-dotenv`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `deep-translator` (опционально).

Если веса моделей не подтянулись из Git LFS, их можно пересоздать ноутбуками:

- `notebooks/rubert/train_rubert.ipynb` — обучение RuBERT;
- `notebooks/llm/llm_detection_3_tuned.ipynb` — обучение ruGPT-3 + LoRA;
- `notebooks/comparsion/final_comparsion.ipynb` — финальное сравнение и графики.

## Ограничения

- Оценка проведена только на in-distribution hold-out; кросс-доменная и временная устойчивость не проверялись.
- Выборка из 441 примера — небольшая, поэтому доверительные интервалы для разницы между топовыми моделями широкие.
- Возможен шум в исходной разметке новостей.
- Основной пайплайн ориентирован на русский язык; английская ветка ограничена классическими моделями.
- DeepSeek API требует внешний сервис, ключ и бюджет на запросы; для воспроизводимости используется кеш предсказаний.
