# MultiTool VLM — локальное распознавание изображений

Локальное приложение с веб-интерфейсом для работы с vision-моделью
**Qwen3-VL-2B-Instruct** через llama.cpp. Работает полностью офлайн,
без облачных API.

## Компоненты

| Компонент | Путь |
|---|---|
| Модель (текст) | `models/Qwen3VL-2B-Instruct-Q4_K_M.gguf` (1.0 ГБ) |
| Визуальный проектор | `models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` (424 МБ) |
| Движок (собран вручную) | `llama.cpp/build-cpu/bin/llama-server` |
| Бэкенд-прокси | `server.py` |
| Веб-интерфейс | `index.html` |

## Загрузка моделей

Модели **не хранятся** в репозитории — их нужно скачать один раз в папку
`models/`. Файлы из официального репозитория `Qwen/Qwen3-VL-2B-Instruct-GGUF`
на Hugging Face (зеркало `hf-mirror.com`, доступное из РФ):

```bash
mkdir -p models
cd models

# Текстовая модель Q4_K_M (1.0 ГБ)
curl -L -O "https://hf-mirror.com/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf"

# Визуальный проектор Q8_0 (424 МБ)
curl -L -O "https://hf-mirror.com/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"
```

Все доступные квантизации и сам репозиторий:
https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF

> **Про mmproj:** для работы с изображениями обязательно нужны **оба файла** —
> текстовая модель и её визуальный проектор (`mmproj*`). Они образуют пару и
> должны быть от одной модели. Запущенные только с текстовой моделью сервер
> не сможет распознавать картинки.

### Fallback: SmolVLM-500M-Instruct (макс. скорость)

Лёгкая модель для слабых машин, если Qwen3-VL-2B медленная. Из официального
репозитория `ggml-org/SmolVLM-500M-Instruct-GGUF`:

```bash
mkdir -p models && cd models

# Текстовая модель Q8_0 (437 МБ)
curl -L -O "https://hf-mirror.com/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf"

# Визуальный проектор Q8_0 (109 МБ)
curl -L -O "https://hf-mirror.com/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"
```

Квантизации и сам репозиторий:
https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF

**Скорость:** ~1.7k ток/с кодирование, очень быстрая генерация на CPU.
**Ограничение:** менее точна, чем Qwen3-VL-2B (нет качественного OCR длинных
текстов), лучше для простых описаний и распознавания. В интерфейсе выбирается
через селектор модели.

## Запуск

```bash
cd vl-app
python3 server.py
```

После старта веб-интерфейс доступен по адресу: **http://127.0.0.1:8000**

Бэкенд автоматически поднимает llama-server (порт 8080), если он ещё не
запущен. Лог llama-server пишется в `llama-server.log`.

## Работа

1. Перетащите изображение в левую панель (или кликните для выбора).
2. Выберите системный промпт (OCR, описание, Q&A, извлечение данных).
3. Нажмите **«Распознать»**.
4. Ответ печатается справа вместе с замером времени.

## Системные промпты

- `ocr` — распознавание текста дословно
- `describe` — подробное описание изображения
- `qa` — ответы на вопросы по изображению
- `extract` — структурированное извлечение данных/таблиц

Добавить свой — отредактируйте словарь `SYSTEM_PROMPTS` в `server.py`.

## Почему не Ollama

Реестр `registry.ollama.ai` из этой сети недоступен (TLS-таймаут, зеркало
`registry.hf-mirror.com` не отвечает), а GGUF-образы vision-моделей нельзя
собрать вручную в Ollama. Поэтому поднят собственный llama-server на основе
GGUF с зеркала `hf-mirror.com`.

## Требования к железу

- Локально работает на любом CPU; модель ~1.4 ГБ в памяти.
- На слабых 2-ядерных машинах один запрос занимает 1–3 минуты
  (кодирование изображения ~3 ток/с).
- На macOS нужен CPU-билд llama.cpp (без Metal): на старых Intel-графиках
  Metal-вариант зависает при компиляции шейдеров. Сборка:

```bash
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build build-cpu --target llama-server -j2
```

## API

`POST /api/chat` — принимает JSON: `image` (base64 JPEG/PNG), `text`,
`system`, `max_tokens`, `temperature`. Возвращает `{ "content": "..." }`.

## Перенос на другой компьютер

Репозиторий содержит только код и тестовые сэмплы — без моделей и исходников
llama.cpp (они за `.gitignore`, так репозиторий лёгкий). На новом компьютере:

```bash
# 1. Распаковать репозиторий (архив .tar.gz / git clone)
# 2. Скачать модели в models/ — см. «Загрузка моделей»
# 3. Собрать llama.cpp (без Metal для старых Intel Mac):
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build build-cpu --target llama-server -j2
# 4. Запустить:
python3 server.py          # → http://127.0.0.1:8000
```

Нужен только Python 3 (стандартная библиотека) и CMake для сборки llama.cpp;
внешних пакетов бэкенд не требует.