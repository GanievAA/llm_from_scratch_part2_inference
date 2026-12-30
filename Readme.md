# BaseLLM Inference ML сервис 

**Описание**: Сервис реализован на FastAPI и Pytorch без frontend обертки

**Технические характеристики модели:**
## Технические характеристики и архитектура модели

Модель (`BaseLLM`) построена на базе классической авторегрессионной архитектуры **Decoder-only Transformer** (аналог GPT) с общим количеством параметров **~29 млн**.

### Ключевые параметры конфигурации
* **Размер контекстного окна (Context Length) параметр `max_text_len`:** `1024` токена.
* **Количество слоев (Decoder Blocks):** `2` последовательных блока декодера.
* **Количество голов внимания (`num_heads`):** `8`.
* **Размерность эмбеддингов (`embedding_dim`):** `1024`.
* **Размер словаря (`num_embeddings`):** `1500`.

### Внутреннее устройство (`model.py`)
1. **Слой эмбеддингов:** Сумма токен-эмбеддингов (`nn.Embedding`) и обучаемых позиционных эмбеддингов (`positional_embedding_layer`), кодирующих позиции от `0` до `1023`.
2. **Блоки декодера (`DecoderBlock` × 2):** Каждый блок включает в себя:
   * **Masked Multi-Head Self-Attention:** Механизм самовнимания с верхней треугольной маской (`torch.triu`), запрещающей модели «подсматривать» в будущие токены.
   * **Feed-Forward Network (FFN):** Полносвязная сеть с расширением скрытого слоя в 4 раза (`embedding_dim * 4`) и функцией активации `ReLU`.
   * **Стабилизация обучения:** Post-LayerNorm (`nn.LayerNorm`) и `Dropout (p=0.1)` после каждого подслоя с остаточными связями (Residual Connections).
3. **Выходной слой:** Линейная проекция (`nn.Linear`) в размерность словаря для получения логитов следующего токена.

### Поддерживаемые методы генерации (`generate`)
В модель встроены два алгоритма декодирования:
* **`beam_search`** — лучевой поиск с поддержкой ранней остановки по `eos_token_id` и маскированием паддингов (`num_beams=3` по умолчанию).
* **`temperature`** — стохастическое сэмплирование с масштабированием логитов по температуре и ограничением выборки через `top_k`.


## Структура проекта 
```text
basellm-inference-service/
├── app.py                   # Точка входа FastAPI и инициализация роутов
├── model.py                 # Архитектура модели
├── mytokenizer.py           # Класс BPE токенизатора
├── Trained models/          # Локальная директория для хранения весов модели 
├── .gitignore
├── requirements.txt         # Зависимости Python (fastapi, uvicorn, torch, transformers и др.)
└── README.md                # Документация проекта
```

## Установка и запуск

1. **Клонируйте репозиторий и перейдите в директорию проекта:**
   ```bash
   git clone https://github.com<ваш-логин>/basellm-inference-service.git
   cd basellm-inference-service
   ```

2. **Создайте и активируйте виртуальное окружение:**
   ```bash
   python -m venv venv
   # Для Linux / macOS:
   source venv/bin/activate
   # Для Windows:
   venv\Scripts\activate
   ```

3. **Установите зависимости:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Добавьте файлы модели и токенизатора:**
   Так как папка `Trained models/` исключена из репозитория, перед запуском поместите в неё два файла:
   * `Trained models/best_model.pt` — веса обученной модели.
   * `Trained models/my_tokenizer.pkl` — сериализованный объект BPE-токенизатора.

   *(Примечание: инференс настроен на выполнение на CPU).*

5. **Запустите сервер:**
   ```bash
   python app.py
   ```
   Сервер запустится локально по адресу `http://127.0.0.1:8000`. Интерактивная документация Swagger UI будет доступна по адресу `http://127.0.0`.

---

## Примеры использования API

### 1. Проверка работоспособности сервера (`GET /`)
```bash
curl -X GET "http://127.0.0"
```
**Ответ:**
```json
{
  "message": "Hello User! LLM is ready to work."
}
```

### 2. Генерация текста (`POST /`)
**Параметры тела запроса (JSON):**
* `input_text` *(string, по умолчанию `"Привет!"`)* — текст промпта (автоматически оборачивается в формат ChatML).
* `text_gen_method` *(string, по умолчанию `"temperature"`)* — метод декодирования: `"temperature"` или `"beam_search"`.
* `top_k` *(integer, по умолчанию `13`)* — количество наиболее вероятных токенов для сэмплирования (используется при методе `"temperature"`).

**Пример запроса через `curl`:**
```bash
curl -X POST "http://127.0.0" \
     -H "Content-Type: application/json" \
     -d '{
           "input_text": "Привет! Расскажи о себе.",
           "text_gen_method": "temperature",
           "top_k": 13
         }'
```

**Пример запроса на Python:**
```python
import requests

response = requests.post(
    "http://127.0.0",
    json={
        "input_text": "Привет! Расскажи о себе.",
        "text_gen_method": "temperature",
        "top_k": 13
    }
)
print(response.json())
```
