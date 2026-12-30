# BaseLLM Inference ML сервис 

**Описание**: Сервис реализован на FastAPI и Pytorch без frontend

**Технические характеристики модели:**
- Базовая архитектура: Decoder only c 29. млн. параметров>

**Структура проекта** 
```text
basellm-inference-service/
├── app.py                   # Точка входа FastAPI и инициализация роутов
├── model.py                 # Архитектура модели
├── mytokenizer.py           # Класс BPE токенизатора
├── Trained models/          # Локальная директория для хранения весов модели (в .gitignore)
├── .gitignore
├── requirements.txt         # Зависимости Python (fastapi, uvicorn, torch, transformers и др.)
└── README.md                # Документация проекта
```

**Установка и запуск**

**Примеры использования сервиса**