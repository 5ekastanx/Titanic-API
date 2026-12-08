# Titanic API

[English version](README.md)

Небольшой REST API, который предсказывает вероятность выживания пассажира Титаника.
Модель: простая нейросеть на PyTorch. API написан на FastAPI и запускается в Docker.

Это учебный проект. Цель: чистый, протестированный сервис, который можно запустить где угодно. Лучшая в мире модель здесь не цель.

## Что внутри

- Сервис на **FastAPI** с проверкой входных данных (Pydantic). Плохие данные получают `422` ещё до модели.
- Модель на **PyTorch**: `Linear(10, 16) -> ReLU -> Dropout -> Linear(16, 1)`, 193 параметра.
- Препроцессор на **scikit-learn** (`ColumnTransformer`), сохранённый через `joblib`. Он заполняет пропуски, масштабирует числа и делает one-hot для категорий.
- Модель и препроцессор грузятся **один раз** при старте (`lifespan`), а не на каждый запрос.
- Тесты на **pytest** (11 тестов).
- **Dockerfile** с лёгким PyTorch для CPU, обычным пользователем (не root) и проверкой здоровья.

## Эндпоинты

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | Статус сервиса |
| POST | `/predict` | Предсказание для одного пассажира |
| POST | `/predict/batch` | Предсказания для 1–100 пассажиров за один запрос |

Интерактивная документация: `http://127.0.0.1:8000/docs`

### Входные данные

| Поле | Тип | Правила |
|---|---|---|
| `age` | число или null | 0–120. Если null, берётся медиана из train |
| `sibsp` | целое | 0–10 |
| `parch` | целое | 0–10 |
| `fare` | число | 0 и больше |
| `pclass` | целое | 1, 2 или 3 |
| `sex` | строка | `male` или `female` |
| `embarked` | строка или null | `S`, `C` или `Q`. Если null, берётся самое частое значение |

### Пример

Открой `/docs`, нажми `POST /predict`, Try it out и вставь:

```json
{"age": 29, "sibsp": 0, "parch": 0, "fare": 80.0, "pclass": 1, "sex": "female", "embarked": "S"}
```

Ответ:

```json
{"survival_probability": 0.9752, "survived": true}
```

`survived` равно `true`, когда вероятность не меньше 0.5.

## Запуск в Docker

```bash
docker build -t titanic-api .
docker run --rm -p 8000:8000 titanic-api
```

## Запуск без Docker

```bash
python -m venv venv
venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

## Тесты

```bash
python -m pytest -v
```

## Ограничения

- В `titanic_nn.pt` лежат только веса. Архитектура в `build_model()` (`app/model.py`) должна совпадать, иначе загрузка упадёт.
- `prep.joblib` это pickle. Нужна та же версия scikit-learn, что в `requirements.txt`.
- На маленьком test (179 пассажиров) эта сеть и Random Forest дают почти одинаковый результат. Разница в одного-двух пассажиров это шум.
- Модель может быть слишком уверенной. Например, мужчина из 3 класса получает меньше 1%, а реальная доля выживших в этой группе около 14%. Не считай вывод откалиброванной вероятностью.
- Titanic это учебный датасет. Не используй модель для реальных решений.

## License

MIT. См. [LICENSE](LICENSE).