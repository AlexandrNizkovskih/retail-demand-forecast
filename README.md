# Retail Demand Forecast Service

Модель прогнозирования продаж в рознице на основе временных рядов.  
Сервис реализован как API (FastAPI) и CLI для пакетного прогноза.  
Репозиторий содержит отчёты и визуализации.

![Time Series Example](report/ts_example.png)

---

## Цель проекта
Прогнозирование спроса на товары по магазинам для оптимизации запасов и закупок.  
Помогает избежать дефицита и излишков на складах.

---

## Решение
- Исторические данные по продажам агрегированы по (store, item, date).  
- Признаки: лаги, скользящие средние, календарные признаки.  
- Модель: RandomForestRegressor (устойчивая к выбросам, нелинейным связям).  
- Валидация: кросс-валидация по временным срезам.  
- Интерфейсы: API + CLI.  

---

## Метрики (снимок)
| Фолд | RMSE  |
|------|-------|
| 1    | 9.74  |
| 2    | 8.66  |
| 3    | 7.68  |
| 4    | 11.96 |
| 5    | 9.46  |

**Лучший RMSE: 7.68**  

См. также `report/metrics.md` и `report/ts_example.png`.

---

## Быстрый старт

```
python -m venv .venv
.\.venv\Scripts ctivate
pip install -r requirements.txt
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
```

Swagger UI: http://127.0.0.1:8000/docs  
Healthcheck: http://127.0.0.1:8000/health  

Docker:
```
docker build -t retail-demand-forecast .
docker run -p 8000:8000 retail-demand-forecast
```

---

## Использование

Обучение:
```
python src/train.py --input data/train.csv --output model/model.pkl
```

CLI:
```
python src/predict.py --config config.yaml --input data/new_sales.csv --output predictions.csv
```

API-запрос:
```
curl -X POST "http://127.0.0.1:8000/predict_one" -H "Content-Type: application/json" -d "{\"features\":{\"store\":1,\"item\":2,\"date\":\"2024-03-01\"}}"
```

---

## Конфиг (config.yaml)
```
title: "Retail Demand Forecast"
model_path: "model/model.pkl"
target_col: "sales"
id_cols: ["store", "item"]
date_col: "date"
```

---

## Отчёты
```
python report/plots.py
```
Результаты: report/metrics.md, report/ts_example.png

---

## Структура
```
retail_demand_forecast/
 ├── src/
 │   ├── train.py
 │   ├── predict.py
 │   └── app.py
 ├── report/
 ├── schemas/
 ├── config.yaml
 ├── DATA_PRIVACY.md
 ├── MODEL_CARD.md
 ├── requirements.txt
 └── README.md
```

---

## Приватность данных
Данные по продажам не публикуются (NDA). Репозиторий содержит код, конфиги и отчёты.