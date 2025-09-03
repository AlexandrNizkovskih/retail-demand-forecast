# Retail Demand Forecast Service

## 🎯 Цель проекта
Прогноз суточного спроса по магазинам и товарам для оптимизации закупок и логистики.

---

##  Решение
- Лаги (1, 7, 14) + календарные признаки (день недели, месяц)
- Валидация: **TimeSeriesSplit**
- Модель: **RandomForestRegressor** (ресурсно-бережные настройки)
- Ограничение окна обучения (например, последние 730 дней)  для скорости/памяти

---

##  Качество (CV)
- RMSE по фолдам: ~712  
- **Best RMSE: 7.68**

---

##  Использование
~~~bash
python src/train.py --input data/train.csv --output model/model.pkl
python predict.py --input coming_dates.csv --config config.yaml --output forecast.csv
~~~

##  Конфигурация (config.yaml)
~~~yaml
title: "Retail Demand Forecast"
model_path: "model/model.pkl"
drop_cols: ["date"]
~~~

##  Структура
retail_demand_forecast/
 data/
 model/
 src/
 config.yaml
 report/
 README.md

##  Результат для заказчика
- Прогнозы на уровне SKUStore
- Понимание сезонности и трендов