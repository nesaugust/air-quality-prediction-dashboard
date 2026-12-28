# Air Quality Prediction Dashboard

Estimates fine-particle pollution (PM2.5) from other air readings, and maps pollution across 29 cities.

[Live dashboard](https://air-quality-prediction-dashboard-isx8qdwcwfxfar6li9ncx8.streamlit.app/) · Python, scikit-learn, Plotly, Streamlit

![Dashboard](dashboard.png)

## 1. The problem

PM2.5 is one of the most harmful common air pollutants, but not every monitoring site measures it.

**Question:** can PM2.5 be estimated from the other readings a site already has, including in a city the model has never seen?

This is an estimate of the current hour from same-hour readings. It is not a forecast.

## 2. The data

`global_urban_smog_pm25_hourly.csv` has 254,736 rows: every hour from 22 May 2025 to 22 May 2026 for 29 cities. Each row has PM2.5, PM10, carbon monoxide, nitrogen dioxide, ozone, dust, UV index and the European Air Quality Index.

## 3. Data cleaning

- **Missing values:** 26 rows lack PM10. All are from Riyadh during hazardous pollution, and one holds the highest PM2.5 in the dataset (624 µg/m³). They are left out of training but kept on the dashboard, so the worst readings stay visible.
- **Removed inputs:** the European AQI and the hazardous-event flag. The index is calculated partly from PM2.5, so using it would hand the model part of the answer. Accuracy is almost the same without it.
- **Added inputs:** hour of day and month.

## 4. Data validation

`air_quality/data.py` runs eight checks before training and stops if any fail. They include one row per city and hour, no gaps in any city's timeline, no negative readings, PM2.5 rarely above PM10, and valid coordinates.

## 5. Modelling

The model is a Random Forest with 30 trees and a maximum depth of 12, trained on 50,000 rows to keep the deployed file small. Linear regression is the baseline.

Neighbouring hours in one city are nearly identical, so a random split puts near-copies of the test data into training. Two harder tests are reported alongside it:

<!-- RESULTS:START -->
| Test | Random Forest MAE | Random Forest R² | Linear Regression MAE |
|---|---:|---:|---:|
| Random 80/20 split (optimistic) | 2.35 | 0.983 | 11.27 |
| Last 60 days, trained on earlier data | 3.21 | 0.950 | 9.50 |
| Cities never seen in training (5-fold mean) | 4.24 | 0.940 | 13.26 |

MAE is in µg/m³. The hardest group of unseen cities (Cairo, Istanbul, Lahore, Moscow, Riyadh, Seoul) has an MAE of 11.59.
<!-- RESULTS:END -->

**What this means**

- The random split makes the model look almost twice as accurate as it is in a new city.
- It still clearly beats linear regression in every test.
- Accuracy varies by place. Check it against local readings before relying on it somewhere new.

## 6. The final product

A Streamlit dashboard with:

- a world map of the latest PM2.5 reading in each city;
- trends and a ranking of the most polluted cities, filtered by city and date;
- a form that estimates PM2.5 from entered readings.

## Run it

```bash
pip install -r requirements.txt
python train_model.py       # validate, evaluate, train, refresh this README
streamlit run app.py
python -m pytest            # needs: pip install pytest
```

GitHub Actions repeats the validation, training and tests on every push.

```text
air_quality/data.py       loading, validation, features
train_model.py            evaluation and training
app.py                    dashboard
pm25_model_small.pkl      trained model
reports/metrics.json      every result shown above, per city group
tests/                    data, leakage and dashboard tests
```

## Limitations and next steps

- One year of data cannot show whether a seasonal pattern repeats.
- PM10 physically includes PM2.5, so the model depends on a PM10 sensor being present.
- A true forecast would need past readings and weather as inputs.

**Author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
