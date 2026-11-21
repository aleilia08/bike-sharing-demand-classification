# Bike Sharing Demand Classification

This project prepares the UCI Bike Sharing dataset for binary classification of hourly bike rental demand. It covers Milestone 1 of the machine-learning workflow: data understanding, exploratory analysis, target definition, feature selection, and preprocessing.

## Project contents

| File | Description |
|---|---|
| `Bike_Sharing_Classification_M1 (1).ipynb` | Main analysis notebook |
| `data/bike_sharing_hourly.csv` | Local copy of the hourly dataset |
| `data/hour.csv` | Original hourly dataset file |
| `figures/*.png` | Exploratory-analysis visualizations |

## Dataset

The dataset contains **17,379 hourly observations** and 14 columns, including:

- Date and time attributes: `dteday`, `yr`, `mnth`, `hr`, `weekday`
- Calendar attributes: `season`, `holiday`, `workingday`
- Weather attributes: `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
- Rental count: `cnt`

The data originate from the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). The notebook uses the local `data/bike_sharing_hourly.csv` when available and can download a copy from UCI otherwise.

## Analysis workflow

The notebook:

1. Loads and inspects the data.
2. Checks data types, missing values, duplicates, calendar completeness, and unusual values.
3. Explores rental demand by hour, season, temperature, and weather.
4. Examines correlations between numerical variables.
5. Creates a binary target:
   - `0` — Low Demand
   - `1` — High Demand
6. Splits observations chronologically using complete calendar days.
7. Selects predictors while avoiding target leakage and redundant features.
8. Fits a scikit-learn preprocessing pipeline using training data only.
9. Validates the processed data for finite values, correct shapes, and date separation.

## Key results

- The training set contains **13,891 observations** and the test set contains **3,488 observations**.
- The training-set median of **130 rentals per hour** is used as the classification threshold.
- No calendar dates overlap between training and testing data.
- Ten original predictors are retained:
  `mnth`, `hr`, `season`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `hum`, and `windspeed`.
- The ten predictors are transformed into **21 numerical features**.
- `atemp` is excluded because it is almost perfectly correlated with `temp`.
- `cnt` is excluded because it defines the target; `casual` and `registered` are also excluded to prevent leakage.

## Preprocessing

- Numerical features use median imputation and standardization.
- Zero humidity values are treated as missing and imputed with the training median.
- Nominal features use one-hot encoding.
- `weathersit` uses ordinal encoding.
- Hour and month use sine/cosine cyclical encoding.
- All preprocessing parameters are fitted on the training set and then applied to the test set.

## Visualizations

### Rental demand distribution

![Rental demand distribution](<figures/distribution.png>)

### Average rentals by hour

![Average rentals by hour](<figures/average_rentals_hours.png>)

### Average rentals by season

![Average rentals by season](<figures/average_rentals_season.png>)

### Correlation matrix

![Correlation matrix](<figures/correlation_matrix.png>)

## Running the notebook

Create a Python environment and install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo jupyter
```

Open the notebook:

```bash
jupyter notebook "Bike_Sharing_Classification_M1 (1).ipynb"
```

Run all cells from top to bottom. The notebook includes assertions that verify the final dataset shapes, labels, feature count, finite values, and chronological separation.

## Limitations and next steps

The source data contain 165 missing hourly records and some zero-humidity readings. Missing hours are documented rather than synthesized, while zero humidity is handled in the preprocessing pipeline. Demand also shifts over time: the test period contains a higher share of high-demand observations because of system growth and seasonality.

The next milestone should train and compare classification models using time-aware validation and metrics such as balanced accuracy, F1-score, and ROC-AUC.
