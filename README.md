# Bike Sharing Demand Classification

This repository studies hourly bike rental demand with the UCI Bike Sharing Dataset. The project contains the M1 data-preparation notebook and M2 supervised-learning, clustering, and chronological holdout evaluation.

## Repository structure

```text
Bike_Sharing_ML/
|-- Bike_Sharing_Classification_M1 (1).ipynb
|-- Bike_Sharing_Classification_M2.ipynb
|-- data/
|   |-- bike_sharing_hourly.csv
|   |-- hour.csv
|   `-- m2_*.csv
|-- figures/
|   `-- m2_*.png and M1 visualizations
|-- README.md
`-- .gitignore
```

## Dataset

The source dataset contains 17,379 hourly observations and 14 columns. Relevant attributes include the date and time, season, holiday, working day, weather conditions, temperature, humidity, wind speed, and total rentals (`cnt`).

The local data is stored in `data/bike_sharing_hourly.csv`. If it is unavailable, M1/M2 can download UCI dataset 275 through `ucimlrepo`.

## Milestone 1: preparation

The M1 notebook covers:

- Dataset loading and quality checks
- Exploratory analysis and correlation analysis
- Chronological 80/20 train/test split
- Binary target creation
- Feature selection
- A leakage-safe preprocessing pipeline
- Final validation

### M1 target and split

- Low Demand: `cnt <= 130`
- High Demand: `cnt > 130`
- Training threshold: median of the training target, 130 rentals/hour
- Training set: 13,891 observations
- Chronological test set: 3,488 observations
- First test date: 7 August 2012
- No calendar dates overlap between the two partitions

`cnt`, `atemp`, and other direct target/redundancy attributes are not used as predictors.

### M1 preprocessing

- Median imputation and standardization for `temp` and `windspeed`
- Zero humidity converted to missing and median-imputed
- One-hot encoding for season and weekday
- One 0/1 column for each binary feature
- Ordinal encoding for weather severity
- Sine/cosine encoding for hour and month
- Final transformed size: 21 features

## Milestone 2: models and clustering

The M2 notebook reproduces the M1 split and uses five chronological, whole-calendar-day cross-validation folds on the training period.

### Supervised classifiers

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine

For tuning, Balanced Accuracy is the primary metric. Accuracy, F1, and ROC-AUC are reported as supporting metrics. Hyperparameters and preprocessing are learned only from training-period CV folds.

### Unsupervised learning

M2 compares three clustering families:

- K-Means
- Agglomerative clustering
- DBSCAN

The K-Means, Agglomerative, and DBSCAN experiments use a representative 2,500-hour training-only sample for internal validation. Silhouette, Davies-Bouldin, and Calinski-Harabasz scores are reported where defined.

Centroid-distance features from K-Means are tested with tuned Random Forest and SVM pipelines. Cluster fitting, preprocessing, and distance scaling remain inside chronological CV folds.

### Final chronological holdout

After model selection is frozen, M2 fits the final pipelines on all training observations and evaluates them once on the 7 August-December 2012 holdout:

- Balanced Accuracy
- Accuracy
- Precision
- Recall
- F1
- ROC-AUC
- Classification reports
- Confusion matrices
- ROC curves

The test set is not used to select models, `k`, features, or thresholds.

## Main visualizations

M1 visualizations:

- [Rental demand distribution](<figures/distribution.png>)
- [Average rentals by hour](<figures/average_rentals_hours.png>)
- [Average rentals by season](<figures/average_rentals_season.png>)
- [Correlation matrix](<figures/correlation_matrix.png>)

M2 visualizations include:

- [Tuned-model comparison](<figures/m2_tuned_models_comparison.png>)
- [Baseline versus tuned](<figures/m2_baseline_vs_tuned.png>)
- [Chronological CV stability](<figures/m2_cv_fold_stability.png>)
- [Tuned-model ranking](<figures/m2_model_ranking.png>)
- [Clustering PCA comparison](<figures/m2_clustering_pca_comparison.png>)
- [Clustering Silhouette comparison](<figures/m2_clustering_silhouette_comparison.png>)
- [K-Means classifier comparison](<figures/m2_kmeans_classifier_comparison.png>)
- [Final confusion matrices](<figures/m2_final_confusion_matrices.png>)
- [Final ROC curves](<figures/m2_final_roc_curves.png>)
- [Final K-Means impact](<figures/m2_final_kmeans_impact.png>)

## Exported M2 results

The notebooks write CSV summaries and predictions to `data/`, including:

- Logistic Regression, Decision Tree, Random Forest, and SVM CV summaries
- Hyperparameter tuning results
- Combined supervised comparisons
- Fold-level chronological CV scores
- Clustering internal metrics
- K-Means supervised augmentation comparison
- Final holdout metrics and predictions
- Final holdout classification reports
- K-Means holdout impact

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo jupyter
```

For Windows/Anaconda, CPU thread limits can be set before launching Jupyter:

```bash
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set LOKY_MAX_CPU_COUNT=1
jupyter notebook
```

## Running the project

1. Start Jupyter in the repository root.
2. Run `Bike_Sharing_Classification_M1 (1).ipynb` for data understanding and preparation.
3. Run `Bike_Sharing_Classification_M2.ipynb` for supervised learning, clustering, and final holdout evaluation.
4. Restart and run all cells in sequence.

All paths are relative to the repository root.

## Interpretation and limitations

The test set contains a higher High Demand prevalence than the training set, due to system growth and seasonality. Cross-validation selection scores are not independent test estimates. Results should therefore distinguish clearly between training-period model-selection scores and the single final chronological holdout.

Missing hours are documented rather than synthesized. Zero humidity values are imputed inside training-fitted pipelines. Clustering configurations are exploratory and do not establish that clusters correspond to Low or High Demand classes.
