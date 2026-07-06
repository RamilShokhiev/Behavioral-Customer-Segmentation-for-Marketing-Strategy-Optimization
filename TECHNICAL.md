# Technical Notes

This document summarizes the modeling pipeline and the Streamlit implementation.

## Architecture

```text
Streamlit UI
    |
    |-- customer form
    |-- dashboard charts
    |-- model metrics
    |
Feature engineering
    |
    |-- imputer.joblib
    |-- scaler.joblib
    |-- pca.joblib
    |
final_model.joblib
    |
Segment profile and marketing recommendation
```

The application loads the saved preprocessing objects and K-Means model with `joblib`. Streamlit caching is used so the artifacts are loaded once per app session.

## Model Artifacts

| File | Object |
|---|---|
| `imputer.joblib` | `SimpleImputer` with median strategy |
| `scaler.joblib` | `StandardScaler` |
| `pca.joblib` | PCA transformer with 7 retained components |
| `final_model.joblib` | K-Means model with 5 clusters |

The artifacts were created with scikit-learn 1.5.2. Use Python 3.10 to 3.12 and the pinned requirements for the most reproducible setup.

## Input Features

The app form collects:

- Income
- Recency
- Children and teenagers at home
- Spending by product category
- Purchases by channel
- Monthly web visits

These raw values are converted into the 10 clustering features expected by the saved preprocessing pipeline:

```python
cluster_features = [
    "IncomeLog",
    "Recency",
    "NumWebVisitsMonth",
    "NumDealsPurchases_Share",
    "NumWebPurchases_Share",
    "NumCatalogPurchases_Share",
    "NumStorePurchases_Share",
    "WebIntensity",
    "SpendDiversity",
    "FamilyDependents",
]
```

## Feature Engineering

| Feature | Description |
|---|---|
| `IncomeLog` | `log1p` transformation of income |
| `TotalSpent` | Sum of all product spending columns |
| `TotalPurchases` | Sum of deal, web, catalog, and store purchases |
| Channel shares | Purchase channel divided by total purchases |
| `SpendDiversity` | `1 - sum(category_share ** 2)` |
| `WebIntensity` | Web purchases plus monthly web visits |
| `FamilyDependents` | Children plus teenagers at home |

Prediction flow:

```text
Raw input -> engineered features -> imputer -> scaler -> PCA -> K-Means prediction
```

## Cluster Mapping

```python
cluster_mapping = {
    0: "Digital Browsers with Kids",
    1: "Variety Seekers",
    2: "Teen-Focused Families",
    3: "Premium Catalog Buyers",
    4: "Digital Enthusiasts",
}
```

The segment labels are business interpretations of the cluster profiles. They should be reviewed when the model is retrained.

## Model Comparison

| Model | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|
| K-Means | 5 | 0.190 | 1.600 | 426.0 |
| Agglomerative | 5 | 0.146 | 1.932 | 343.8 |
| Gaussian Mixture | 5 | 0.104 | 3.381 | 246.4 |
| DBSCAN | 1 | N/A | N/A | N/A |

K-Means was selected because it had the strongest internal clustering metrics among the tested options and produced interpretable segment profiles.

## Validation Note

The high-value customer AUC of 0.951 is a secondary validation check. It shows that the engineered behavior features are strongly related to spend level. It does not prove that the segment strategy will improve campaign performance. That would require campaign testing or holdout validation.

## Extending The Project

When adding new features:

1. Add the form input in `page_segment_assignment`.
2. Add the derived feature in `engineer_features`.
3. Retrain the imputer, scaler, PCA, and clustering model in the notebook.
4. Replace all saved `.joblib` files together.
5. Update the segment profile definitions in `load_segment_profiles`.

## Suggested Tests

Useful lightweight tests for this project:

- Verify that all model files load successfully.
- Check that `engineer_features` returns all required cluster features.
- Check that a sample customer prediction returns one of the five known cluster IDs.
- Smoke-test that Streamlit starts and returns a healthy status.
