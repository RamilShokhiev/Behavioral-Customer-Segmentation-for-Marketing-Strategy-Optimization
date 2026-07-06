# Project Summary

This project packages a customer segmentation analysis into an interactive Streamlit dashboard. It is designed to show both the modeling workflow and the business interpretation of the resulting customer groups.

## Main Components

| File | Purpose |
|---|---|
| `Model Code.ipynb` | Data preparation, feature engineering, clustering, validation, and model export |
| `app.py` | Streamlit dashboard for segment overview and customer assignment |
| `verify_models.py` | Small script for checking saved model artifacts |
| `requirements.txt` | Reproducible Python dependencies |
| `Raport.docx` | Written report |
| `.joblib` files | Saved preprocessing and clustering objects |

## App Pages

| Page | Description |
|---|---|
| Overview Dashboard | Segment sizes, revenue share, and high-level business context |
| Segment Assignment | Form-based customer segmentation using the saved model pipeline |
| Model & Strategy | Model comparison metrics and marketing recommendations |

## Modeling Pipeline

```text
Customer data
    -> feature engineering
    -> median imputation
    -> standard scaling
    -> PCA
    -> K-Means clustering
    -> segment label and recommendation
```

## Segments

| Cluster | Segment |
|---:|---|
| 0 | Digital Browsers with Kids |
| 1 | Variety Seekers |
| 2 | Teen-Focused Families |
| 3 | Premium Catalog Buyers |
| 4 | Digital Enthusiasts |

## Current Model Metrics

| Metric | Value |
|---|---:|
| Silhouette Score | 0.190 |
| Davies-Bouldin Index | 1.600 |
| Calinski-Harabasz Score | 426.0 |
| High-value validation AUC | 0.951 |

## Notes Before Publishing

- Add a `LICENSE` file if the project will be public.
- Keep the saved model versions aligned with `requirements.txt`.
- Clean notebook outputs before committing if you want a lighter repository.
- Consider adding a screenshot of the dashboard to the README.
