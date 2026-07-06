# Quick Start

This guide launches the local Streamlit dashboard and verifies that the saved model files can be loaded.

## Run The App

```bash
pip install -r requirements.txt
python verify_models.py
streamlit run app.py
```

Open the app at:

```text
http://localhost:8501
```

On Windows, you can also run:

```text
setup.bat
```

## Demo Customer

Try this profile in the Segment Assignment page:

| Field | Value |
|---|---:|
| Annual income | 75,000 |
| Recency | 45 |
| Young children at home | 1 |
| Teenagers at home | 0 |
| Wines | 400 |
| Fruits | 200 |
| Meat | 500 |
| Fish | 100 |
| Sweets | 0 |
| Gold | 0 |
| Web visits per month | 8 |
| Web purchases | 10 |
| Catalog purchases | 2 |
| Store purchases | 3 |
| Deal purchases | 2 |

Expected segment:

```text
Digital Enthusiasts
```

The customer has high web activity and a large web purchase share, so the result should be digital-oriented rather than catalog-oriented.

## Pages

| Page | Purpose |
|---|---|
| Overview Dashboard | Segment size, revenue contribution, and business overview |
| Segment Assignment | Customer form and real-time segment prediction |
| Model & Strategy | Clustering metrics and segment-level marketing actions |

## Included Files

```text
app.py                 Main Streamlit application
requirements.txt      Python packages
verify_models.py      Checks that model artifacts load correctly
setup.bat             Windows launch helper
imputer.joblib        Saved preprocessing model
scaler.joblib         Saved scaling model
pca.joblib            Saved PCA transformer
final_model.joblib    Saved K-Means clustering model
```

## Troubleshooting

If model loading fails, check that all four `.joblib` files are in the same folder as `app.py`.

If Streamlit is missing, run:

```bash
pip install -r requirements.txt
```

If port 8501 is already in use, run:

```bash
streamlit run app.py --server.port 8502
```
