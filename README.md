# Customer Segment Intelligence Dashboard

A Streamlit dashboard for behavioral customer segmentation and marketing strategy planning. The project uses a saved clustering pipeline to assign customers to one of five behavioral segments based on spending, channel preference, web engagement, recency, and household structure.

This repository is intended as a portfolio project: it combines an exploratory modeling notebook, reusable model artifacts, and a small interactive application for demonstrating the segmentation workflow.

## What The App Does

- Shows an overview of the five customer segments.
- Assigns a new customer profile to a segment in real time.
- Explains the main behavioral signals behind the assignment.
- Summarizes model quality metrics used during clustering.
- Provides marketing recommendations for each segment.

## Customer Segments

| Segment | Customers | Revenue Share | Main Strategy |
|---|---:|---:|---|
| Premium Catalog Buyers | 539 | 53.3% | Catalog campaigns, VIP retention, early access offers |
| Digital Enthusiasts | 424 | 28.0% | Email retargeting, online offers, digital campaigns |
| Variety Seekers | 402 | 3.2% | Product discovery, bundles, cross-category promotions |
| Digital Browsers with Kids | 361 | 6.3% | Family offers, simplified reordering, kid-focused content |
| Teen-Focused Families | 286 | 9.2% | Seasonal campaigns, family bundles, teen-related offers |

## Methodology

The original dataset contains 2,216 retail customers. After removing duplicates and rows with missing income, 2,012 customers were used for analysis.

The clustering pipeline uses:

- Median imputation for missing values.
- Standard scaling for numeric features.
- PCA to retain about 95% of variance.
- K-Means with 5 clusters as the final segmentation model.

The model was compared with Agglomerative Clustering, Gaussian Mixture, and DBSCAN using internal clustering metrics.

| Metric | Value |
|---|---:|
| Silhouette Score | 0.190 |
| Davies-Bouldin Index | 1.600 |
| Calinski-Harabasz Score | 426.0 |
| High-value validation AUC | 0.951 |

The AUC score is used as a supporting business validation check. It should not be read as a supervised accuracy score for the clusters themselves.

## Project Structure

```text
app.py                 Streamlit application
Model Code.ipynb       Modeling and analysis notebook
Raport.docx            Written project report
requirements.txt       Python dependencies
verify_models.py       Model artifact verification script
setup.bat              Windows setup helper
imputer.joblib         Saved SimpleImputer
scaler.joblib          Saved StandardScaler
pca.joblib             Saved PCA transformer
final_model.joblib     Saved K-Means model
QUICKSTART.md          Short run guide
TECHNICAL.md           Implementation notes
DELIVERABLES.md        Project summary
```

## Setup

Python 3.10 to 3.12 is recommended because the saved scikit-learn artifacts were created with scikit-learn 1.5.2.

```bash
pip install -r requirements.txt
python verify_models.py
streamlit run app.py
```

The app runs locally at:

```text
http://localhost:8501
```

## Feature Engineering

The app derives behavioral features from the customer form:

- `TotalSpent`: total spend across product categories.
- `TotalPurchases`: total purchases across channels.
- Channel shares: deal, web, catalog, and store purchase ratios.
- `SpendDiversity`: distribution of spend across categories.
- `WebIntensity`: web purchases plus monthly website visits.
- `FamilyDependents`: children plus teenagers at home.
- `IncomeLog`: log-transformed income.

The prediction flow is:

```text
Customer input -> feature engineering -> imputation -> scaling -> PCA -> K-Means cluster
```

## Data And Privacy

The Streamlit app does not store user-entered customer data. Inputs are processed locally for the current session only. The app does not call external APIs during prediction.

The training notebook reads the public Customer Personality Analysis dataset from the IBM Skills Network course storage URL.

## Limitations

- The segmentation is based on a cross-sectional customer dataset.
- Cluster interpretation depends on engineered features and business assumptions.
- The saved model artifacts should be regenerated if the feature set changes.
- Internal clustering metrics are useful for comparison, but they do not prove business uplift by themselves.

## License

No open-source license is currently included. Add a `LICENSE` file before distributing or reusing the project publicly.
