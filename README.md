# Smart Recruitment Assistant

Predict whether a candidate is looking for a job change, using machine learning on the HR Analytics: Job Change of Data Scientists dataset. Includes the full analysis notebook and a Streamlit app.

Author: Abdallah Sayed

## What is in this repo

- `smart_recruitment_assistant.ipynb`: the analysis and modeling notebook
  - loads `aug_train.csv` (19,158 rows, 14 columns), drops `enrollee_id`, checks missing values and duplicates
  - EDA: target distribution and the main categorical and numeric features, also against the target
  - converts `experience` to a number (`<1` becomes 0, `>20` becomes 21)
  - stratified 80/20 train/test split (`random_state=42`)
  - preprocessing pipeline: median impute + standard scaling for numeric features, most-frequent impute + one-hot encoding for categorical features
  - trains Logistic Regression and Random Forest (both `class_weight="balanced"`) and compares them
  - Random Forest feature importance, a top-10 candidate ranking by predicted probability, and the trained model saved with `joblib` as `recruitment_model.pkl`
- `app.py`: Streamlit app that rebuilds the same pipeline and both models from `aug_train.csv`
  - **Single candidate**: fill in a profile, pick a model, get the probability of looking for a job change
  - **Rank candidates (CSV)**: upload a CSV with the dataset columns and get candidates ranked by probability, with a CSV download
  - **Dataset overview**: counts, averages and a sample of the data
  - the sidebar shows test-set metrics for both models
- `requirements.txt`: Python dependencies

## Results (from the notebook, test set of 3,832 candidates)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.7416 | 0.4880 | 0.7466 | 0.5902 |
| Random Forest | 0.7604 | 0.5167 | 0.5990 | 0.5548 |

Precision, recall and F1 are for the "looking for a job change" class (about 25% of the data). By F1 the notebook picks Logistic Regression as the best model. The top Random Forest feature is `training_hours`.

## Dataset

The dataset is not included. Download **HR Analytics: Job Change of Data Scientists** (Kaggle) and place `aug_train.csv` next to `app.py` and the notebook. Target: `0` = not looking for a job change, `1` = looking for a job change.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first launch trains both models on the dataset, which takes a short while. To run the notebook, open it in Jupyter with the same dependencies installed.

## Note

The model finds patterns in a public dataset. Its output is a probability, not a decision about a person, and should not be the only basis for any hiring decision.

## Tech

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, joblib
