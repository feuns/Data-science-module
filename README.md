# Detecting false data injection attacks in IIoT traffic

Dataset: UKMNCT_IIoT_FDIA, created by A K M Ahasan Habib, Mohammad Kamrul Hasan, Rosilah Hassan, Shayla Islam and Huda Saleh Abbas (Universiti Kebangsaan Malaysia). I did not create this data.

> Habib, A. K. M. A., Hasan, M. K., Hassan, R., Islam, S., & Abbas, H. S. (2025). False data injection attack dataset for classification, identification, and detection for IIoT in Industry 5.0. *Data in Brief*, 61, 111692. https://doi.org/10.1016/j.dib.2025.111692
> Dataset record: https://doi.org/10.5281/zenodo.14864902 (licence: Creative Commons Attribution 4.0 International). `data/UKMNCT_IIoT_FDIA.csv` is included unmodified; all analysis is my own.

# Note
You may have to create an /output folder if one isn't created

## Run the dashboard

1. Install Python 3.10 or later.
2. Open a terminal in root folder.
3. (Recommended) create a virtual environment: `python -m venv .venv`, then activate it (Windows `.venv\Scripts\activate`, macOS/Linux `source .venv/bin/activate`).
4. `pip install -r requirements.txt`
5. `streamlit run app.py` and open http://localhost:8501 if the browser does not open by itself.

`output/`, `model/` and `data/processed/` are included, so the app starts straight away. If the saved model cannot be loaded (different scikit-learn version) the app retrains it automatically.

## Run notebook

`pip install notebook`, then `jupyter notebook fdia_notebook.ipynb` from root and choose **Run All** (about 2 to 4 minutes). Run it from root, because it reads `data/UKMNCT_IIoT_FDIA.csv` by relative path.

## Regenerate every output from the scripts (optional)

Run from root, in this order:

1. `python src/dataset_analysis.py` audit, labels, missing values, repeated-record counts, EDA plots
2. `python src/repeated_records.py` what the repeated feature vectors look like
3. `python src/randomforest.py` all 90 runs (about 1 minute) -> `output/model_evaluation_results.csv`
4. `python src/feature_importance.py` impurity and permutation importance, SHAP, port-removal test (about 3 minutes)
5. `python src/train_final_model.py` saves the models in `model/`, writes `data/processed/`
6. `python src/onehot_check.py` logistic regression with one-hot encoding
7. `python src/graphs.py` report figures

`src/regression.py` (first single logistic-regression baseline) and `src/stratified_split.py` (split summaries) are independent.
