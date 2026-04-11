# Social Media Sentiment Analysis

This project trains a machine learning model to classify social media text into **positive**, **negative**, or **neutral** sentiment, and provides a simple Dash dashboard for interactive predictions.

## Project Files

- `model.py` - Loads `sentimentdataset.csv`, preprocesses text, trains an SVM-based pipeline with GridSearchCV, and saves `sentiment_pipeline.joblib`.
- `dashboard.py` - Loads the trained pipeline and starts a Dash web app for sentiment prediction.
- `sentimentdataset.csv` - Dataset used for model training.
- `sentiment_pipeline.joblib` - Trained model pipeline artifact.

## Requirements

Install Python dependencies:

```bash
pip install pandas nltk scikit-learn joblib dash plotly
```

Download required NLTK resources (first time only):

```python
import nltk
nltk.download("stopwords")
nltk.download("wordnet")
```

## How to Run

1. **Train and save the model**

   ```bash
   python model.py
   ```

2. **Start the dashboard**

   ```bash
   python dashboard.py
   ```

3. Open the local URL printed by Dash (usually `http://127.0.0.1:8050/`) in your browser.

## Notes

- Make sure `sentimentdataset.csv` is in the same folder as `model.py`.
- `model.py` can take time to run because it performs hyperparameter tuning with cross-validation.
