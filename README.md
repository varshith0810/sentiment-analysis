# sentiment-analysis

Combining Logistic Regression and Naive Bayes with Word Embeddings for Improved Sentiment Analysis

## What this project does
A Jupyter notebook implementation that combines GloVe word embeddings and TF–IDF features, trains Logistic Regression and Multinomial Naive Bayes models, and uses a stacking classifier to improve Twitter sentiment classification. This is useful for researchers and practitioners exploring hybrid feature/model approaches for binary sentiment tasks.

## Contents
- `model2.ipynb` — the full notebook with data loading, preprocessing, embedding creation (GloVe via gensim), TF–IDF vectorization, hyperparameter search (GridSearchCV) for Logistic Regression and Naive Bayes, stacking classifier construction and evaluation, and example predictions.

## Key ideas implemented
- Preprocessing with NLTK (tokenization, stopword removal) and contractions expansion.
- Word-level GloVe embeddings (100-d) used as dense features for Logistic Regression.
- TF–IDF (unigrams + bigrams) used as sparse features for Multinomial Naive Bayes.
- Grid search for hyperparameter tuning (C for LR, alpha for NB).
- StackingClassifier to combine LR and NB predictions into a final logistic regression meta-estimator.
- Evaluation with accuracy and classification report; visualization of metrics with a heatmap.

## Dependencies
The notebook uses standard Python ML/NLP libraries. Install with:
```bash
python -m pip install --upgrade pip
pip install numpy scipy scikit-learn nltk gensim matplotlib seaborn pandas contractions
```
Notes:
- The notebook downloads NLTK datasets (twitter_samples, punkt, stopwords) at runtime if not present.
- Gensim will download / load the pre-trained `glove-wiki-gigaword-100` model via its API.

## How to run
1. Clone the repository:
```bash
git clone https://github.com/varshith0810/sentiment-analysis.git
cd sentiment-analysis
```
2. (Recommended) Create and activate a Python virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
.venv\Scripts\activate      # Windows
```
3. Install dependencies (see Dependencies section).
4. Open the notebook:
```bash
jupyter notebook model2.ipynb
```
5. Run the cells top-to-bottom. The notebook downloads required NLTK corpora and the GloVe vectors on first run.

## Expected outputs / example
- Best hyperparameters reported for LR and NB (via GridSearchCV).
- Stacking model accuracy and a classification report (precision/recall/f1) printed.
- A heatmap visualizing the class metrics.
- Example prediction for a custom sentence at the end of the notebook.

## Notes & suggestions
- The notebook currently converts combined sparse/dense features to dense arrays before stacking (np.clip and .toarray()). For larger datasets, keeping sparse representations or using feature pipelines that handle mixed types is recommended to save memory.
- Consider adding a `requirements.txt` or `environment.yml` to make environment setup reproducible.
- Add a short `LICENSE` file if you want to clarify reuse terms.
- If you want the notebook to run non-interactively, I can help convert key parts into a Python script with a CLI and a `predict()` function.

## License
Add a license file (e.g., MIT) if you want others to reuse the code. I did not add one on your behalf.
