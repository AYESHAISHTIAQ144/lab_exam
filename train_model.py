"""Train and evaluate BBC News multiclass text classifiers."""
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from nlp_utils import preprocess_text

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'bbc-text.csv'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'


def main():
    if not DATA.exists():
        raise FileNotFoundError('Dataset not found. First run: python download_data.py')
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA).dropna(subset=['text', 'category'])
    df = df.drop_duplicates(subset=['text']).copy()
    df['category'] = df['category'].astype(str).str.lower().replace({'tech':'technology'})
    df['clean_text'] = df['text'].apply(preprocess_text)
    df = df[df['clean_text'].str.strip().ne('')]
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['category'], test_size=0.20, random_state=42, stratify=df['category'])

    # Demonstrate both required numerical text representations using training data only.
    bow = CountVectorizer(max_features=5000)
    bow_train = bow.fit_transform(X_train)
    tfidf_demo = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_train = tfidf_demo.fit_transform(X_train)
    print('BoW matrix shape:', bow_train.shape)
    print('TF-IDF matrix shape:', tfidf_train.shape)

    models = {
        'Multinomial Naive Bayes': Pipeline([('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2))), ('clf', MultinomialNB())]),
        'Logistic Regression': Pipeline([('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2))), ('clf', LogisticRegression(max_iter=2000, random_state=42))]),
        'Linear SVM': Pipeline([('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2))), ('clf', LinearSVC())]),
    }
    rows, fitted = [], {}
    for name, model in models.items():
        print(f'\nTraining {name}...')
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        rows.append({'model': name, 'accuracy': acc})
        fitted[name] = model
        print(f'{name} accuracy: {acc:.4f}')
        print(classification_report(y_test, pred, zero_division=0))
    results = pd.DataFrame(rows).sort_values('accuracy', ascending=False)
    results.to_csv(RESULTS / 'model_comparison.csv', index=False)
    best_name = results.iloc[0]['model']
    best_model = fitted[best_name]
    predictions = best_model.predict(X_test)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    (RESULTS / 'classification_report.json').write_text(json.dumps(report, indent=2))
    with open(MODELS / 'best_model.joblib', 'wb') as f:
        joblib.dump(best_model, f)
    (MODELS / 'model_info.json').write_text(json.dumps({'best_model': best_name, 'classes': list(best_model.classes_), 'rows_used': int(len(df))}, indent=2))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, xticks_rotation=45, cmap='Blues')
    ax.set_title(f'Confusion Matrix — {best_name}')
    fig.tight_layout(); fig.savefig(RESULTS / 'confusion_matrix.png', dpi=160); plt.close(fig)
    print('\nModel comparison:')
    print(results.to_string(index=False))
    print(f'\nBest model saved: {best_name}')
    print('Artifacts saved in models/ and results/.')

if __name__ == '__main__':
    main()
