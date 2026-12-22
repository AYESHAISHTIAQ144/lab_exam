"""Streamlit interface for the BBC News topic classifier and NLP analysis."""
from pathlib import Path
import json
import joblib
import streamlit as st
from nlp_utils import preprocess_text, linguistic_analysis

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'models' / 'best_model.joblib'
INFO_PATH = ROOT / 'models' / 'model_info.json'

st.set_page_config(page_title='BBC News Classifier', page_icon='📰', layout='wide')
st.title('📰 BBC News Multiclass Text Classification')
st.caption('NLP practical project | Ariba Latif | FA24-BBD-095')
if not MODEL_PATH.exists():
    st.error('Trained model not found. Run `python download_data.py` and then `python train_model.py` in the project folder.')
    st.stop()
model = joblib.load(MODEL_PATH)
info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
st.info(f"Loaded model: {info.get('best_model', 'Trained classifier')} | Classes: {', '.join(info.get('classes', []))}")
text = st.text_area('Enter or paste a news article:', height=220, placeholder='Paste a news story here...')
if st.button('Analyze and Predict', type='primary'):
    if len(text.strip()) < 20:
        st.warning('Please enter a longer news sample (at least 20 characters).')
    else:
        clean = preprocess_text(text)
        prediction = model.predict([clean])[0]
        st.success(f'Predicted category: **{prediction.title()}**')
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba([clean])[0]
            st.subheader('Class probabilities')
            st.bar_chart({str(c): float(p) for c, p in zip(model.classes_, probs)})
        with st.expander('View preprocessing output'):
            st.write(clean)
        with st.expander('View POS tagging and Named Entity Recognition'):
            pos, entities = linguistic_analysis(text)
            st.write('**Part-of-Speech tags**')
            st.dataframe([{'Word': w, 'POS Tag': tag} for w, tag in pos], use_container_width=True)
            st.write('**Named entities**')
            st.dataframe(entities, use_container_width=True) if entities else st.write('No named entities detected.')
st.sidebar.header('Project details')
st.sidebar.write('Dataset: BBC News Topic Dataset')
st.sidebar.write('Records: 2,225 | Categories: 5')
st.sidebar.write('Features: Bag of Words and TF-IDF')
st.sidebar.write('Models compared: Naive Bayes, Logistic Regression, Linear SVM')
st.sidebar.write('Student: Ariba Latif')
st.sidebar.write('Registration: FA24-BBD-095')
