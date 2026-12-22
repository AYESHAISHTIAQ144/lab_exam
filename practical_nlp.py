"""Run the individual NLP practical tasks interactively."""
import re, string
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from nlp_utils import preprocess_text, linguistic_analysis, ensure_nltk_resources


def main():
    ensure_nltk_resources()
    text = input('Enter a news paragraph: ').strip()
    if not text:
        print('Please enter some text.'); return
    print('\n1) Lowercase:\n', text.lower())
    print('\n2) Regex URL/number removal:\n', re.sub(r'https?://\S+|\d+', ' ', text.lower()))
    print('\n3) Punctuation removal:\n', text.translate(str.maketrans('', '', string.punctuation)))
    print('\n4) Tokenization and stopword removal + lemmatization:\n', preprocess_text(text))
    pos, entities = linguistic_analysis(text)
    print('\n5) POS TAGGING:')
    for word, tag in pos: print(f'{word:20} {tag}')
    print('\n6) NAMED ENTITIES:')
    print(pd.DataFrame(entities).to_string(index=False) if entities else 'No named entities detected.')
    docs = [text, text + ' News report and latest updates.']
    bow = CountVectorizer(); bm = bow.fit_transform(docs)
    tfidf = TfidfVectorizer(); tm = tfidf.fit_transform(docs)
    print('\n7) BAG OF WORDS FEATURES:', bow.get_feature_names_out()[:30].tolist())
    print('BoW matrix:\n', bm.toarray())
    print('\n8) TF-IDF FEATURES:', tfidf.get_feature_names_out()[:30].tolist())
    print('TF-IDF matrix:\n', tm.toarray())

if __name__ == '__main__': main()
