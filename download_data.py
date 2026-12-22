"""Download the BBC News Topic dataset (2,225 articles, 5 classes)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'bbc-text.csv'
URL = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/bbc-text.csv'

def main():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        print('Downloading BBC News dataset...')
        df = pd.read_csv(URL)
        df.to_csv(DATA, index=False)
    else:
        df = pd.read_csv(DATA)
    # Normalize the official dataset's columns to the project schema.
    if 'text' not in df.columns or 'category' not in df.columns:
        if {'text', 'label'}.issubset(df.columns):
            df = df.rename(columns={'label': 'category'})
        elif {'news', 'type'}.issubset(df.columns):
            df = df.rename(columns={'news': 'text', 'type': 'category'})
        else:
            raise ValueError(f'Unexpected columns: {list(df.columns)}')
    df = df[['text', 'category']].dropna()
    df['text'] = df['text'].astype(str)
    df['category'] = df['category'].astype(str).str.lower().replace({'tech':'technology'})
    df.to_csv(DATA, index=False)
    print(f'Saved {len(df)} rows to {DATA}')
    print(df['category'].value_counts())

if __name__ == '__main__':
    main()
