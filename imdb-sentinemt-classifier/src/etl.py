import pandas as pd
import re
from sklearn.model_selection import train_test_split

def extract(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
    return df

def transform(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def prepare_data(path):
    data = extract(path)
    clean = data["review"].apply(transform)
    X = clean
    y = data['sentiment']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = prepare_data("../data/IMDB Dataset.csv")
    print(X_train.shape)
    print(y_train.value_counts())


