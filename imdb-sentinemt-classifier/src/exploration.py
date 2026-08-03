import pandas as pd
df = pd.read_csv('../data/IMDB Dataset.csv')

print("##### count of rows/columns")
print(df.shape)
print("##### column names")
print(df.columns)
##### df head
print(df.head())
##### data types
print(df.info())
##### balance of sentiment
print(df['sentiment'].value_counts())
##### dirty texts
print(df['review'].iloc[0])
##### length of texts
print(df['review'].str.split().str.len().describe())
##### min/max/mean/std
print(df.describe())
##### sum of duplicates
print(df.duplicated().sum())