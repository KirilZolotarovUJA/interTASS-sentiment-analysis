import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df_train = pd.read_csv("data/train.csv", index_col="ID", dtype_backend="pyarrow")

pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression())
pipeline.fit(df_train["TEXT"], df_train["TARGET"])

df_test = pd.read_csv("data/test.csv", dtype_backend="pyarrow", index_col="ID")
df_test["TARGET"] = pipeline.predict(df_test["TEXT"])

df_test.to_csv("sklearn-TfidfVectorizer-LogisticRegression.csv", columns=["TARGET"])
