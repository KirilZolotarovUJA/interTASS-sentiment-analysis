import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

df_train = pd.read_csv("data/train.csv", index_col="ID", dtype_backend="pyarrow")

pipeline = make_pipeline(TfidfVectorizer(), SVC())
pipeline.fit(df_train["TEXT"], df_train["TARGET"])

df_test = pd.read_csv("data/test.csv", dtype_backend="pyarrow", index_col="ID")
df_test["TARGET"] = pipeline.predict(df_test["TEXT"])

df_test.to_csv("sklearn-TfidfVectorizer-SVC.csv", columns=["TARGET"])
