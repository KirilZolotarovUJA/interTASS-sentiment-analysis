import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline

df_train = pd.read_csv("data/train.csv", index_col="ID", dtype_backend="pyarrow")

pipeline = make_pipeline(
    TfidfVectorizer(),
    LogisticRegressionCV(max_iter=10000, l1_ratios=(0,), use_legacy_attributes=False),
)
pipeline.fit(df_train["TEXT"], df_train["TARGET"])

df_test = pd.read_csv("data/test.csv", dtype_backend="pyarrow", index_col="ID")
df_test["TARGET"] = pipeline.predict(df_test["TEXT"])

df_test.to_csv("sklearn-TfidfVectorizer-LogisticRegressionCV.csv", columns=["TARGET"])
