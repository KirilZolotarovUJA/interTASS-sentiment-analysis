import numpy as np
import pandas as pd
import spacy
from sklearn.linear_model import LogisticRegressionCV

nlp = spacy.load("es_core_news_md")

df_train = pd.read_csv("data/train.csv", index_col="ID", dtype_backend="pyarrow")
df_train["DOC"] = df_train["TEXT"].map(nlp)
df_train["VEC"] = df_train["DOC"].map(lambda doc: doc.vector)

model = LogisticRegressionCV(
    max_iter=10000, l1_ratios=(0,), use_legacy_attributes=False
)
model.fit(np.vstack(df_train["VEC"]), df_train["TARGET"])

df_test = pd.read_csv("data/test.csv", index_col="ID", dtype_backend="pyarrow")
df_test["DOC"] = df_test["TEXT"].map(nlp)
df_test["VEC"] = df_test["DOC"].map(lambda doc: doc.vector)

df_test["TARGET"] = model.predict(np.vstack(df_test["VEC"]))
df_test.to_csv(
    "spacy-es_core_news_md-sklearn-LogisticRegressionCV.csv", columns=["TARGET"]
)
