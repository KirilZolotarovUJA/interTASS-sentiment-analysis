import numpy as np
import pandas as pd
import spacy
from gensim.models import KeyedVectors
from sklearn.linear_model import LogisticRegressionCV

kv = KeyedVectors.load_word2vec_format("SBW-vectors-300-min5.bin", binary=True)

nlp = spacy.load("es_core_news_md")
nlp.vocab.vectors = spacy.vocab.Vectors(
    data=kv.vectors,
    keys=kv.index_to_key,
)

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
    "spacy-es_core_news_md-SBW-embeddings-sklearn-LogisticRegressionCV.csv",
    columns=["TARGET"],
)
