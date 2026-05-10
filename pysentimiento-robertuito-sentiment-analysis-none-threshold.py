import pandas as pd
import pysentimiento

analyzer = pysentimiento.create_analyzer(task="sentiment", lang="es")

df_test = pd.read_csv("data/test.csv", index_col="ID", dtype_backend="pyarrow")
df_test["TARGET"] = analyzer.predict(df_test["TEXT"])
df_test["TARGET"] = df_test["TARGET"].map(
    lambda x: "NONE" if max(x.probas.values()) < 0.55 else x.output
)
df_test["TARGET"] = df_test["TARGET"].map(
    {"NEG": "N", "POS": "P", "NEU": "NEU", "NONE": "NONE"}
)

df_test.to_csv(
    "pysentimiento-robertuito-sentiment-analysis-none-threshold.csv", columns=["TARGET"]
)
