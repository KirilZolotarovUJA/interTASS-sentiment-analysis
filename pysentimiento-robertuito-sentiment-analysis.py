import pandas as pd
import pysentimiento

analyzer = pysentimiento.create_analyzer(task="sentiment", lang="es")

df_test = pd.read_csv("data/test.csv", index_col="ID", dtype_backend="pyarrow")
df_test["TARGET"] = analyzer.predict(df_test["TEXT"])
df_test["TARGET"] = df_test["TARGET"].map(lambda x: x.output)
df_test["TARGET"] = df_test["TARGET"].map({"NEG": "N", "POS": "P", "NEU": "NEU"})

df_test.to_csv("pysentimiento-robertuito-sentiment-analysis.csv", columns=["TARGET"])
