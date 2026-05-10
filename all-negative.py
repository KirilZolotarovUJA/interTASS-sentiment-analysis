import pandas as pd

df_test = pd.read_csv("data/test.csv", index_col="ID", dtype_backend="pyarrow")
df_test["TARGET"] = "N"
df_test.to_csv("all-negative.csv", columns=["TARGET"])
