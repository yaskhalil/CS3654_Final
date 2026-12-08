# python3 -m backend.pipeline.bronze
"""get the data"""
from pathlib import Path
import pandas as pd
import kagglehub

# download
path = kagglehub.dataset_download("mahoora00135/flights")

print("Dataset status: ", path)
df_raw = pd.read_csv(Path(path) / "flights.csv")
df_raw.to_csv("data/bronze/flights.csv", index=False)
print("Bronze layer created successfully.")
