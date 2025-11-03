import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import pickle
from src.f1_scripts import read_clean_data, find_deltas

filtered_df, drivers, circuits = read_clean_data()

X = filtered_df[['qualify_pos']]
y = find_deltas(filtered_df)

model = GradientBoostingRegressor()
model.fit(X,y)

with open("f1_model.pkl", "wb") as f:
    pickle.dump(model, f)