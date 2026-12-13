# for data manipulation
import pandas as pd
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")
print("Dataset loaded successfully.")

# Drop identifier columns (not useful for modeling)
df.drop(columns=["Unnamed: 0", "CustomerID"], inplace=True)

# Fix the misspelt category in Gender
df["Gender"] = df["Gender"].replace("Fe Male", "Female")

# Remove rows that are duplicates once the identifiers are gone
df.drop_duplicates(inplace=True)

# NOTE: text columns are intentionally left as raw strings.
# The training pipeline one-hot-encodes them, and the Streamlit app also sends
# raw strings, so training and serving stay consistent.

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) purchase ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("Train rows:", Xtrain.shape[0], "Test rows:", Xtest.shape[0])
