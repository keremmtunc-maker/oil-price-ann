import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

# =========================
# DATA DOWNLOAD
# =========================

oil = yf.download("CL=F", start="2020-01-01", end="2025-01-01")
gold = yf.download("GC=F", start="2020-01-01", end="2025-01-01")
copper = yf.download("HG=F", start="2020-01-01", end="2025-01-01")
sp500 = yf.download("^GSPC", start="2020-01-01", end="2025-01-01")
usd = yf.download("DX-Y.NYB", start="2020-01-01", end="2025-01-01")

# =========================
# DATAFRAME
# =========================

data = pd.DataFrame({
    "Oil": oil["Close"],
    "Gold": gold["Close"],
    "Copper": copper["Close"],
    "SP500": sp500["Close"],
    "USD": usd["Close"]
})

data.dropna(inplace=True)

print("\nDATA:")
print(data.head())

# =========================
# VISUALIZATION
# =========================

data.plot(figsize=(12,6))

plt.title("Market Variables")
plt.xlabel("Date")
plt.ylabel("Price")

plt.savefig("market_variables.png")

plt.show()

# =========================
# NORMALIZATION
# =========================

scaler = MinMaxScaler()

normalized_data = scaler.fit_transform(data)

normalized_df = pd.DataFrame(
    normalized_data,
    columns=data.columns
)

print("\nNORMALIZED DATA:")
print(normalized_df.head())

# =========================
# CORRELATION MATRIX
# =========================

correlation = normalized_df.corr()

print("\nCORRELATION MATRIX:")
print(correlation)

plt.figure(figsize=(8,6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.savefig("correlation_matrix.png")

plt.show()

# =========================
# INPUT / OUTPUT
# =========================

X = normalized_df[["Gold", "Copper", "SP500", "USD"]]

y = normalized_df["Oil"]

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# ANN MODEL
# =========================

model = MLPRegressor(
    hidden_layer_sizes=(16,8),
    activation='relu',
    max_iter=150,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# MODEL SCORE
# =========================

score = model.score(X_test, y_test)

print("\nMODEL SCORE:")
print(score)

# =========================
# LOSS GRAPH
# =========================

plt.plot(model.loss_curve_)

plt.title("Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")

plt.savefig("loss_graph.png")

plt.show()

# =========================
# SENSITIVITY ANALYSIS
# =========================

sample = X_test.iloc[0:1].copy()

original_prediction = model.predict(sample)

sample["Copper"] *= 1.01

new_prediction = model.predict(sample)

change = (
    (new_prediction - original_prediction)
    / original_prediction
) * 100

print("\nSENSITIVITY ANALYSIS:")
print("Copper +1% → Output Change %:")
print(change)

# =========================
# CONCLUSION
# =========================

print("\nPROJECT COMPLETED")