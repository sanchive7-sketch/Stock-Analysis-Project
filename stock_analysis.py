import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("stock_details_5_years.csv")

print("Dataset Loaded Successfully")
print("Rows, Columns:", df.shape)

# Data Cleaning
df = df.drop_duplicates()
df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values("Date")

print("\nAvailable Companies:", len(df["Company"].unique()))

company = input("\nEnter Company Symbol (Example: AAPL, MSFT, TSLA): ").upper()

stock = df[df["Company"] == company]

if stock.empty:
    print("Company not found. Using first company.")
    company = df["Company"].unique()[0]
    stock = df[df["Company"] == company]

print(f"\nSelected Company: {company}")
print("Records:", len(stock))

stock = stock.dropna()

# ==========================
# Closing Price Graph
# ==========================
plt.figure(figsize=(12, 6))
plt.plot(stock["Date"], stock["Close"])
plt.title(f"{company} Closing Price Trend")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.tight_layout()
plt.savefig("closing_price.png")
plt.close()

# ==========================
# Volume Graph
# ==========================
plt.figure(figsize=(12, 6))
plt.plot(stock["Date"], stock["Volume"])
plt.title(f"{company} Trading Volume")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.tight_layout()
plt.savefig("volume.png")
plt.close()

# ==========================
# Heatmap
# ==========================
plt.figure(figsize=(8, 6))

sns.heatmap(
    stock[["Open", "High", "Low", "Close", "Volume"]].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("heatmap.png")
plt.close()

# ==========================
# Machine Learning
# ==========================
X = stock[["Open", "High", "Low", "Volume"]]
y = stock["Close"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n===== MODEL RESULTS =====")
print("Mean Absolute Error :", round(mae, 4))
print("R2 Score            :", round(r2, 4))

# ==========================
# Prediction Graph
# ==========================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Close Price")
plt.ylabel("Predicted Close Price")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("prediction.png")
plt.close()

# ==========================
# Future Prediction
# ==========================
latest = stock.iloc[-1]

future_data = pd.DataFrame({
    "Open": [latest["Open"]],
    "High": [latest["High"]],
    "Low": [latest["Low"]],
    "Volume": [latest["Volume"]]
})

future_price = model.predict(future_data)

print("\nPredicted Next Close Price:", round(float(future_price[0]), 2))

# Save Results
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

results.to_csv("prediction_results.csv", index=False)

print("\nFiles Generated Successfully!")
print("✓ closing_price.png")
print("✓ volume.png")
print("✓ heatmap.png")
print("✓ prediction.png")
print("✓ prediction_results.csv")