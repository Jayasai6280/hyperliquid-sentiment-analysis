import pandas as pd
import matplotlib.pyplot as plt

# Read datasets
fear_greed = pd.read_csv("datasets/fear_greed_index (1).csv")
historical = pd.read_csv("datasets/historical_data (1).csv")

# Convert date columns
fear_greed["date"] = pd.to_datetime(fear_greed["date"])

historical["Timestamp IST"] = pd.to_datetime(
    historical["Timestamp IST"],
    dayfirst=True
)

# Create date column
fear_greed["date"] = fear_greed["date"].dt.date
historical["date"] = historical["Timestamp IST"].dt.date

# Print sample
print(fear_greed[["date", "classification"]].head())

print(historical[["date", "Closed PnL"]].head())
# Merge datasets using date
merged_data = pd.merge(
    historical,
    fear_greed[["date", "classification"]],
    on="date",
    how="left"
)

print("\nMerged Dataset")
print(merged_data[["date", "classification", "Closed PnL"]].head())
# Average Closed PnL by Market Sentiment
avg_pnl = merged_data.groupby("classification")["Closed PnL"].mean()

print("\nAverage Closed PnL by Sentiment")
print(avg_pnl)
# Number of trades by sentiment
trade_count = merged_data["classification"].value_counts()

print("\nNumber of Trades by Sentiment")
print(trade_count)
# Average PnL Chart
avg_pnl.plot(kind="bar")

plt.title("Average Closed PnL by Market Sentiment")
plt.xlabel("Market Sentiment")
plt.ylabel("Average Closed PnL")

plt.tight_layout()
plt.savefig("average_closed_pnl_by_sentiment.png")
plt.show()
trade_count.plot(kind="bar")

plt.title("Number of Trades by Market Sentiment")
plt.xlabel("Market Sentiment")
plt.ylabel("Number of Trades")

plt.tight_layout()
plt.savefig("number_of_trades_by_sentiment.png")
plt.show()
# Total Profit/Loss by Market Sentiment
total_pnl = merged_data.groupby("classification")["Closed PnL"].sum()

print("\nTotal Closed PnL by Sentiment")
print(total_pnl)
total_pnl.plot(kind="bar")

plt.title("Total Closed PnL by Market Sentiment")
plt.xlabel("Market Sentiment")
plt.ylabel("Total Closed PnL")

plt.tight_layout()
plt.savefig("total_closed_pnl_by_sentiment.png")
plt.show()