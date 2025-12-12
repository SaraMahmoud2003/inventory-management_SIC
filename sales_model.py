%%writefile sales_model.py

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
import warnings
import pickle



# Replace "data.csv" with the actual path to your data filejn
data = pd.read_csv('data_set/noortech_timeseries_new.csv')


# Try calculating basic sales metrics (handle potential missing columns)
try:
    data['total_revenue']= data['selling_price']*data['quantity_sold']
    total_revenue = data["total_revenue"].sum()
    average_revenue = data["total_revenue"].mean()
except KeyError:
    print("Error: Columns 'unit_price_aed' or 'quantity_sold' not found in data. Please check column names.")
    exit()

# Top 5 selling products (by quantity sold)
try:
    top_selling_products = data.nlargest(5, "quantity_sold")  # Adjust column name if needed
except KeyError:
    print("Error: Column 'quantity' not found in data. Please check column names.")
    top_selling_products = None  # Set to None to avoid displaying empty DataFrame


# Total Profit
try:
  data["total_profit"] = (data["selling_price"] - data["unit_price"]) * data["quantity_sold"]
  total_profit= data["total_profit"].sum()
  top5_profitable = data.sort_values("total_profit", ascending=False).head(5)
except KeyError:
    print("Error: Column 'selling_price' or 'unit_price' or 'quantity_sold' not found in data. Please check column names.")
    total_profit = None
    top5_profitable = None # Set to None to avoid displaying empty DataFrame

# Profit Margin
data["profit_margin"] = ((data["selling_price"] - data["unit_price"]) / data["selling_price"]) * 100
mean_profit_margin= data.groupby("category")["profit_margin"].mean()

#  Demand Ratio
data["demand_ratio"] = data["quantity_sold"] / data["quantity_stock"]
mean_demand_ratio = data.groupby("category")["demand_ratio"].mean()


# ------------------------ Calculate all important metrics for a specific category ------------------------

# Filter by category
def calculate_category_metrics(data, category_name):

    if category_name not in data["category"].unique():
        print(f"\nCategory '{category_name}' not found in the data.")
        return None

    category_df = data[data["category"] == category_name]

    if category_df.empty:
        print(f"\nNo data found for category: {category_name}")
        return None

    # Metrics
    category_total_revenue = category_df["total_revenue"].sum()
    category_avg_revenue = category_df["total_revenue"].mean()

    category_total_profit = category_df["total_profit"].sum()
    category_profit_margin = category_df["profit_margin"]

    category_demand_ratio = category_df["demand_ratio"]

    top_selling = category_df.sort_values("quantity_sold", ascending=False).head(5)
    top_profitable = category_df.sort_values("total_profit", ascending=False).head(5)

    # Return
    return {
        "total_revenue": category_total_revenue,
        "average_revenue": category_avg_revenue,
        "total_profit": category_total_profit,
        "mean_profit_margin": category_profit_margin,
        "mean_demand_ratio": category_demand_ratio,
        "top_selling": top_selling,
        "top_profitable": top_profitable
    }




# ------------------------ Basic Sales Analytics Outputs (if applicable) ------------------------

if not any([total_revenue, average_revenue, top_selling_products,total_profit,top5_profitable,mean_demand_ratio]):  # Check if any metrics were calculated
    print("Warning: Unable to calculate basic sales metrics due to missing data.")
else:
    print("\nTotal Revenue: ${:.2f}".format(total_revenue))
    print("Average Revenue: ${:.2f}".format(average_revenue))
    print("\nTop 5 Selling Products:")
    print(top_selling_products[["product_id", "product_name", "quantity_sold"]].head())
    print("\nTotal Profit: ${:.2f}".format(total_profit))
    print("\nTop 5 Most Profitable Products:")
    print(top5_profitable[["product_id", "product_name", "total_profit"]].head())


    mean_demand_ratio.plot(kind="bar", figsize=(10,5), color="skyblue")
    plt.title("Average Demand Ratio per Category")
    plt.xlabel("Category")
    plt.ylabel("Mean Demand Ratio")
    plt.show()

    mean_profit_margin.plot(kind="bar", figsize=(10,5), color="skyblue")
    plt.title("Average Profit Margin per Category")
    plt.xlabel("Category")
    plt.ylabel("Mean Profit Margin")
    plt.show()