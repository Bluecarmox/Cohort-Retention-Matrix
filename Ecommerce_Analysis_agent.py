import pandas as pd
import numpy as np

df = pd.read_csv("ecommerce_transactions.csv")

df = df.dropna(subset=["CustomerID"])

df["ItemDescription"] = (
    df["ItemDescription"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df["OrderDate"] = pd.to_datetime(df["OrderDate"])

df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

df["TotalSpend"] = df["Quantity"] * df["UnitPrice"]

max_date = df["OrderDate"].max()

rfm = df.groupby("CustomerID").agg(
    Recency=("OrderDate", lambda x: (max_date - x.max()).days),
    Frequency=("TransactionID", "nunique"),
    Monetary=("TotalSpend", "sum")
).reset_index()

rfm["R_Score"] = pd.qcut(
    rfm["Recency"],
    5,
    labels=[5,4,3,2,1]
).astype(int)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1,2,3,4,5]
).astype(int)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1,2,3,4,5]
).astype(int)

def customer_segment(row):
    r = row["R_Score"]
    f = row["F_Score"]

    if r >= 4 and f >= 4:
        return "Champions"
    elif r >= 3 and f >= 3:
        return "Loyal Customers"
    elif r <= 2 and f >= 3:
        return "At-Risk"
    else:
        return "Needs Attention"

rfm["Customer_Segment"] = rfm.apply(customer_segment, axis=1)

df["OrderMonth"] = df["OrderDate"].dt.to_period("M")

df["CohortMonth"] = (
    df.groupby("CustomerID")["OrderMonth"]
    .transform("min")
)

order_year = df["OrderMonth"].dt.year
order_month = df["OrderMonth"].dt.month

cohort_year = df["CohortMonth"].dt.year
cohort_month = df["CohortMonth"].dt.month

df["CohortIndex"] = (
    (order_year - cohort_year) * 12
    + (order_month - cohort_month)
)

cohort_data = (
    df.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
    .nunique()
    .reset_index()
)

cohort_counts = cohort_data.pivot_table(
    index="CohortMonth",
    columns="CohortIndex",
    values="CustomerID"
)

cohort_sizes = cohort_counts.iloc[:, 0]

retention = cohort_counts.divide(cohort_sizes, axis=0) * 100

retention = retention.round(2)

summary = pd.DataFrame({
    "Metric": [
        "Total Transactions",
        "Unique Customers",
        "Total Revenue",
        "Average Order Value"
    ],
    "Value": [
        len(df),
        df["CustomerID"].nunique(),
        round(df["TotalSpend"].sum(), 2),
        round(df["TotalSpend"].mean(), 2)
    ]
})

print("\n" + "=" * 60)
print("EXECUTIVE SUMMARY")
print("=" * 60)
print(summary)

print("\n" + "=" * 60)
print("RFM SEGMENTATION")
print("=" * 60)
print(rfm)

print("\n" + "=" * 60)
print("COHORT RETENTION (%)")
print("=" * 60)
print(retention)

print("\nAnalysis completed successfully!")

print("Report generated successfully!")

# ============================================================
# ACKNOWLEDGEMENT
# ============================================================
# This project was developed using the Pandas and NumPy libraries
# to perform data cleaning, customer segmentation (RFM Analysis),
# and Cohort Retention Analysis on an e-commerce transaction dataset.
#
# Pandas Functions & Methods Used:
#
# pd.read_csv()         -> Reads the CSV dataset into a DataFrame.
# dropna()              -> Removes rows containing missing CustomerID values.
# astype()              -> Converts data to a specified data type.
# str.strip()           -> Removes leading and trailing whitespaces from strings.
# str.upper()           -> Converts item descriptions to uppercase.
# pd.to_datetime()      -> Converts the OrderDate column into datetime format.
# groupby()             -> Groups data based on CustomerID or Cohort values.
# agg()                 -> Calculates multiple summary statistics for each group.
# reset_index()         -> Converts grouped indices back into regular columns.
# max()                 -> Returns the maximum value (latest order date).
# nunique()             -> Counts unique Transaction IDs or Customer IDs.
# sum()                 -> Computes total spending or revenue.
# rank()                -> Assigns rankings before quantile binning.
# pd.qcut()             -> Divides data into five equal-frequency quantile groups.
# apply()               -> Applies the customer segmentation function row-wise.
# transform()           -> Returns each customer's first purchase month.
# dt.to_period("M")     -> Converts dates into monthly periods.
# dt.year / dt.month    -> Extracts year and month from datetime values.
# pivot_table()         -> Creates the cohort retention matrix.
# divide()              -> Calculates customer retention percentages.
# round()               -> Rounds numerical values to two decimal places.
# DataFrame()           -> Creates the Executive Summary table.
# len()                 -> Counts the total number of transactions.
#
# NumPy:
#
# NumPy is imported because Pandas is built on top of NumPy and relies on
# NumPy arrays for efficient data storage and computation. Although no
# NumPy-specific functions (such as np.where(), np.select(), or np.mean())
# are directly used in this implementation, importing NumPy is a common
# practice in data analysis projects and provides support for numerical
# operations if the project is extended in the future.
# ============================================================
