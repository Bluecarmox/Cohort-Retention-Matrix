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

with pd.ExcelWriter("Ecommerce_Analysis_Report.xlsx") as writer:
    summary.to_excel(
        writer,
        sheet_name="Executive Summary",
        index=False
    )
    rfm.to_excel(
        writer,
        sheet_name="RFM Segmentation",
        index=False
    )
    retention.to_excel(
        writer,
        sheet_name="Cohort Retention (%)"
    )

print("Report generated successfully!")
