import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('Diwali Sales Data.csv', encoding='unicode_escape')

# 1. Data Cleaning
# Drop unrelated/blank columns
df.drop(['Status', 'unnamed1'], axis=1, inplace=True)
# Drop null values
df.dropna(inplace=True)
# Change data type
df['Amount'] = df['Amount'].astype('int')

# Clean up any state string encoding anomalies if present
df['State'] = df['State'].str.replace('Â\xa0', ' ')

# Let's save the cleaned data just in case
df.to_csv('Cleaned_Diwali_Sales_Data.csv', index=False)

# 2. EDA
# Plot 1: Gender vs Count and Amount
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x='Gender', data=df, ax=axes[0], palette='Set2')
for container in axes[0].containers:
    axes[0].bar_label(container)
axes[0].set_title('Number of Orders by Gender')

sales_gen = df.groupby(['Gender'], as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False)
sns.barplot(x='Gender', y='Amount', data=sales_gen, ax=axes[1], palette='Set2')
axes[1].set_title('Total Revenue by Gender')
plt.tight_layout()
plt.savefig('gender_analysis.png')
plt.close()

# Plot 2: Age Group Analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
age_order = sorted(df['Age Group'].unique())
sns.countplot(data=df, x='Age Group', hue='Gender', order=age_order, ax=axes[0], palette='Pastel1')
for container in axes[0].containers:
    axes[0].bar_label(container)
axes[0].set_title('Orders by Age Group and Gender')

sales_age = df.groupby(['Age Group'], as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False)
sns.barplot(data=sales_age, x='Age Group', y='Amount', ax=axes[1], palette='Pastel1')
axes[1].set_title('Total Revenue by Age Group')
plt.tight_layout()
plt.savefig('age_analysis.png')
plt.close()

# Plot 3: State-wise Sales Analysis (Top 10 States)
plt.figure(figsize=(12, 6))
sales_state = df.groupby(['State'], as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False).head(10)
sns.barplot(data=sales_state, x='State', y='Amount', palette='viridis')
plt.title('Top 10 Revenue Generating States')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('state_analysis.png')
plt.close()

# Plot 4: Occupation Analysis
plt.figure(figsize=(12, 6))
sales_occ = df.groupby(['Occupation'], as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False)
sns.barplot(data=sales_occ, x='Occupation', y='Amount', palette='muted')
plt.title('Revenue by Occupation')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('occupation_analysis.png')
plt.close()

# Plot 5: Product Category Analysis (Top 10)
plt.figure(figsize=(12, 6))
sales_prod = df.groupby(['Product_Category'], as_index=False)['Amount'].sum().sort_values(by='Amount', ascending=False).head(10)
sns.barplot(data=sales_prod, x='Product_Category', y='Amount', palette='flare')
plt.title('Top 10 Product Categories by Revenue')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('product_category_analysis.png')
plt.close()

print("All plots generated and saved successfully!")