import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# All your data loading and preprocessing steps...
df = pd.read_excel('choco.xlsx')
print("Initial DataFrame head:")
print(df.head())
print("\nDataFrame info:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

num_cols = df.select_dtypes(include=np.number).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())
print("\nMissing values after handling:")
print(df.isnull().sum())

features = ['Purchase Amount']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nOriginal data:")
print(X[:5])
print("\nScaled data:")
print(X_scaled[:5])

# --- Elbow Method Plot (Saving to a file) ---
wcss = []
max_k = 10
for i in range(1, max_k + 1):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
plt.figure(figsize=(10, 6))
plt.plot(range(1, max_k + 1), wcss, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
plt.xticks(range(1, max_k + 1))
plt.grid(True)
# Replace plt.show() with plt.savefig()
plt.savefig('elbow_method_plot.png')
print("\nElbow Method plot saved as 'elbow_method_plot.png'")
plt.close() # Close the figure to free up memory

# --- K-Means and Cluster Analysis ---
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
cluster_labels = kmeans_final.fit_predict(X_scaled)
df = pd.read_excel('choco.xlsx')
df['Purchase Amount'] = df['Purchase Amount'].fillna(df['Purchase Amount'].mean())
df['Cluster'] = cluster_labels
print("\nAverage Purchase Amount per Cluster:")
print(df.groupby('Cluster')['Purchase Amount'].mean())

# --- Cluster Visualization Plot (Saving to a file) ---
plt.figure(figsize=(12, 8))
colors = ['skyblue', 'salmon', 'lightgreen']
cluster_labels_sorted = sorted(df['Cluster'].unique())
for cluster, color in zip(cluster_labels_sorted, colors):
    cluster_data = df[df['Cluster'] == cluster]
    plt.hist(
        cluster_data['Purchase Amount'],
        bins=15,
        alpha=0.7,
        label=f'Cluster {cluster}',
        color=color,
        edgecolor='black'
    )
plt.title('Distribution of Purchase Amount for Each Cluster')
plt.xlabel('Purchase Amount')
plt.ylabel('Frequency')
plt.legend(title='Cluster')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
# Replace plt.show() with plt.savefig()
plt.savefig('cluster_visualization.png')
print("\nCluster visualization plot saved as 'cluster_visualization.png'")
plt.close() # Close the figure to free up memory