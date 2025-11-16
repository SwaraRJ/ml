import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"


columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 
           'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv(url, names=columns)


cols_with_zero_as_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_with_zero_as_missing:
    df[col].replace(0, df[col].median(), inplace=True)


scaler = StandardScaler()
X = df.drop('Outcome', axis=1)
X_scaled = scaler.fit_transform(X)


kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)


print("\nCluster vs Outcome Distribution:")
print(df[['Cluster', 'Outcome']].value_counts())


plt.figure(figsize=(8, 6))
plt.scatter(df['Glucose'], df['BMI'], c=df['Cluster'], cmap='viridis', marker='o')
plt.title("K-Means Clustering on Diabetes Dataset")
plt.xlabel("Glucose")
plt.ylabel("BMI")
plt.colorbar(label="Cluster")
plt.show()

# Print centroids
print("\nCluster Centers (Scaled):")
print(kmeans.cluster_centers_)
