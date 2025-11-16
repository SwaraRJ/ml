import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt


iris = load_iris()


df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target


df['species_name'] = iris.target_names[iris.target]


label_encoder = LabelEncoder()
df['species_numeric'] = label_encoder.fit_transform(df['species_name'])

print("Converted categories to numeric values:")
print(df[['species_name', 'species_numeric']].head())


plt.figure(figsize=(8, 6))
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'], 
            c=df['species_numeric'], s=60)

plt.title('Scatter Plot of Iris Dataset')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.grid(True)
plt.show()
