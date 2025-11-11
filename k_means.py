import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

# --- 1. Cargar el set de datos Iris ---
dataset = pd.read_csv('iris.csv')

# Seleccionamos las 4 características numéricas (columnas 0, 1, 2, 3)
X = dataset.iloc[:, 0:4].values

# --- 2. Usar el método del codo para encontrar el número óptimo de clústeres ---
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_) # inertia_ calcula el WCSS

# Graficar el método del codo
print("Mostrando el gráfico del Método del Codo (Ciérralo para continuar)...")
plt.plot(range(1, 11), wcss)
plt.title('Método del Codo (Elbow Method) para Iris')
plt.xlabel('Número de clústeres (K)')
plt.ylabel('WCSS')
plt.show()

# --- 3. Entrenar el modelo K-Means en el dataset ---
# Basado en el codo, el K óptimo es 3
optimal_k = 3
kmeans = KMeans(n_clusters = optimal_k, init = 'k-means++', random_state = 42)
y_kmeans = kmeans.fit_predict(X) # y_kmeans asigna cada fila a un clúster (0, 1, o 2)

# --- 4. Visualizar los clústeres ---
# Nota: Entrenamos con 4 dimensiones (X), pero solo podemos graficar 2.
# Usaremos 'petal.length' (índice 2) y 'petal.width' (índice 3) para la visualización.

print(f"Mostrando la visualización de {optimal_k} clústeres...")
plt.scatter(X[y_kmeans == 0, 2], X[y_kmeans == 0, 3], s = 100, c = 'red', label = 'Clúster 1 (Setosa?)')
plt.scatter(X[y_kmeans == 1, 2], X[y_kmeans == 1, 3], s = 100, c = 'blue', label = 'Clúster 2 (Versicolor?)')
plt.scatter(X[y_kmeans == 2, 2], X[y_kmeans == 2, 3], s = 100, c = 'green', label = 'Clúster 3 (Virginica?)')

# Dibujar los centroides
# Seleccionamos las dimensiones 2 y 3 de los centroides
plt.scatter(kmeans.cluster_centers_[:, 2], kmeans.cluster_centers_[:, 3], s = 300, c = 'yellow', label = 'Centroides')

plt.title('Clústeres de Iris (K=3)')
plt.xlabel('Longitud del pétalo (petal.length)')
plt.ylabel('Anchura del pétalo (petal.width)')
plt.legend()
plt.show()

print("Análisis de clustering completado.")