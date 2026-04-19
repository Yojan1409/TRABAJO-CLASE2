print("Proyecto Final - IA")
print("Alumno: Yojan Lavado Limaylla")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

datos = {
    "edad": [22, 25, 47, 52, 46, 56, 28, 34, 40, 31],
    "ingreso": [2000, 2500, 5000, 6000, 5500, 6500, 2800, 3200, 4000, 3100],
    "gasto_mensual": [300, 350, 700, 800, 750, 900, 400, 450, 600, 420],
    "compra": [0, 0, 1, 1, 1, 1, 0, 0, 1, 0]
}

df = pd.DataFrame(datos)

print("\nPrimeros datos del dataset:")
print(df.head())

print("\nInformación del dataset:")
print("Cantidad de filas y columnas:", df.shape)
print("Nombres de columnas:", list(df.columns))
print("Tipos de datos:")
print(df.dtypes)

print("\nValores nulos por columna:")
print(df.isnull().sum())

df["edad"] = df["edad"].fillna(df["edad"].mean())
df["ingreso"] = df["ingreso"].fillna(df["ingreso"].mean())
df["gasto_mensual"] = df["gasto_mensual"].fillna(df["gasto_mensual"].mean())

def media_manual(lista):
    return sum(lista) / len(lista)

def mediana_manual(lista):
    lista_ordenada = sorted(lista)
    n = len(lista_ordenada)
    if n % 2 == 0:
        return (lista_ordenada[n // 2 - 1] + lista_ordenada[n // 2]) / 2
    else:
        return lista_ordenada[n // 2]

def varianza_manual(lista):
    media = media_manual(lista)
    suma = 0
    for x in lista:
        suma += (x - media) ** 2
    return suma / (len(lista) - 1)

def desviacion_manual(lista):
    return varianza_manual(lista) ** 0.5

ingresos = df["ingreso"].tolist()

print("\nResultados de ingreso")
print("Media manual:", round(media_manual(ingresos), 2))
print("Mediana manual:", round(mediana_manual(ingresos), 2))
print("Varianza manual:", round(varianza_manual(ingresos), 2))
print("Desviación manual:", round(desviacion_manual(ingresos), 2))

print("\nResultados con NumPy")
print("Media con NumPy:", round(np.mean(df["ingreso"]), 2))
print("Mediana con NumPy:", round(np.median(df["ingreso"]), 2))
print("Varianza con NumPy:", round(np.var(df["ingreso"], ddof=1), 2))
print("Desviación con NumPy:", round(np.std(df["ingreso"], ddof=1), 2))

media_ingreso = np.mean(df["ingreso"])
desviacion_ingreso = np.std(df["ingreso"], ddof=1)

limite_inferior = media_ingreso - 2 * desviacion_ingreso
limite_superior = media_ingreso + 2 * desviacion_ingreso

atipicos = df[(df["ingreso"] < limite_inferior) | (df["ingreso"] > limite_superior)]

print("\nValores atípicos detectados con desviación estándar:")
print(atipicos)

sns.histplot(df["ingreso"], kde=True)
plt.title("Histograma de ingresos")
plt.xlabel("Ingreso")
plt.ylabel("Frecuencia")
plt.show()

sns.scatterplot(x=df["edad"], y=df["ingreso"])
plt.title("Gráfico de dispersión: edad vs ingreso")
plt.xlabel("Edad")
plt.ylabel("Ingreso")
plt.show()

vector1 = np.array([1, 2, 3])
vector2 = np.array([4, 5, 6])

print("\nVectores")
print("Vector 1:", vector1)
print("Vector 2:", vector2)

producto_punto = np.dot(vector1, vector2)
norma_vector1 = np.linalg.norm(vector1)

print("Producto punto:", producto_punto)
print("Norma del vector 1:", round(norma_vector1, 2))

A = np.array([[2, 1], [1, 3]])
B = np.array([8, 13])

solucion = np.linalg.solve(A, B)

print("\nSistema de ecuaciones lineales")
print("Matriz A:")
print(A)
print("Vector B:")
print(B)
print("Solución:")
print(solucion)

X = df[["edad", "ingreso", "gasto_mensual"]]
y = df["compra"]

scaler = StandardScaler()
X_normalizado = scaler.fit_transform(X)

print("\nDatos normalizados:")
print(X_normalizado)

X_train, X_test, y_train, y_test = train_test_split(
    X_normalizado, y, test_size=0.2, random_state=42
)

modelo = LogisticRegression()
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)

print("\nPredicciones:", y_pred)
print("Precisión:", accuracy_score(y_test, y_pred))

nuevo_dato = pd.DataFrame({
    "edad": [30],
    "ingreso": [3000],
    "gasto_mensual": [450]
})

nuevo_dato_normalizado = scaler.transform(nuevo_dato)

prediccion = modelo.predict(nuevo_dato_normalizado)
probabilidad = modelo.predict_proba(nuevo_dato_normalizado)

print("\nNuevo dato:")
print(nuevo_dato)

if prediccion[0] == 1:
    print("Resultado: Compra")
else:
    print("Resultado: No compra")

print("Probabilidad:", probabilidad)