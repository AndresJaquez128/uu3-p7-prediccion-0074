print("JAQUEZ ANDRES NC 0074")

# =====================================================
# EJEMPLO 30: PREDICCION DEL PRECIO DE UN AUTO
# A partir de los años de antiguedad
# Aprendizaje Supervisado - Regresion Lineal
# =====================================================

# 1. IMPORTAR LIBRERIAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS
np.random.seed(42)

# Antiguedad de los automoviles en años
antiguedad = np.random.uniform(0, 15, 30)

# Precios simulados en pesos mexicanos
# Un auto nuevo tiene un precio aproximado de $350,000
# El precio disminuye conforme aumenta su antiguedad
precios = (
    350000
    - 16000 * antiguedad
    + np.random.normal(0, 18000, 30)
)

# Evitar precios negativos
precios = np.maximum(precios, 20000)

# Crear DataFrame
datos = pd.DataFrame({
    'Antiguedad_anios': antiguedad,
    'Precio_auto_MXN': precios
})

print("PRIMEROS 5 AUTOMOVILES:")
print(datos.head())

# 3. SEPARAR DATOS DE ENTRENAMIENTO Y PRUEBA
X = datos[['Antiguedad_anios']]
y = datos['Precio_auto_MXN']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. REALIZAR PREDICCIONES
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("\nRESULTADOS DEL MODELO")
print(f"Error cuadratico medio (MSE): {mse:.2f}")
print(f"Coeficiente de determinacion R2: {r2:.3f}")

print(
    f"\nFormula aprendida: Precio = "
    f"{modelo.intercept_:.2f} + "
    f"({modelo.coef_[0]:.2f} * Antiguedad)"
)

# 7. PREDECIR EL PRECIO DE UN AUTO NUEVO
nueva_antiguedad = pd.DataFrame({
    'Antiguedad_anios': [5]
})

precio_predicho = modelo.predict(nueva_antiguedad)

print(
    f"\nPara un auto de 5 años de antiguedad, "
    f"el precio estimado es: "
    f"${precio_predicho[0]:,.2f} MXN"
)

# 8. VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

sns.scatterplot(
    x=X_train['Antiguedad_anios'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

sns.scatterplot(
    x=X_test['Antiguedad_anios'],
    y=y_test,
    color='red',
    s=80,
    marker='X',
    label='Prueba'
)

# Linea de regresion
x_linea = pd.DataFrame({
    'Antiguedad_anios': np.linspace(0, 15, 100)
})

y_linea = modelo.predict(x_linea)
plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Linea del modelo'
)

# Nueva prediccion
plt.scatter(
    5,
    precio_predicho[0],
    color='orange',
    s=150,
    marker='*',
    label='Nueva prediccion'
)

plt.title(
    'Prediccion del precio de un automovil JAQUEZ NC 0074',
    fontsize=14,
    fontweight='bold'
)

plt.xlabel('Antiguedad del automovil (años)')
plt.ylabel('Precio del automovil (MXN)')
plt.legend()
plt.tight_layout()
plt.savefig('grafica_precio_auto_0074.png')
plt.show()

print("JAQUEZ ANDRES NC 0074")