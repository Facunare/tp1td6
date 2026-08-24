# el Host es re gil - PELOTUDO
# 3° inciso punto 1
import pandas as pd


df = pd.read_csv('DataSet.csv')

df.info()
# detectamos que la columna "TotalCharges" esta registrada con valores str, por lo que debemos convertirla a float64.
print(df[pd.to_numeric(df['TotalCharges'], errors='coerce').isna()])
# observamos que las filas con valores no numéricos en la columna 'TotalCharges' tienen en común que el valor del feature 'tenure' es 0.
print(df[df['tenure'] == 0])
# verificamos que las filas con los valores no numéricos son aquellas con tenure = 0.
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.info()
'''
Esto sucede porque la columna "TotalCharges" tiene valores que no son numéricos, por ejemplo en la fila 488 hay un espacio vacío (" "), el cual se interpreta como un valor str. Estos datos aparecen cuando el valor del feature 'tenure' es 0. Para solucionar el problema pasamos los datos no numéricos a un NaN, y luego convertimos la columna a float64.
Si estas anomalías no se detectan a tiempo podrian haber errores en la ejecución, dado que algunos modelos (MinMaxScaler/StandardScaler) requieren que los datos sean puramente numéricos. 
'''


"""
Ejercicio 2. Preprocesamiento y prevención de Data Leakage

Momento del Train/Test Split:
La división de los datos en conjuntos de entrenamiento (Train) y testeo (Test) debe realizarse antes de cualquier operación
de preprocesamiento, como la imputación de valores nulos, el escalado de características, etc.

Razón y prevención de Data Leakage:
Los parámetros de transformación (como la mediana para imputar nulos, o la media y desviación estándar para el escalado) deben 
calcularse sobre X_train. Luego, estos parámetros calculados se aplican (transform) sobre el conjunto de X_test.

Problema conceptual al invertir el orden:
Si aplicamos el escalado o la imputación antes de realizar la división de datos, estaríamos introduciendo Data Leakage. 
Esto sucede porque las métricas de los datos de prueba terminarían contaminando el proceso de entrenamiento. 
Como consecuencia, el modelo obtendría métricas que tienden a ser más optimistas, que no reflejan la realidad, y que fallan
al introducir nuevos datos.

"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Carga del dataset 
df = pd.read_csv('DataSet.csv')

# Convertir TotalCharges a numérico (ya que para clientes nuevos, puede que la celda aparezca vacía '')
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Como el ID no aporta información o valor predictivo, eliminamos la columna
if 'customerID' in df.columns:
    df = df.drop(columns=['customerID'])

# Separamos las variables explicativas (X) y target (y)
X = df.drop(columns=['Churn'])
y = df['Churn'].map({'Yes': 1, 'No': 0})  


# Separamos los datos de entrenamiento y testeo: TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Separamos los nombres de las columnas (sobre X_train) en dos listas según su tipo de dato (numérico o categórico)
col_num = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
col_cat = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

# Imputamos valores nulos (Fit en Train, Transform en Train y Test)
imputer_num = SimpleImputer(strategy='median') #Rellenamos los casilleros vacíos
X_train[col_num] = imputer_num.fit_transform(X_train[col_num])
X_test[col_num] = imputer_num.transform(X_test[col_num])

# 3. FEATURE SCALING (Fit en Train, Transform en Train y Test)
scaler = StandardScaler()
X_train_num_scaled = pd.DataFrame(
    scaler.fit_transform(X_train[col_num]), 
    columns=col_num, 
    index=X_train.index
)
X_test_num_scaled = pd.DataFrame(
    scaler.transform(X_test[col_num]), 
    columns=col_num, 
    index=X_test.index
)

# 4. TRANSFORMACIÓN DE VARIABLES CATEGÓRICAS (One-Hot Encoding)
encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
encoded_train = pd.DataFrame(
    encoder.fit_transform(X_train[col_cat]), 
    columns=encoder.get_feature_names_out(col_cat),
    index=X_train.index
)
encoded_test = pd.DataFrame(
    encoder.transform(X_test[col_cat]), 
    columns=encoder.get_feature_names_out(col_cat),
    index=X_test.index
)

# Unir columnas procesadas
X_train_preprocessed = pd.concat([X_train_num_scaled, encoded_train], axis=1)
X_test_preprocessed = pd.concat([X_test_num_scaled, encoded_test], axis=1)