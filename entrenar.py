# ==============================================================================
# ENTRENAMIENTO ML Y PREPARACIÓN DE RECORRIDOS PESQUEROS (ENERO 2026)
# ==============================================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("📂 1. Cargando y uniendo las 3 partes de la base de datos...")

archivos = [
    "embarcaciones_enero_1.csv",
    "embarcaciones_enero_2.csv",
    "embarcaciones_enero_3.csv"
]

columnas_necesarias = [
    "rnpa", "nombre_embarcacion", "puerto_base", "estado_republica",
    "ultima_transmision", "latitud", "longitud", "velocidad", "rumbo"
]

try:
    dfs = [pd.read_csv(a, usecols=columnas_necesarias, low_memory=False) for a in archivos]
    df = pd.concat(dfs, ignore_index=True)
    df.columns = df.columns.str.strip().str.lower()
    print(f"✅ Registros cargados: {len(df):,}")
except FileNotFoundError as e:
    print(f"❌ Error al leer CSV: {e}")
    exit()

# 2. Limpieza y tipos numéricos
df = df.dropna(subset=["ultima_transmision", "latitud", "longitud", "velocidad", "rumbo"]).copy()
for col in ["latitud", "longitud", "velocidad", "rumbo"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["latitud", "longitud", "velocidad", "rumbo"]).copy()

df["nombre_embarcacion"] = df["nombre_embarcacion"].fillna("Sin nombre").astype(str).str.strip()
df["rnpa"] = df["rnpa"].fillna(0).astype(int)
df["puerto_base"] = df["puerto_base"].fillna("No especificado").astype(str).str.strip()
df["estado_republica"] = df["estado_republica"].fillna("No especificado").astype(str).str.strip()

# 3. Fechas y hora
fechas_utc = pd.to_datetime(df["ultima_transmision"], errors="coerce", utc=True)
df = df.dropna(subset=["ultima_transmision"]).copy()
df["fecha_hora"] = fechas_utc.dt.tz_convert("America/Mexico_City").dt.tz_localize(None)
df = df.dropna(subset=["fecha_hora"]).copy()
df["fecha"] = df["fecha_hora"].dt.date
df["hora"] = df["fecha_hora"].dt.hour.astype(int)

# 4. Etiqueta de fase operativa pesquera para entrenar
# 0 = Fondeada / En puerto (< 0.5 nudos)
# 1 = Faena / Maniobra pesquera (0.5 a < 3.5 nudos)
# 2 = Tránsito / Navegación activa (>= 3.5 nudos)
condiciones = [
    df["velocidad"] < 0.5,
    (df["velocidad"] >= 0.5) & (df["velocidad"] < 3.5),
    df["velocidad"] >= 3.5
]
df["fase_operativa"] = np.select(condiciones, [0, 1, 2], default=0)

# 5. Muestra balanceada (sin el problema de groupby().apply() en pandas nuevo)
print("⚖️ 2. Preparando muestra balanceada para entrenamiento...")
df_muestra = pd.concat(
    [
        grupo.sample(n=min(len(grupo), 30000), random_state=42)
        for _, grupo in df.groupby("fase_operativa")
    ],
    ignore_index=True
)

features = ["latitud", "longitud", "velocidad", "rumbo", "hora"]
X = df_muestra[features]
y = df_muestra["fase_operativa"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 6. Entrenar modelo
print("🧠 3. Entrenando RandomForestClassifier...")
modelo = RandomForestClassifier(
    n_estimators=80,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
print("\n📊 Reporte:\n", classification_report(y_test, y_pred))

# 7. Predecir fase en los recorridos y guardar ambos archivos ligeros
print("🗺️ 4. Generando recorridos y guardando archivos .pkl...")
df = df.sort_values(["rnpa", "fecha_hora"]).reset_index(drop=True)
df["fase_predicha"] = modelo.predict(df[features]).astype(int)

joblib.dump(modelo, "modelo_pesquero.pkl", compress=3)
df.to_pickle("recorridos_enero.pkl", compression="gzip")

print("✅ ¡Listo! Se generaron 'modelo_pesquero.pkl' y 'recorridos_enero.pkl'.")