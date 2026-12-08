# ==============================================================================
# MONITOR DE RECORRIDOS PESQUEROS POR EMBARCACIÓN Y FECHA + ML + GROQ API
# ==============================================================================

import streamlit as st
import pandas as pd
import joblib
from groq import Groq

st.set_page_config(
    page_title="Recorridos Pesqueros • ML + Groq",
    page_icon="🚢",
    layout="wide"
)

# --- Estilo Visual Profesional (Tema Claro Marítimo / Analítico) ---
st.markdown("""
<style>
    .stApp {
        background-color: #f4f7fb;
        color: #0f172a;
    }
    [data-testid="stSidebar"] {
        background-color: #0f2942;
        border-right: 1px solid #1e3a5f;
    }
    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] div[data-baseweb="select"] > div,
    [data-testid="stSidebar"] div[data-baseweb="input"] > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] input::placeholder,
    [data-testid="stSidebar"] span {
        color: #0f172a;
    }
    [data-testid="stSidebar"] label p {
        color: #e2e8f0 !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #dbe4ee;
        border-left: 4px solid #0284c7;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.05);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0f2942 !important;
        font-weight: 700;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #0f4c81 100%);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0369a1 0%, #0b3961 100%);
        transform: translateY(-1px);
    }
    .bitacora-card {
        background-color: #ffffff;
        border: 1px solid #dbe4ee;
        border-left: 5px solid #0284c7;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 3px 12px rgba(15, 41, 66, 0.06);
        margin-top: 8px;
    }
    hr {
        border-color: #cbd5e1 !important;
    }
</style>
""", unsafe_allow_html=True)

# --- 1. API Key de Groq ---
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = ""

# --- 2. Carga de Modelo y Recorridos ---
@st.cache_resource
def cargar_recursos():
    modelo = joblib.load("modelo_pesquero.pkl")
    df_recorridos = pd.read_pickle("recorridos_enero.pkl", compression="gzip")
    df_recorridos["fecha"] = pd.to_datetime(df_recorridos["fecha"]).dt.date
    return modelo, df_recorridos

try:
    modelo, df_all = cargar_recursos()
except Exception as e:
    st.error(f"❌ No se pudieron cargar 'modelo_pesquero.pkl' o 'recorridos_enero.pkl'. Ejecuta primero `python entrenar.py`. Detalle: {e}")
    st.stop()

st.title("🚢 Monitor de Recorridos y Telemetría de Embarcaciones Pesqueras")
st.markdown("Selecciona una embarcación y un día o rango de fechas para visualizar su trayectoria, analizar su telemetría con **Machine Learning** y redactar su bitácora con **Groq API**.")

# --- 3. Selectores en Barra Lateral (Combobox + Periodo) ---
st.sidebar.header("🔎 Búsqueda de Embarcación")

barcos_df = (
    df_all[["rnpa", "nombre_embarcacion", "puerto_base", "estado_republica"]]
    .drop_duplicates(subset=["rnpa"])
    .sort_values("nombre_embarcacion")
    .reset_index(drop=True)
)

opciones_barcos = {
    f"{row['nombre_embarcacion']} (RNPA {row['rnpa']}) — {row['puerto_base']}": int(row["rnpa"])
    for _, row in barcos_df.iterrows()
}

etiqueta_seleccionada = st.sidebar.selectbox(
    "Selecciona o escribe el nombre de la embarcación:",
    options=list(opciones_barcos.keys())
)
rnpa_sel = opciones_barcos[etiqueta_seleccionada]

df_barco = df_all[df_all["rnpa"] == rnpa_sel].copy()

fecha_min = df_barco["fecha"].min()
fecha_max = df_barco["fecha"].max()

rango_fechas = st.sidebar.date_input(
    "Día o rango de fechas:",
    value=(fecha_min, fecha_max),
    min_value=fecha_min,
    max_value=fecha_max
)

if isinstance(rango_fechas, tuple) and len(rango_fechas) == 2:
    fecha_inicio, fecha_fin = rango_fechas
elif isinstance(rango_fechas, tuple) and len(rango_fechas) == 1:
    fecha_inicio = fecha_fin = rango_fechas[0]
else:
    fecha_inicio = fecha_fin = rango_fechas

df_filtrado = df_barco[
    (df_barco["fecha"] >= fecha_inicio) & (df_barco["fecha"] <= fecha_fin)
].sort_values("fecha_hora").reset_index(drop=True)

if df_filtrado.empty:
    st.warning("⚠️ Esta embarcación no tiene reportes en el rango de fechas seleccionado. Amplía el rango o elige otra fecha.")
    st.stop()

# --- 4. Métricas del Recorrido Seleccionado ---
vel_prom = df_filtrado["velocidad"].mean()
vel_max = df_filtrado["velocidad"].max()
total_pts = len(df_filtrado)
puerto_ref = df_filtrado["puerto_base"].iloc[0]
estado_ref = df_filtrado["estado_republica"].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reportes en Periodo", f"{total_pts:,}")
c2.metric("Velocidad Promedio", f"{vel_prom:.2f} kn")
c3.metric("Velocidad Máxima", f"{vel_max:.2f} kn")
c4.metric("Puerto / Estado", f"{puerto_ref} ({estado_ref})")

# --- 5. Vista Aérea / Mapa del Recorrido ---
st.subheader("🗺️ Mapa del Recorrido de la Embarcación")
df_mapa = df_filtrado[["latitud", "longitud"]].rename(columns={"latitud": "lat", "longitud": "lon"})
st.map(df_mapa, zoom=6)

with st.expander("📋 Ver detalle de posiciones y telemetría filtrada"):
    mapa_fases = {
        0: "0 - Fondeada / En puerto",
        1: "1 - Faena / Maniobra",
        2: "2 - Tránsito / Ruta"
    }
    vista_tabla = df_filtrado[["fecha_hora", "latitud", "longitud", "velocidad", "rumbo", "fase_predicha"]].copy()
    vista_tabla["fase_predicha"] = vista_tabla["fase_predicha"].map(mapa_fases)
    st.dataframe(vista_tabla, use_container_width=True, hide_index=True)

st.divider()

# --- 6. Análisis de Telemetría (ML) + Bitácora (Groq) ---
if st.button("🤖 Analizar Telemetría del Recorrido y Generar Bitácora", type="primary"):
    conteo_fases = df_filtrado["fase_predicha"].value_counts()
    pct_fondeo = (conteo_fases.get(0, 0) / total_pts) * 100
    pct_faena = (conteo_fases.get(1, 0) / total_pts) * 100
    pct_transito = (conteo_fases.get(2, 0) / total_pts) * 100

    fase_dominante = int(conteo_fases.idxmax())

    st.subheader("📊 Resumen Predictivo de Fases Operativas")
    if fase_dominante == 0:
        st.success(f"⚓ **Predominio: Fondeada / En Puerto** ({pct_fondeo:.1f}% de los reportes del periodo)")
    elif fase_dominante == 1:
        st.warning(f"🎣 **Predominio: Faena / Maniobra Pesquera** ({pct_faena:.1f}% de los reportes del periodo)")
    else:
        st.error(f"🧭 **Predominio: Tránsito / Navegación Activa** ({pct_transito:.1f}% de los reportes del periodo)")

    col_p1, col_p2, col_p3 = st.columns(3)
    col_p1.metric("Fondeada / Puerto", f"{pct_fondeo:.1f}%")
    col_p2.metric("Faena / Maniobra", f"{pct_faena:.1f}%")
    col_p3.metric("Tránsito / Ruta", f"{pct_transito:.1f}%")

    st.subheader("📝 Bitácora Operativa Generada con Groq API")
    if not api_key:
        st.warning("⚠️ No se encontró `GROQ_API_KEY` en `.streamlit/secrets.toml`. El análisis de telemetría y el mapa ya están listos, solo agrega tu API Key para redactar la bitácora con IA.")
    else:
        with st.spinner("Redactando bitácora del recorrido con Groq..."):
            nombre_barco = df_filtrado["nombre_embarcacion"].iloc[0]
            prompt_sistema = (
                "Eres un analista de monitoreo satelital de flota pesquera. "
                "Redacta bitácoras claras, objetivas y útiles en español usando formato Markdown."
            )
            prompt_usuario = f"""Genera una bitácora operativa para este recorrido:
- Embarcación: {nombre_barco} (RNPA: {rnpa_sel})
- Puerto Base / Estado: {puerto_ref}, {estado_ref}
- Periodo analizado: {fecha_inicio} al {fecha_fin} ({total_pts} reportes)
- Velocidad promedio: {vel_prom:.2f} kn | Velocidad máxima: {vel_max:.2f} kn
- Coordenadas iniciales -> finales: ({df_filtrado['latitud'].iloc[0]:.4f}, {df_filtrado['longitud'].iloc[0]:.4f}) -> ({df_filtrado['latitud'].iloc[-1]:.4f}, {df_filtrado['longitud'].iloc[-1]:.4f})
- Distribución estimada por ML: Fondeada/Puerto {pct_fondeo:.1f}%, Faena/Maniobra {pct_faena:.1f}%, Tránsito/Ruta {pct_transito:.1f}%.

Incluye en Markdown:
1. **Resumen del Recorrido:** Qué hizo la embarcación en el periodo según velocidad, trayectoria y fases.
2. **Observaciones de Telemetría:** Puntos relevantes o cambios de ritmo.
3. **Recomendación de Seguimiento:** Una acción práctica para monitoreo o bitácora."""

            try:
                client = Groq(api_key=api_key)
                modelos_activos = [
                    m.id for m in client.models.list().data
                    if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
                ]
                if not modelos_activos:
                    st.error("❌ No se encontraron modelos de chat activos en Groq.")
                    st.stop()

                modelo_groq = next(
                    (m for m in modelos_activos if "llama" in m.lower()),
                    modelos_activos[0]
                )

                resp = client.chat.completions.create(
                    model=modelo_groq,
                    messages=[
                        {"role": "system", "content": prompt_sistema},
                        {"role": "user", "content": prompt_usuario}
                    ],
                    temperature=0.5,
                    max_tokens=900
                )

                st.caption(f"⚡ Bitácora generada con `{modelo_groq}`")
                st.markdown('<div class="bitacora-card">', unsafe_allow_html=True)
                st.markdown(resp.choices[0].message.content)
                st.markdown('</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"❌ Error al conectar con Groq API: {e}")