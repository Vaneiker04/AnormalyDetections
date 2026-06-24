"""
Sistema de Detección de Anomalías y Priorización Continua
Prueba de concepto — PedidosYa República Dominicana
Business Case: Sr. Performance Analyst, Operations

Esta app reproduce, sobre los mismos datos del business case, el motor de
detección estadística descrito en la Propuesta de Mejora Continua: cada
semana se compara la Inaccuracy Rate de cada partner contra el promedio de
la red usando una prueba binomial de una cola, y se genera una lista
priorizada automática.
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Detección de Anomalías — Partners Operations",
    page_icon="📊",
    layout="wide",
)

NAVY = "#1F2A4D"
CORAL = "#FF5A36"
GRAY = "#5B6478"
GREEN = "#2E9E6B"

# ---------------------------------------------------------------------------
# Carga de datos (cacheada para que no se recalculen en cada interacción)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    orders = pd.read_csv("orders.csv", parse_dates=["order_timestamp"])
    partners = pd.read_csv("partners.csv")
    users = pd.read_csv("users.csv")
    sectors = pd.read_csv("sectors.csv")
    orders["week"] = orders["order_timestamp"].dt.isocalendar().week
    orders["weekday"] = orders["order_timestamp"].dt.day_name()
    return orders, partners, users, sectors


@st.cache_data
def compute_partner_week_table(orders: pd.DataFrame, min_orders: int, alpha: float):
    network_rate = orders["inaccuracy_flag"].mean()
    pw = (
        orders.groupby(["partner_id", "week"])
        .agg(orders=("order_id", "count"), inacc=("inaccuracy_flag", "sum"))
        .reset_index()
    )
    pw["rate"] = pw["inacc"] / pw["orders"]

    def calc(row):
        n, k = row["orders"], row["inacc"]
        if n < min_orders:
            return pd.Series({"p_value": np.nan, "z_score": np.nan})
        p0 = network_rate
        se = np.sqrt(p0 * (1 - p0) / n)
        z = (k / n - p0) / se if se > 0 else np.nan
        p = binomtest(k, n, p0, alternative="greater").pvalue
        return pd.Series({"p_value": p, "z_score": z})

    res = pw.apply(calc, axis=1)
    pw = pd.concat([pw, res], axis=1)
    pw["anomaly_flag"] = pw["p_value"] < alpha
    return pw, network_rate


orders, partners, users, sectors = load_data()

# ---------------------------------------------------------------------------
# Sidebar — controles del modelo
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Parámetros del motor")
st.sidebar.markdown(
    "Estos controles afectan el modelo en **tiempo real** — es la misma "
    "lógica estadística descrita en la propuesta técnica, no valores fijos."
)
min_orders = st.sidebar.slider(
    "Volumen mínimo de órdenes por semana", 10, 100, 30, step=5,
    help="Partners con menos órdenes que esto no se evalúan, para evitar ruido estadístico de muestras chicas.",
)
alpha = st.sidebar.select_slider(
    "Umbral de significancia (alpha)", options=[0.01, 0.025, 0.05, 0.10], value=0.05,
    help="Probabilidad de falsa alarma aceptada. 0.05 es el estándar académico.",
)
selected_week = st.sidebar.selectbox(
    "Semana a inspeccionar en el detalle inferior",
    sorted(orders["week"].unique()), index=0,
)

pw, network_rate = compute_partner_week_table(orders, min_orders, alpha)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Tasa base de la red (todas las semanas):** {network_rate*100:.2f}%\n\n"
    "Este es el punto de comparación contra el que se evalúa cada partner, "
    "cada semana, con una prueba binomial de una cola."
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 Sistema de Detección de Anomalías — Partners Operations")
st.caption(
    "Prueba de concepto funcional · PedidosYa República Dominicana · "
    "Mismos datos del Business Case (20,000 órdenes, 4 semanas)"
)

st.info(
    "💡 Esta app corre el motor de detección descrito en la propuesta técnica "
    "**en vivo**, sobre los datos reales del case. Cambia los parámetros del "
    "panel izquierdo y observa cómo cambian las alertas — no son resultados "
    "precalculados.",
    icon="💡",
)

# ---------------------------------------------------------------------------
# KPIs principales
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
total_evaluable = pw["orders"].ge(min_orders).sum()
total_anomalies = pw["anomaly_flag"].sum()
unique_partners_flagged = pw.loc[pw["anomaly_flag"], "partner_id"].nunique()
empirical_fp_rate = total_anomalies / total_evaluable if total_evaluable else 0

col1.metric("Inaccuracy Rate de la red", f"{network_rate*100:.2f}%")
col2.metric("Combinaciones partner-semana evaluadas", f"{total_evaluable:,}")
col3.metric("Alertas generadas", f"{total_anomalies}", help="Combinaciones partner-semana marcadas como anomalía estadística")
col4.metric("Tasa empírica de alerta", f"{empirical_fp_rate*100:.1f}%", help=f"Esperado por azar puro a alpha={alpha}: {alpha*100:.1f}%")

st.markdown("---")

# ---------------------------------------------------------------------------
# Sección 1: Lista priorizada (la semana seleccionada)
# ---------------------------------------------------------------------------
st.subheader(f"🚨 Lista priorizada automática — Semana {selected_week}")

week_data = pw[pw["week"] == selected_week].dropna(subset=["z_score"]).copy()
week_data = week_data.merge(partners[["partner_id", "partner_name", "cuisine_type", "partner_segment"]], on="partner_id", how="left")
week_data = week_data.sort_values("z_score", ascending=False)

if week_data.empty:
    st.warning("Ningún partner alcanza el volumen mínimo configurado en esta semana. Reduce el umbral en el panel lateral.")
else:
    display_cols = ["partner_id", "partner_name", "cuisine_type", "partner_segment", "orders", "inacc", "rate", "z_score", "p_value", "anomaly_flag"]
    show = week_data[display_cols].head(15).rename(columns={
        "partner_id": "Partner", "partner_name": "Nombre", "cuisine_type": "Cuisine",
        "partner_segment": "Segmento", "orders": "Órdenes", "inacc": "Inexactas",
        "rate": "Tasa", "z_score": "Z-score", "p_value": "p-value", "anomaly_flag": "¿Anomalía?",
    })
    show["Tasa"] = (show["Tasa"] * 100).round(2).astype(str) + "%"
    show["Z-score"] = show["Z-score"].round(2)
    show["p-value"] = show["p-value"].round(4)
    show["¿Anomalía?"] = show["¿Anomalía?"].map({True: "🔴 Sí", False: "—"})

    def highlight_anomaly(row):
        return ["background-color: #FFE3D9" if row["¿Anomalía?"] == "🔴 Sí" else "" for _ in row]

    st.dataframe(show.style.apply(highlight_anomaly, axis=1), use_container_width=True, hide_index=True)

st.caption(
    "Esta tabla es exactamente la salida que alimentaría el reporte semanal automatizado "
    "descrito en la Fase 1 de la propuesta — no requiere ningún paso manual de Excel."
)

st.markdown("---")

# ---------------------------------------------------------------------------
# Sección 2: Caso destacado — detección temprana de P0063
# ---------------------------------------------------------------------------
st.subheader("🔍 Caso destacado: detección temprana vs. análisis agregado")

target_partner = st.selectbox(
    "Selecciona un partner para ver su evolución semana a semana",
    sorted(pw["partner_id"].unique()),
    index=sorted(pw["partner_id"].unique()).index("P0063") if "P0063" in pw["partner_id"].unique() else 0,
)

p_hist = pw[pw["partner_id"] == target_partner].sort_values("week").copy()
p_hist["weekday_label"] = "Semana " + p_hist["week"].astype(str)

fig = go.Figure()
colors = [CORAL if a else "#D7DBE6" for a in p_hist["anomaly_flag"].fillna(False)]
fig.add_trace(go.Bar(
    x=p_hist["weekday_label"], y=p_hist["rate"] * 100,
    marker_color=colors,
    text=[f"{r*100:.1f}%" + (" ⚠️" if a else "") for r, a in zip(p_hist["rate"], p_hist["anomaly_flag"].fillna(False))],
    textposition="outside",
    name="Inaccuracy Rate",
))
fig.add_hline(y=network_rate * 100, line_dash="dash", line_color=NAVY,
              annotation_text=f"Promedio red: {network_rate*100:.2f}%", annotation_position="top right")
fig.update_layout(
    height=420, showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
    yaxis_title="Inaccuracy Rate (%)", xaxis_title="",
    margin=dict(t=40, b=20),
)
st.plotly_chart(fig, use_container_width=True)

agg_rate = orders[orders["partner_id"] == target_partner]["inaccuracy_flag"].mean()
n_anom = p_hist["anomaly_flag"].sum()
st.caption(
    f"Tasa agregada de 4 semanas para {target_partner}: **{agg_rate*100:.2f}%** · "
    f"Semanas marcadas como anomalía por el motor: **{int(n_anom)} de {len(p_hist)}**. "
    "Compara este detalle semanal contra el promedio agregado: el agregado puede "
    "esconder picos agudos que el monitoreo continuo sí detecta a tiempo."
)

st.markdown("---")

# ---------------------------------------------------------------------------
# Sección 3: Vista de red completa
# ---------------------------------------------------------------------------
st.subheader("🗺️ Vista de toda la red — todas las semanas")

heat_data = pw.dropna(subset=["z_score"]).copy()
top_partners_overall = (
    heat_data.groupby("partner_id")["inacc"].sum().sort_values(ascending=False).head(20).index.tolist()
)
heat_data = heat_data[heat_data["partner_id"].isin(top_partners_overall)]
pivot = heat_data.pivot(index="partner_id", columns="week", values="z_score").reindex(top_partners_overall)

fig2 = px.imshow(
    pivot, color_continuous_scale=["#F7F7FA", "#FFE3D9", CORAL],
    labels=dict(x="Semana", y="Partner", color="Z-score"),
    aspect="auto",
)
fig2.update_layout(height=560, paper_bgcolor="white", margin=dict(t=20, b=20))
st.plotly_chart(fig2, use_container_width=True)
st.caption(
    "Top 20 partners por volumen total de eventos de inexactitud. Colores más intensos "
    "indican mayor desvío estadístico (z-score) respecto al promedio de la red esa semana."
)

st.markdown("---")
st.caption(
    "Prototipo construido como complemento voluntario al Business Case — Sr. Performance "
    "Analyst, Operations. Metodología: prueba binomial de una cola, scipy.stats.binomtest, "
    "sobre los datos originales del case (Orders, Partners, Users, Sectores)."
)
