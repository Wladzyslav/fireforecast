import os
import json
import joblib
import requests
import numpy as np
import pandas as pd
import torch
import pydeck as pdk
import plotly.graph_objects as go
import streamlit as st

from h3_physics_graph import (
    latlon_to_h3,
    get_h3_neighbors,
    h3_to_latlon,
    extract_hex_temporal_tensor,
    H3AnisotropicGraphBuilder,
)
from st_gnn_model import H3PISTGCN, ConformalWildfirePredictor
from train_model import train_and_benchmark

st.set_page_config(
    page_title="H3-PI-STGCN: Пространственно-временное прогнозирование пожаров",
    page_icon="🔥",
    layout="wide"
)

FEATURE_NAMES_RU = [
    "Макс. температура (°C)",
    "Мин. влажность (%)",
    "Осадки (мм)",
    "Скорость ветра (м/с)",
    "Вектор ветра U (восток)",
    "Вектор ветра V (север)",
    "Дефицит влажности VPD (кПа)",
    "Индекс Нестерова (тыс. ед.)",
    "Фактор ветра Ротермела (Φ_W)",
    "Индекс пожарной погоды (FWI)",
]

REGIONS = {
    "Беларусь: Полесье (Припятский кластер)": (52.10, 27.50),
    "Беларусь: Минская возвышенность": (53.90, 27.56),
    "Беларусь: Витебское Поозерье": (54.80, 29.20),
    "Средиземноморье (Греция / Балканы)": (40.50, 22.50),
    "Северная Америка (Калифорния)": (38.50, -121.50),
    "Восточная Сибирь (Тайга)": (60.50, 102.00),
}

@st.cache_resource(show_spinner=False)
def load_or_train_system():
    if not (os.path.exists("st_fire_model.pth") and os.path.exists("st_scalers.pkl") and os.path.exists("benchmark.json")):
        train_and_benchmark()

    ckpt = torch.load("st_fire_model.pth", map_location="cpu", weights_only=False)
    scaler = joblib.load("st_scalers.pkl")
    with open("benchmark.json", "r", encoding="utf-8") as f:
        bench = json.load(f)

    model = H3PISTGCN(
        in_features=ckpt["in_features"],
        hidden_dim=ckpt["hidden_dim"],
        dropout_p=ckpt["dropout_p"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    predictor = ConformalWildfirePredictor(model, alpha_conf=0.05, n_mc_samples=25)
    predictor.q_hat = ckpt.get("q_hat", 0.12)
    return model, predictor, scaler, bench

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_region_h3_weather(center_lat: float, center_lon: float, k_ring: int = 2, seq_len: int = 14):
    """
    Загружает реальный 14-дневный архив метеоданных Open-Meteo для всех гексагонов
    в радиусе k_ring вокруг выбранного региона. При недоступности API формирует физически согласованный резерв.
    """
    center_h3 = latlon_to_h3(center_lat, center_lon, res=3)
    h3_list = sorted(get_h3_neighbors(center_h3, k=k_ring))
    coords = [h3_to_latlon(h) for h in h3_list]

    weather_dfs = {}
    api_ok = True

    for idx, (h_code, (lat, lon)) in enumerate(zip(h3_list, coords)):
        try:
            url = (
                f"https://open-meteo.com{lat:.4f}&longitude={lon:.4f}"
                f"&daily=temperature_2m_max,relative_humidity_2m_min,precipitation_sum,"
                f"wind_speed_10m_max,wind_direction_10m_dominant&past_days={seq_len}&forecast_days=1&timezone=auto"
            )
            r = requests.get(url, timeout=6)
            r.raise_for_status()
            daily = r.json()["daily"]
            df = pd.DataFrame({
                "temp_max": daily["temperature_2m_max"][-seq_len:],
                "humidity_min": daily["relative_humidity_2m_min"][-seq_len:],
                "precip_sum": daily["precipitation_sum"][-seq_len:],
                "wind_max": np.array(daily["wind_speed_10m_max"][-seq_len:]) / 3.6,  # км/ч -> м/с
                "wind_dir": daily["wind_direction_10m_dominant"][-seq_len:],
            }).ffill().bfill()
            weather_dfs[h_code] = df
        except Exception:
            api_ok = False
            np.random.seed(100 + idx)
            df = pd.DataFrame({
                "temp_max": 24.0 + np.cumsum(np.random.normal(0.15, 1.1, seq_len)),
                "humidity_min": np.clip(45.0 - np.cumsum(np.random.normal(0.4, 2.5, seq_len)), 15.0, 95.0),
                "precip_sum": np.where(np.random.rand(seq_len) < 0.12, np.random.exponential(3.0, seq_len), 0.0),
                "wind_max": np.clip(np.random.gamma(2.5, 2.0, seq_len), 1.0, 16.0),
                "wind_dir": (225.0 + np.random.normal(0, 20, seq_len)) % 360.0,
            })
            weather_dfs[h_code] = df

    return h3_list, coords, weather_dfs, api_ok
st.title("🔥 H3-PI-STGCN: Нейро-физическое прогнозирование лесных пожаров")
st.markdown(
    "Пространственно-временная графовая сеть на гексагональной сетке **Uber H3 (res = 3)** "
    "с учётом **ветровой адвекции, индекса Нестерова/FWI и конформной калибровки неопределённости**."
)

with st.spinner("Инициализация нейро-физической модели H3-PI-STGCN..."):
    model, predictor, scaler, bench_data = load_or_train_system()

# --- Боковая панель ---
st.sidebar.header("🌍 Регион и сетка Uber H3")
selected_region = st.sidebar.selectbox("Кластер мониторинга:", list(REGIONS.keys()), index=0)
k_ring_radius = st.sidebar.slider("Радиус гексагонального графа (k-ring)", 1, 3, 2)

st.sidebar.markdown("---")
st.sidebar.header("🧪 Симулятор сценариев («Что если»)")
delta_temp = st.sidebar.slider("Аномалия температуры ΔT (°C)", -5.0, 15.0, 0.0, step=0.5)
delta_rh = st.sidebar.slider("Изменение влажности ΔRH (%)", -30.0, 20.0, 0.0, step=2.0)
wind_boost = st.sidebar.slider("Множитель скорости ветра", 0.5, 2.5, 1.0, step=0.1)
override_wind_dir = st.sidebar.checkbox("Задать единое направление ветра", value=False)
custom_wind_deg = st.sidebar.slider("Азимут ветра (откуда дует, °)", 0, 350, 225, step=15, disabled=not override_wind_dir)
advection_coef = st.sidebar.slider("Коэффициент ветровой адвекции", 0.0, 1.5, 0.70, step=0.05)

center_lat, center_lon = REGIONS[selected_region]
h3_list, coords, weather_dfs, api_ok = fetch_region_h3_weather(center_lat, center_lon, k_ring=k_ring_radius, seq_len=14)

if api_ok:
    st.sidebar.success("Open-Meteo API: актуальные данные загружены")
else:
    st.sidebar.warning("Open-Meteo API недоступен: активен резервный метеопрофиль")

# Применение стресс-сценария и сборка тензоров
N = len(h3_list)
seq_len = 14
raw_tensors = np.zeros((N, seq_len, 10), dtype=np.float32)
wind_spd_now = np.zeros(N, dtype=np.float32)
wind_dir_now = np.zeros(N, dtype=np.float32)

for i, h_code in enumerate(h3_list):
    df_sc = weather_dfs[h_code].copy()
    df_sc["temp_max"] = df_sc["temp_max"] + delta_temp
    df_sc["humidity_min"] = np.clip(df_sc["humidity_min"] + delta_rh, 5.0, 100.0)
    df_sc["wind_max"] = df_sc["wind_max"] * wind_boost
    if override_wind_dir:
        df_sc["wind_dir"] = float(custom_wind_deg)

    tens = extract_hex_temporal_tensor(df_sc)
    raw_tensors[i] = tens
    wind_spd_now[i] = tens[-1, 3]
    wind_dir_now[i] = df_sc["wind_dir"].values[-1]

# Построение анизотропной матрицы ветровой адвекции на графе H3
graph_builder = H3AnisotropicGraphBuilder(k_ring=1, advection_strength=advection_coef, sigma_dist_km=65.0)
adj_adv, _ = graph_builder.build_spatial_matrices(h3_list, wind_spd_now, wind_dir_now)

# Масштабирование и конформный прогноз с декомпозицией неопределённости
X_scaled = scaler.transform(raw_tensors.reshape(-1, 10)).reshape(N, seq_len, 10).astype(np.float32)
x_torch = torch.tensor(X_scaled, dtype=torch.float32)
adj_torch = torch.tensor(adj_adv, dtype=torch.float32)

pred_res = predictor.predict_with_uncertainty(x_torch, adj_torch)

# Сборка итоговой таблицы по всем гексагонам кластера
rows = []
for i, h_code in enumerate(h3_list):
    lat, lon = coords[i]
    prob = float(pred_res["prob"][i])
    p_low = float(pred_res["p_low"][i])
    p_high = float(pred_res["p_high"][i])
    epist = float(pred_res["epistemic_std"][i])
    aleat = float(pred_res["aleatoric_std"][i])

    # Цвет ячейки RGBA для PyDeck в зависимости от вероятности пожара
    r_col = int(np.clip(255 * min(prob * 1.8, 1.0), 40, 255))
    g_col = int(np.clip(255 * (1.0 - prob), 30, 210))
    b_col = 40

    rows.append({
        "h3_index": h_code,
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "Вероятность риска": round(prob, 4),
        "Нижняя граница (95%)": round(p_low, 4),
        "Верхняя граница (95%)": round(p_high, 4),
        "Эпистемич. std": round(epist, 4),
        "Алеаторич. std": round(aleat, 4),
        "Темп. (°C)": round(float(raw_tensors[i, -1, 0]), 1),
        "Влажн. (%)": round(float(raw_tensors[i, -1, 1]), 1),
        "Ветер (м/с)": round(float(raw_tensors[i, -1, 3]), 1),
        "VPD (кПа)": round(float(raw_tensors[i, -1, 6]), 2),
        "Нестеров (тыс.)": round(float(raw_tensors[i, -1, 7]), 2),
        "FWI": round(float(raw_tensors[i, -1, 9]), 2),
        "color": [r_col, g_col, b_col, 175],
        "elevation": float(prob * 45000 + 2000),
    })

df_hex = pd.DataFrame(rows).sort_values("Вероятность риска", ascending=False).reset_index(drop=True)

# Верхние KPI
k1, k2, k3, k4 = st.columns(4)
max_risk = df_hex["Вероятность риска"].max()
mean_risk = df_hex["Вероятность риска"].mean()
high_risk_cnt = int((df_hex["Вероятность риска"] >= 0.5).sum())
mean_width = float((df_hex["Верхняя граница (95%)"] - df_hex["Нижняя граница (95%)"]).mean())

k1.metric("Макс. риск в кластере", f"{max_risk * 100:.1f}%", f"H3: {df_hex.iloc[0]['h3_index']}")
k2.metric("Средний риск по региону", f"{mean_risk * 100:.1f}%", f"Гексагонов: {N}")
k3.metric("Опасных ячеек (p ≥ 0.5)", f"{high_risk_cnt} из {N}", "Требуют мониторинга")
k4.metric("Ширина конформного интервала", f"±{mean_width * 50:.1f}%", f"q_hat = {predictor.q_hat:.3f}")
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ 3D-карта Uber H3 и интервалы риска",
    "🔍 Explainable AI (XAI по дням и факторам)",
    "📊 Бенчмарк моделей ВАК",
    "📐 Математическая модель (H3-PI-STGCN)"
])

with tab1:
    st.subheader(f"Пространственное распределение пожарной опасности: {selected_region}")
    layer = pdk.Layer(
        "H3HexagonLayer",
        df_hex,
        pickable=True,
        stroked=True,
        filled=True,
        extruded=True,
        get_hexagon="h3_index",
        get_fill_color="color",
        get_elevation="elevation",
        elevation_scale=1,
        line_width_min_pixels=1,
    )

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=5.6,
        pitch=42,
        bearing=10,
    )

    tooltip = {
        "html": (
            "<b>Гексагон H3:</b> {h3_index}<br/>"
            "<b>Вероятность риска:</b> {Вероятность риска}<br/>"
            "<b>95% конформный интервал:</b> [{Нижняя граница (95%)}; {Верхняя граница (95%)}]<br/>"
            "<b>VPD:</b> {VPD (кПа)} кПа | <b>Нестеров:</b> {Нестеров (тыс.)} | <b>FWI:</b> {FWI}<br/>"
            "<b>T:</b> {Темп. (°C)}°C | <b>RH:</b> {Влажн. (%)}% | <b>Ветер:</b> {Ветер (м/с)} м/с"
        ),
        "style": {"backgroundColor": "#1e1e1e", "color": "white"}
    }

    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip))

    st.markdown("#### Детализация прогноза и неопределённости по гексагонам H3")
    display_cols = [c for c in df_hex.columns if c not in ["color", "elevation"]]
    st.dataframe(df_hex[display_cols], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Интерпретация прогноза (XAI) для выбранного гексагона H3")
    selected_h3 = st.selectbox("Выберите индекс гексагона H3 (отсортированы по убыванию риска):", df_hex["h3_index"].tolist())
    node_idx = h3_list.index(selected_h3)

    c_xai1, c_xai2 = st.columns(2)

    # 1. Веса Temporal Self-Attention по 14 дням
    with c_xai1:
        attn_weights = pred_res["time_attn"][node_idx]
        days_labels = [f"День -{seq_len - 1 - d}" if d < seq_len - 1 else "Сегодня (t)" for d in range(seq_len)]
        fig_time = go.Figure(go.Bar(
            x=days_labels,
            y=attn_weights,
            marker_color="#d62728",
        ))
        fig_time.update_layout(
            title="Временное внимание (Temporal Self-Attention) по 14-дневному окну",
            xaxis_title="Лаг времени",
            yaxis_title="Вес внимания α_time",
            height=400,
        )
        st.plotly_chart(fig_time, use_container_width=True)

    # 2. Градиентная чувствительность (Input * Gradient) по 10 физическим факторам
    with c_xai2:
        feat_imp = predictor.explain_hex_features(x_torch, adj_torch, node_idx)
        fig_feat = go.Figure(go.Bar(
            x=feat_imp[::-1],
            y=FEATURE_NAMES_RU[::-1],
            orientation="h",
            marker_color="#1f77b4",
        ))
        fig_feat.update_layout(
            title="Вклад физико-метеорологических предикторов (Gradient Saliency)",
            xaxis_title="Нормированная значимость",
            height=400,
        )
        st.plotly_chart(fig_feat, use_container_width=True)

    # 3. Вклад соседних гексагонов через матрицу ветровой адвекции
    st.markdown("#### Пространственный приток пожарной опасности от смежных ячеек H3 (ветровая адвекция)")
    infl_weights = adj_adv[node_idx]
    neigh_rows = []
    for j, w_ij in enumerate(infl_weights):
        if w_ij > 0.01:
            neigh_rows.append({
                "Гексагон-источник": h3_list[j],
                "Тип связи": "Центральная ячейка (самовлияние)" if j == node_idx else "Соседний гексагон H3 (перенос по ветру)",
                "Вес адвекции A_ij": round(float(w_ij), 4),
                "Локальный риск источника": round(float(pred_res["prob"][j]), 4),
            })
    st.dataframe(pd.DataFrame(neigh_rows).sort_values("Вес адвекции A_ij", ascending=False), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Сравнительный бенчмарк моделей на тестовой выборке (benchmark.json)")
    df_bench = pd.DataFrame(bench_data["metrics"])
    st.dataframe(df_bench, use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    b1.metric("Эмпирическое покрытие 95% конформного интервала", f"{bench_data['empirical_coverage_95']}%", "Теоретическая гарантия ≥ 95%")
    b2.metric("Калибровочный квантиль неконформности (q_hat)", f"{bench_data['conformal_q_hat']}", f"Число узлов H3 в графе: {bench_data['n_hexagons']}")

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "⬇️ Скачать таблицу бенчмарка (CSV)",
        data=df_bench.to_csv(index=False).encode("utf-8-sig"),
        file_name="wildfire_benchmark.csv",
        mime="text/csv",
    )
    dl2.download_button(
        "⬇️ Скачать таблицу для LaTeX (.tex)",
        data=df_bench.to_latex(index=False).encode("utf-8"),
        file_name="wildfire_benchmark.tex",
        mime="text/plain",
    )

with tab4:
    st.subheader("Математическая постановка задачи и нейро-физическая архитектура")
    st.markdown(r"""
**1. Анизотропный оператор ветровой адвекции на дискретной гексагональной сетке Uber H3:**
Для каждого гексагона $h_i \in \mathcal{V}$ и его соседей $h_j \in \mathcal{N}_k(h_i)$ вес направленного переноса определяется с учётом геодезического расстояния $d_{ij}$ и косинуса угла между направлением ветрового потока $\theta_{\text{flow}}(i)$ и начальным азимутом $\psi_{ij}$ на ячейку $h_j$:
$$W_{ij}^{\text{adv}}(t) = \exp\!\left(-\frac{d_{ij}^2}{2\sigma_d^2}\right) \cdot \exp\!\left(\kappa_w \frac{\|\vec{u}_i(t)\|}{u_0} \cos(\theta_{\text{flow}}(i, t) - \psi_{ij})\right)$$

**2. Составная физически-информированная функция потерь (`PhysicsInformedWildfireLoss`):**
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal-Aleatoric}}(\hat{p}, \hat{\sigma}_{\text{aleat}}^2, y) + \lambda_{\text{lap}} \frac{1}{|\mathcal{V}|} \hat{\mathbf{p}}^T \mathbf{L}_{\text{iso}} \hat{\mathbf{p}} + \lambda_{\text{phys}} \frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} \text{ReLU}(\text{FWI}_i - \tau_{\text{crit}}) \cdot \text{ReLU}(p_{\min} - \hat{p}_i)$$
где $\mathbf{L}_{\text{iso}} = \mathbf{D} - \mathbf{W}_{\text{iso}}$ — графовый лапласиан гексагональной решётки, подавляющий нефизичные пространственные осцилляции риска, а третье слагаемое обеспечивает монотонную согласованность с индексом пожарной погоды $\text{FWI}$.

**3. Гарантированное конформное покрытие (Split Conformal Prediction):**
На калибровочной выборке $\mathcal{D}_{\text{cal}}$ вычисляются оценки неконформности $s_i = |y_i - \hat{p}_i|$ и квантиль $\hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{s_i\}, \frac{\lceil (n+1)(1-\alpha) \rceil}{n}\right)$, что обеспечивает конечномерную гарантию покрытия:
$$\mathbb{P}\!\left(y_{\text{new}} \in \left[\max(0, \hat{p}_{\text{new}} - \Delta_i),\, \min(1, \hat{p}_{\text{new}} + \Delta_i)\right]\right) \ge 1 - \alpha, \quad \Delta_i = \max\!\left(\hat{q}_{1-\alpha},\, 1.96\sqrt{\hat{\sigma}_{\text{epist}, i}^2 + \hat{\sigma}_{\text{aleat}, i}^2}\right).$$
""")





