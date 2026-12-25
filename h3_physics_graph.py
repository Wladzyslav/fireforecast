import math
import numpy as np
import pandas as pd
import h3

# ==============================================================================
# 1. СОВМЕСТИМОСТЬ С ВЕРСИЯМИ БИБЛИОТЕКИ UBER H3 (v3.x и v4.x)
# ==============================================================================
def h3_to_latlon(h3_index: str):
    """Возвращает (lat, lon) центра гексагона независимо от версии h3."""
    if hasattr(h3, "cell_to_latlng"):
        return h3.cell_to_latlng(h3_index)
    return h3.h3_to_geo(h3_index)

def latlon_to_h3(lat: float, lon: float, res: int = 3) -> str:
    """Преобразует координаты (lat, lon) в индекс гексагона H3 заданного разрешения."""
    if hasattr(h3, "latlng_to_cell"):
        return h3.latlng_to_cell(lat, lon, res)
    return h3.geo_to_h3(lat, lon, res)

def get_h3_neighbors(h3_index: str, k: int = 1) -> list:
    """Возвращает список соседних гексагонов в радиусе k колец (включая центральный)."""
    if hasattr(h3, "grid_disk"):
        return list(h3.grid_disk(h3_index, k))
    return list(h3.k_ring(h3_index, k))

def haversine_km_and_bearing(lat1: float, lon1: float, lat2: float, lon2: float):
    """
    Вычисляет геодезическое расстояние (в км) и начальный азимут (в радианах, 0 = Север, pi/2 = Восток)
    от центра ячейки 1 к центру ячейки 2.
    """
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    dist_km = 2.0 * R * math.atan2(math.sqrt(a), math.sqrt(max(1.0 - a, 0.0)))

    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    bearing = math.atan2(y, x) % (2.0 * math.pi)
    return dist_km, bearing
# ==============================================================================
# 2. РАСЧЁТ ФИЗИЧЕСКИХ ИНДЕКСОВ ПОЖАРНОЙ ОПАСНОСТИ ПО ВРЕМЕННОМУ ОКНУ
# ==============================================================================
def compute_vpd_kpa(temp_c: np.ndarray, rel_humidity: np.ndarray) -> np.ndarray:
    """
    Дефицит давления водяного пара (Vapor Pressure Deficit, кПа) по уравнению Тетэнса.
    Ключевой физический предиктор влагоотдачи лесных горючих материалов.
    """
    rh = np.clip(rel_humidity, 1.0, 100.0)
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * (rh / 100.0)
    return np.maximum(es - ea, 0.0)

def compute_nesterov_index(temp_c: np.ndarray, rel_humidity: np.ndarray, precip_mm: np.ndarray) -> np.ndarray:
    """
    Динамический индекс пожарной опасности Нестерова с накоплением засухи
    и сбросом при выпадении осадков >= 3.0 мм.
    """
    n = len(temp_c)
    nesterov = np.zeros(n, dtype=np.float32)
    # Точка росы по формуле Магнуса-Тетэнса
    rh = np.clip(rel_humidity, 1.0, 100.0)
    gamma_m = (17.27 * temp_c) / (237.7 + temp_c) + np.log(rh / 100.0)
    dew_point = (237.7 * gamma_m) / (17.27 - gamma_m)

    acc = 0.0
    for t in range(n):
        if precip_mm[t] >= 3.0:
            acc = 0.0
        elif temp_c[t] > 0.0:
            deficit = max(temp_c[t] - dew_point[t], 0.0)
            acc += temp_c[t] * deficit
        nesterov[t] = acc
    return nesterov

def compute_rothermel_wind_factor(wind_speed_ms: np.ndarray) -> np.ndarray:
    """
    Безразмерный коэффициент ветрового ускорения фронта пожара (модель Ротермела):
    Phi_W = C * (U_fpm)^B * (beta / beta_opt)^(-E) для типичного лесного опада.
    """
    u_fpm = np.maximum(wind_speed_ms, 0.0) * 196.85  # перевод м/с -> футы/мин
    phi_w = 0.015 * (u_fpm ** 1.15)
    return np.clip(phi_w, 0.0, 25.0)

def extract_hex_temporal_tensor(df_weather: pd.DataFrame) -> np.ndarray:
    """
    Формирует тензор признаков размерности (seq_len, num_features) для одного гексагона H3.
    Ожидаемые столбцы df_weather: ['temp_max', 'humidity_min', 'precip_sum', 'wind_max', 'wind_dir'].
    """
    temp = df_weather["temp_max"].values.astype(np.float32)
    rh = df_weather["humidity_min"].values.astype(np.float32)
    precip = df_weather["precip_sum"].values.astype(np.float32)
    wind_spd = df_weather["wind_max"].values.astype(np.float32)
    wind_dir_rad = np.deg2rad(df_weather["wind_dir"].values.astype(np.float32))

    vpd = compute_vpd_kpa(temp, rh)
    nesterov = compute_nesterov_index(temp, rh, precip) / 1000.0  # масштабирование в тыс. ед.
    phi_w = compute_rothermel_wind_factor(wind_spd)
    # Проекции вектора ветра (u, v) для непрерывного представления угла
    wind_u = wind_spd * np.sin(wind_dir_rad)
    wind_v = wind_spd * np.cos(wind_dir_rad)
    # Интегральный индекс пожарной погоды (FWI proxy)
    fwi_proxy = (vpd * (1.0 + 0.15 * wind_spd)) / (1.0 + 0.5 * precip)

    features = np.column_stack([
        temp,
        rh,
        precip,
        wind_spd,
        wind_u,
        wind_v,
        vpd,
        nesterov,
        phi_w,
        fwi_proxy,
    ]).astype(np.float32)
    return features
# ==============================================================================
# 3. АНИЗОТРОПНЫЙ ПРОСТРАНСТВЕННЫЙ ГРАФ ГЕКСАГОНОВ UBER H3
# ==============================================================================
class H3AnisotropicGraphBuilder:
    """
    Строит пространственный граф G = (V, E) на гексагональной сетке Uber H3.
    Ребра отражают топологическую смежность (k-ring) и направленный ветровой перенос (адвекцию).
    """
    def __init__(self, k_ring: int = 1, advection_strength: float = 0.65, sigma_dist_km: float = 65.0):
        self.k_ring = k_ring
        self.advection_strength = advection_strength
        self.sigma_dist_km = sigma_dist_km

    def build_spatial_matrices(self, h3_list: list, wind_speed: np.ndarray, wind_dir_deg: np.ndarray):
        """
        Параметры:
            h3_list: список из N уникальных H3-индексов узлов графа.
            wind_speed: массив скоростей ветра (м/с) длины N на текущий момент прогноза.
            wind_dir_deg: метеорологическое направление ветра (откуда дует, градусы 0..360) длины N.
        Возвращает:
            adj_advection: (N, N) нормированная анизотропная матрица смежности с ветровым переносом.
            laplacian_iso: (N, N) изотропный графовый лапласиан L = D - W для Physics-Informed Loss.
        """
        N = len(h3_list)
        h3_to_idx = {code: idx for idx, code in enumerate(h3_list)}
        coords = [h3_to_latlon(code) for code in h3_list]

        W_iso = np.zeros((N, N), dtype=np.float32)
        W_adv = np.eye(N, dtype=np.float32)  # петли самовлияния

        for i, h_src in enumerate(h3_list):
            lat1, lon1 = coords[i]
            # Направление, КУДА дует ветер (инверсия метеорологического угла на 180 град.)
            flow_angle_rad = math.radians((wind_dir_deg[i] + 180.0) % 360.0)
            u_spd = max(float(wind_speed[i]), 0.0)

            neighbors = get_h3_neighbors(h_src, k=self.k_ring)
            for h_dst in neighbors:
                if h_dst == h_src or h_dst not in h3_to_idx:
                    continue
                j = h3_to_idx[h_dst]
                lat2, lon2 = coords[j]
                dist_km, bearing_ij = haversine_km_and_bearing(lat1, lon1, lat2, lon2)

                # Изотропный вес диффузии по ядру Гаусса
                w_spatial = math.exp(-(dist_km ** 2) / (2.0 * (self.sigma_dist_km ** 2)))
                W_iso[i, j] = w_spatial

                # Анизотропный фактор адвекции: перенос из i в j усиливается, если ветер дует от i к j
                cos_align = math.cos(flow_angle_rad - bearing_ij)
                adv_factor = math.exp(self.advection_strength * (u_spd / 10.0) * cos_align)
                W_adv[i, j] = w_spatial * adv_factor

        # Симметризация изотропной матрицы и расчёт графового лапласиана L = D - W
        W_iso = 0.5 * (W_iso + W_iso.T)
        deg_iso = np.sum(W_iso, axis=1)
        laplacian_iso = np.diag(deg_iso) - W_iso

        # Построчная нормировка анизотропной матрицы смежности D^(-1) * W_adv
        row_sums = np.sum(W_adv, axis=1, keepdims=True) + 1e-8
        adj_advection = W_adv / row_sums

        return adj_advection, laplacian_iso
