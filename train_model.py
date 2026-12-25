import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

from h3_physics_graph import (
    latlon_to_h3,
    get_h3_neighbors,
    h3_to_latlon,
    extract_hex_temporal_tensor,
    H3AnisotropicGraphBuilder,
)
from st_gnn_model import (
    H3PISTGCN,
    PhysicsInformedWildfireLoss,
    ConformalWildfirePredictor,
)

# ==============================================================================
# 1. БАЗОВЫЙ PYTORCH MLP (ДЛЯ СРАВНЕНИЯ С ПРЕДЫДУЩЕЙ ВЕРСИЕЙ МОДЕЛИ)
# ==============================================================================
class BaselineFireMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# ==============================================================================
# 2. ГЕНЕРАЦИЯ ПРОСТРАНСТВЕННО-ВРЕМЕННОГО ДАТАСЕТА НА СЕТКЕ UBER H3 (RES=3)
# ==============================================================================
def build_h3_spatiotemporal_dataset(n_snapshots: int = 180, seq_len: int = 14, h3_res: int = 3, seed: int = 42):
    """
    Формирует пространственно-связную сетку гексагонов Uber H3 (включая Полесье/Беларусь
    и мировые пожароопасные регионы) и генерирует согласованные метеорологические ряды
    с физически корректным возникновением и ветровым распространением очагов.
    """
    np.random.seed(seed)

    # Опорные центры мониторинга: Полесье (Беларусь), Центральная Европа, Средиземноморье, Сибирь, Калифорния, Бразилия
    anchor_coords = [
        (52.10, 27.50),  # Полесье (Беларусь)
        (53.90, 27.56),  # Минская область (Беларусь)
        (54.80, 29.20),  # Витебская область (Беларусь)
        (40.50, 22.50),  # Греция / Средиземноморье
        (38.50, -121.5), # Калифорния
        (60.50, 102.0),  # Сибирь
        (-12.50, -55.0), # Амазония
        (-26.00, 134.0), # Австралия
    ]

    h3_set = set()
    for lat, lon in anchor_coords:
        center_h3 = latlon_to_h3(lat, lon, res=h3_res)
        for nb in get_h3_neighbors(center_h3, k=2):
            h3_set.add(nb)

    h3_list = sorted(list(h3_set))
    N = len(h3_list)
    coords = np.array([h3_to_latlon(h) for h in h3_list], dtype=np.float32)

    graph_builder = H3AnisotropicGraphBuilder(k_ring=1, advection_strength=0.70, sigma_dist_km=65.0)

    X_snapshots = []
    Y_snapshots = []
    Adj_snapshots = []
    Lap_snapshots = []

    for snap in range(n_snapshots):
        # Сезонный и региональный фон для текущего временного среза (векторы длины N)
        season_phase = 2.0 * np.pi * (snap / n_snapshots)
        base_temp = 21.0 + 9.0 * np.sin(season_phase) - 0.12 * np.abs(coords[:, 0] - 25.0)
        base_rh = 58.0 - 16.0 * np.sin(season_phase) + 0.15 * np.abs(coords[:, 0] - 25.0)

        # Направление и скорость регионального ветра на момент прогноза
        wind_dir_now = (180.0 + 60.0 * np.cos(season_phase) + np.random.normal(0, 25.0, N)) % 360.0
        wind_spd_now = np.clip(np.random.gamma(2.5, 2.2, N), 0.5, 18.0)

        adj_adv, lap_iso = graph_builder.build_spatial_matrices(h3_list, wind_spd_now, wind_dir_now)

        node_tensors = np.zeros((N, seq_len, 10), dtype=np.float32)
        local_hazard = np.zeros(N, dtype=np.float32)

        for i in range(N):
            # Генерация 14-дневного метеопрофиля с автокорреляцией (засушливые волны)
            drought_wave = np.random.normal(0.0, 4.5)
            temp_series = base_temp[i] + drought_wave + np.cumsum(np.random.normal(0.05, 0.9, seq_len))
            rh_series = np.clip(
                base_rh[i] - 1.8 * drought_wave - np.cumsum(np.random.normal(0.1, 2.2, seq_len)),
                12.0,
                98.0,
            )
            precip_series = np.where(
                np.random.rand(seq_len) < (0.28 if drought_wave < 0 else 0.08),
                np.random.exponential(5.0, seq_len),
                0.0,
            )
            wind_series = np.clip(wind_spd_now[i] + np.random.normal(0.0, 1.5, seq_len), 0.5, 22.0)
            dir_series = (wind_dir_now[i] + np.random.normal(0.0, 15.0, seq_len)) % 360.0

            df_w = pd.DataFrame({
                "temp_max": temp_series,
                "humidity_min": rh_series,
                "precip_sum": precip_series,
                "wind_max": wind_series,
                "wind_dir": dir_series,
            })
            tens = extract_hex_temporal_tensor(df_w)
            node_tensors[i] = tens

            # Физический потенциал возгорания на последний день окна (VPD, Нестеров, FWI)
            vpd_last = tens[-1, 6]
            nest_last = tens[-1, 7]
            fwi_last = tens[-1, 9]
            local_hazard[i] = 0.55 * vpd_last + 0.35 * nest_last + 0.30 * fwi_last

        # Пространственный перенос пожарной опасности по ветровой матрице A_adv
        spatial_hazard = adj_adv @ local_hazard
        total_hazard = 0.65 * local_hazard + 0.35 * spatial_hazard

        # Вероятность пожара по логистической функции с реалистичным дисбалансом
        logits_true = 1.45 * (total_hazard - np.percentile(total_hazard, 78)) + np.random.normal(0, 0.45, N)
        probs_true = 1.0 / (1.0 + np.exp(-logits_true))
        y_snap = (np.random.rand(N) < probs_true).astype(np.float32)

        X_snapshots.append(node_tensors)
        Y_snapshots.append(y_snap)
        Adj_snapshots.append(adj_adv)
        Lap_snapshots.append(lap_iso)

    return {
        "h3_list": h3_list,
        "X": np.array(X_snapshots, dtype=np.float32),       # (S, N, T, 10)
        "Y": np.array(Y_snapshots, dtype=np.float32),       # (S, N)
        "Adj": np.array(Adj_snapshots, dtype=np.float32),   # (S, N, N)
        "Lap": np.array(Lap_snapshots, dtype=np.float32),   # (S, N, N)
    }
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) — оценка калибровки вероятностей модели."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if np.any(mask):
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / len(y_true)) * abs(bin_acc - bin_conf)
    return float(ece)

def evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "Модель": name,
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "F1-score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Brier Score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ECE (Калибровка)": round(compute_ece(y_true, y_prob), 4),
    }

def train_and_benchmark():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1. Генерация пространственно-временного графа Uber H3 и физических предикторов...")
    data = build_h3_spatiotemporal_dataset(n_snapshots=180, seq_len=14, h3_res=3, seed=42)
    X_all, Y_all, Adj_all, Lap_all = data["X"], data["Y"], data["Adj"], data["Lap"]
    S, N, T, F_dim = X_all.shape

    # Разбиение срезов: 70% train, 15% calibration/val, 15% test
    tr_end = int(S * 0.70)
    val_end = int(S * 0.85)

    # Масштабирование признаков по обучающей выборке
    scaler = StandardScaler()
    X_train_flat = X_all[:tr_end].reshape(-1, F_dim)
    scaler.fit(X_train_flat)

    X_scaled = scaler.transform(X_all.reshape(-1, F_dim)).reshape(S, N, T, F_dim).astype(np.float32)

    # 2. Обучение основной модели H3-PI-STGCN
    print("2. Обучение нейро-физической графовой модели H3-PI-STGCN...")
    model = H3PISTGCN(in_features=F_dim, hidden_dim=48, dropout_p=0.20).to(device)
    criterion = PhysicsInformedWildfireLoss(focal_alpha=0.72, focal_gamma=2.0, lambda_lap=0.06, lambda_phys=0.10)
    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)

    for epoch in range(35):
        model.train()
        perm = np.random.permutation(tr_end)
        epoch_loss = 0.0
        for s_idx in perm:
            x_t = torch.tensor(X_scaled[s_idx], device=device)
            y_t = torch.tensor(Y_all[s_idx], device=device)
            adj_t = torch.tensor(Adj_all[s_idx], device=device)
            lap_t = torch.tensor(Lap_all[s_idx], device=device)
            fwi_last = x_t[:, -1, 9]

            optimizer.zero_grad()
            logits, log_var, _ = model(x_t, adj_t)
            loss, _ = criterion(logits, log_var, y_t, lap_t, fwi_last)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"   Эпоха {epoch + 1}/35 | Physics-Informed Loss: {epoch_loss / tr_end:.4f}")

    # 3. Конформная калибровка на валидационной выборке
    print("3. Выполнение Split Conformal Calibration на валидационной выборке...")
    conformal_predictor = ConformalWildfirePredictor(model, alpha_conf=0.05, n_mc_samples=25)
    cal_scores = []
    for s_idx in range(tr_end, val_end):
        x_v = torch.tensor(X_scaled[s_idx], device=device)
        adj_v = torch.tensor(Adj_all[s_idx], device=device)
        res_v = conformal_predictor.predict_with_uncertainty(x_v, adj_v)
        cal_scores.extend(np.abs(Y_all[s_idx] - res_v["prob"]))

    cal_scores = np.array(cal_scores)
    q_hat = float(np.quantile(cal_scores, 0.95))
    conformal_predictor.q_hat = q_hat
    print(f"   Калибровочный квантиль q_hat (95% покрытие): {q_hat:.4f}")

    # Инференс H3-PI-STGCN на тестовой выборке
    y_test_list, p_stgnn_list, cov_hits = [], [], []
    for s_idx in range(val_end, S):
        x_te = torch.tensor(X_scaled[s_idx], device=device)
        adj_te = torch.tensor(Adj_all[s_idx], device=device)
        res_te = conformal_predictor.predict_with_uncertainty(x_te, adj_te)
        y_true_s = Y_all[s_idx]
        y_test_list.append(y_true_s)
        p_stgnn_list.append(res_te["prob"])
        cov_hits.append((y_true_s >= res_te["p_low"]) & (y_true_s <= res_te["p_high"]))

    y_test = np.concatenate(y_test_list)
    p_stgnn = np.concatenate(p_stgnn_list)
    empirical_coverage = float(np.mean(np.concatenate(cov_hits)) * 100.0)

    # 4. Подготовка табличных признаков последнего шага (для сравнения с классическими моделями и MLP)
    X_tab_train = X_scaled[:tr_end, :, -1, :].reshape(-1, F_dim)
    y_tab_train = Y_all[:tr_end].reshape(-1)
    X_tab_test = X_scaled[val_end:, :, -1, :].reshape(-1, F_dim)

    # 4.1. Физический индекс Нестерова (нормированный перевод в вероятность)
    nesterov_raw_test = X_all[val_end:, :, -1, 7].reshape(-1)
    p_nesterov = 1.0 / (1.0 + np.exp(-0.85 * (nesterov_raw_test - np.median(X_all[:tr_end, :, -1, 7]))))

    # 4.2. Базовый PyTorch MLP (из предыдущей версии репозитория)
    mlp = BaselineFireMLP(F_dim).to(device)
    opt_mlp = optim.Adam(mlp.parameters(), lr=3e-3)
    bce_loss = nn.BCEWithLogitsLoss()
    X_m_tr = torch.tensor(X_tab_train, device=device)
    y_m_tr = torch.tensor(y_tab_train, device=device)

    for _ in range(60):
        mlp.train()
        opt_mlp.zero_grad()
        loss_m = bce_loss(mlp(X_m_tr), y_m_tr)
        loss_m.backward()
        opt_mlp.step()

    mlp.eval()
    with torch.no_grad():
        p_mlp = torch.sigmoid(mlp(torch.tensor(X_tab_test, device=device))).cpu().numpy()

    # 4.3. Random Forest
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_tab_train, y_tab_train)
    p_rf = rf.predict_proba(X_tab_test)[:, 1]

    # 4.4. Gradient Boosting (HistGradientBoosting)
    gbdt = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42)
    gbdt.fit(X_tab_train, y_tab_train)
    p_gbdt = gbdt.predict_proba(X_tab_test)[:, 1]

    # 5. Сводный бенчмарк моделей
    benchmark_rows = [
        evaluate_predictions("Индекс Нестерова (Физический бейзлайн)", y_test, p_nesterov),
        evaluate_predictions("PyTorch MLP (Базовая версия v1.0)", y_test, p_mlp),
        evaluate_predictions("Random Forest", y_test, p_rf),
        evaluate_predictions("Gradient Boosting (GBDT)", y_test, p_gbdt),
        evaluate_predictions("H3-PI-STGCN (Предлагаемая модель)", y_test, p_stgnn),
    ]

    df_bench = pd.DataFrame(benchmark_rows)
    print("\n=== РЕЗУЛЬТАТЫ БЕНЧМАРКА НА ТЕСТОВОЙ ВЫБОРКЕ ===")
    print(df_bench.to_string(index=False))
    print(f"Эмпирическое покрытие 95% конформного интервала H3-PI-STGCN: {empirical_coverage:.2f}%")

    # 6. Сохранение артефактов для app.py и streamlit.app
    torch.save({
        "model_version": "H3-PI-STGCN-v2",
        "model_state_dict": model.state_dict(),
        "in_features": F_dim,
        "hidden_dim": 48,
        "dropout_p": 0.20,
        "q_hat": q_hat,
        "h3_list": data["h3_list"],
    }, "st_fire_model.pth")

    joblib.dump(scaler, "st_scalers.pkl")

    with open("benchmark.json", "w", encoding="utf-8") as f:
        json.dump({
            "metrics": benchmark_rows,
            "conformal_q_hat": round(q_hat, 4),
            "empirical_coverage_95": round(empirical_coverage, 2),
            "n_hexagons": N,
            "seq_len": T,
        }, f, ensure_ascii=False, indent=2)

    print("\nАртефакты успешно сохранены: st_fire_model.pth, st_scalers.pkl, benchmark.json")

if __name__ == "__main__":
    train_and_benchmark()
