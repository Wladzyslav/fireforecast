import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. ВРЕМЕННОЙ ЭНКОДЕР: 1D-CNN + BiGRU + TEMPORAL SELF-ATTENTION (XAI)
# ==============================================================================
class TemporalConvBiGRUAttention(nn.Module):
    """
    Обрабатывает временной профиль метеорологических и физических предикторов
    размерности (N_nodes, Seq_len, In_features) для каждого гексагона H3.
    Возвращает эмбеддинг узла и веса внимания по временным шагам (для XAI).
    """
    def __init__(self, in_features: int = 10, hidden_dim: int = 48, dropout_p: float = 0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout_p)
        # Механизм аддитивного внимания Бахданау по временной оси
        self.attn_proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attn_score = nn.Linear(hidden_dim // 2, 1, bias=False)

    def forward(self, x: torch.Tensor):
        # x: (N, T, F) -> для Conv1d переставляем в (N, F, T)
        h = x.transpose(1, 2)
        h = F.silu(self.bn1(self.conv1(h)))
        h = h.transpose(1, 2)  # (N, T, H)

        gru_out, _ = self.gru(h)  # (N, T, H)
        gru_out = self.dropout(gru_out)

        # Вычисление весов внимания по дням окна: (N, T, 1)
        u = torch.tanh(self.attn_proj(gru_out))
        scores = self.attn_score(u)
        attn_weights = torch.softmax(scores, dim=1)  # сумма по T равна 1

        context = torch.sum(gru_out * attn_weights, dim=1)  # (N, H)
        return context, attn_weights.squeeze(-1)
# ==============================================================================
# 2. АНИЗОТРОПНАЯ ГРАФОВАЯ СВЁРТКА НА СЕТКЕ UBER H3 И ПОЛНАЯ МОДЕЛЬ H3-PI-STGCN
# ==============================================================================
class AnisotropicH3GraphLayer(nn.Module):
    """
    Передаёт латентные сигналы пожарной опасности между смежными гексагонами H3
    по направленной матрице ветровой адвекции A_adv с гейтированным смешиванием.
    """
    def __init__(self, hidden_dim: int = 48, dropout_p: float = 0.2):
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, h: torch.Tensor, adj_advection: torch.Tensor):
        # h: (N, H), adj_advection: (N, N)
        h_self = self.lin_self(h)
        h_agg = torch.matmul(adj_advection, self.lin_neigh(h))

        # Адаптивный шлюз между локальным состоянием гексагона и притоком от соседей
        z = torch.sigmoid(self.gate(torch.cat([h_self, h_agg], dim=-1)))
        out = z * h_self + (1.0 - z) * h_agg
        out = self.norm(h + self.dropout(F.silu(out)))
        return out

class H3PISTGCN(nn.Module):
    """
    H3 Physics-Informed Spatio-Temporal Graph Convolutional Network:
    1) TemporalConvBiGRUAttention (временная динамика 14 дней)
    2) Два слоя AnisotropicH3GraphLayer (пространственный перенос k=1, k=2)
    3) Голова прогноза логитов вероятности и логарифма алеаторической дисперсии.
    """
    def __init__(self, in_features: int = 10, hidden_dim: int = 48, dropout_p: float = 0.2):
        super().__init__()
        self.temporal_encoder = TemporalConvBiGRUAttention(in_features, hidden_dim, dropout_p)
        self.gcn1 = AnisotropicH3GraphLayer(hidden_dim, dropout_p)
        self.gcn2 = AnisotropicH3GraphLayer(hidden_dim, dropout_p)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim // 2, 2)  # [logit_prob, log_aleatoric_var]
        )

    def forward(self, x_seq: torch.Tensor, adj_advection: torch.Tensor):
        h_temp, time_attn = self.temporal_encoder(x_seq)
        h_g1 = self.gcn1(h_temp, adj_advection)
        h_g2 = self.gcn2(h_g1, adj_advection)

        out = self.head(h_g2)
        logits = out[:, 0]
        log_var = torch.clamp(out[:, 1], min=-6.0, max=2.0)
        return logits, log_var, time_attn
# ==============================================================================
# 3. ФИЗИЧЕСКИ-ИНФОРМИРОВАННАЯ ФУНКЦИЯ ПОТЕРЬ (FOCAL + LAPLACIAN + FWI MONOTONIC)
# ==============================================================================
class PhysicsInformedWildfireLoss(nn.Module):
    """
    Составная функция потерь:
    L_total = L_Focal_Aleatoric + lambda_lap * L_Graph_Dirichlet + lambda_phys * L_Physics_Consistency
    """
    def __init__(self, focal_alpha: float = 0.75, focal_gamma: float = 2.0,
                 lambda_lap: float = 0.08, lambda_phys: float = 0.12):
        super().__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.lambda_lap = lambda_lap
        self.lambda_phys = lambda_phys

    def forward(self, logits: torch.Tensor, log_var: torch.Tensor, targets: torch.Tensor,
                laplacian_iso: torch.Tensor, fwi_last_step: torch.Tensor):
        # 1. Гетероскедастичный Focal Loss (учёт дисбаланса классов и шума данных)
        std = torch.exp(0.5 * log_var)
        scaled_logits = logits / (1.0 + 0.25 * std)
        bce = F.binary_cross_entropy_with_logits(scaled_logits, targets, reduction="none")
        probs = torch.sigmoid(scaled_logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
        focal_loss = torch.mean(alpha_t * ((1.0 - p_t) ** self.focal_gamma) * bce) + 0.05 * torch.mean(log_var)

        # 2. Энергия Дирихле на графе H3: (1/N) * p^T * L * p (пространственная гладкость)
        p_vec = torch.sigmoid(logits).unsqueeze(1)  # (N, 1)
        dirichlet_energy = torch.matmul(torch.matmul(p_vec.t(), laplacian_iso), p_vec).squeeze() / (len(logits) + 1e-8)

        # 3. Физическая согласованность с индексом пожарной опасности FWI:
        # При экстремальной засухе (нормированный FWI > 1.5) модель штрафуется за слишком низкий прогноз риска
        extreme_drought_mask = torch.relu(fwi_last_step - 1.5)
        phys_penalty = torch.mean(extreme_drought_mask * torch.relu(0.55 - p_vec.squeeze()))

        total_loss = focal_loss + self.lambda_lap * dirichlet_energy + self.lambda_phys * phys_penalty
        return total_loss, {
            "focal": float(focal_loss.item()),
            "dirichlet": float(dirichlet_energy.item()),
            "physics": float(phys_penalty.item()),
        }

# ==============================================================================
# 4. КОНФОРМНАЯ КАЛИБРОВКА И ДЕКОМПОЗИЦИЯ НЕОПРЕДЕЛЁННОСТИ (MC-DROPOUT + CONFORMAL)
# ==============================================================================
class ConformalWildfirePredictor:
    """
    Обеспечивает:
    1) Оценку эпистемической и алеаторической неопределённости через MC-Dropout.
    2) Split Conformal Calibration для построения доверительных интервалов [p_low, p_high]
       с гарантированным уровнем покрытия (1 - alpha_conf).
    3) Вычисление градиентной важности признаков (XAI Saliency) для конкретного гексагона.
    """
    def __init__(self, model: H3PISTGCN, alpha_conf: float = 0.05, n_mc_samples: int = 30):
        self.model = model
        self.alpha_conf = alpha_conf
        self.n_mc_samples = n_mc_samples
        self.q_hat = 0.12  # калибровочный квантиль по умолчанию (обновляется на val-выборке)

    @torch.no_grad()
    def predict_with_uncertainty(self, x_seq: torch.Tensor, adj_advection: torch.Tensor):
        # Включаем режим train() только для активации Dropout-слоёв (MC-Dropout)
        self.model.train()
        # Фиксируем BatchNorm в режиме eval(), чтобы не сбивать статистики на малых батчах
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                m.eval()

        mc_probs = []
        mc_aleatoric = []
        mc_attn = []

        for _ in range(self.n_mc_samples):
            logits, log_var, time_attn = self.model(x_seq, adj_advection)
            probs = torch.sigmoid(logits).cpu().numpy()
            aleat_std = torch.exp(0.5 * log_var).cpu().numpy() * 0.15
            mc_probs.append(probs)
            mc_aleatoric.append(aleat_std)
            mc_attn.append(time_attn.cpu().numpy())

        mc_probs = np.array(mc_probs)  # (M, N)
        mean_prob = np.mean(mc_probs, axis=0)
        epistemic_std = np.std(mc_probs, axis=0)
        aleatoric_std = np.mean(np.array(mc_aleatoric), axis=0)
        total_std = np.sqrt(epistemic_std**2 + aleatoric_std**2)
        mean_time_attn = np.mean(np.array(mc_attn), axis=0)

        # Конформные доверительные границы с гарантированным покрытием
        half_width = np.maximum(self.q_hat, 1.96 * total_std)
        p_low = np.clip(mean_prob - half_width, 0.0, 1.0)
        p_high = np.clip(mean_prob + half_width, 0.0, 1.0)

        self.model.eval()
        return {
            "prob": mean_prob,
            "p_low": p_low,
            "p_high": p_high,
            "epistemic_std": epistemic_std,
            "aleatoric_std": aleatoric_std,
            "time_attn": mean_time_attn,
        }

    def calibrate_conformal(self, x_val: torch.Tensor, adj_val: torch.Tensor, y_val: np.ndarray):
        """Вычисляет неконформный квантиль q_hat по валидационной выборке."""
        res = self.predict_with_uncertainty(x_val, adj_val)
        scores = np.abs(y_val - res["prob"])
        n = len(scores)
        q_level = min(np.ceil((n + 1) * (1.0 - self.alpha_conf)) / n, 1.0)
        self.q_hat = float(np.quantile(scores, q_level))
        return self.q_hat

    def explain_hex_features(self, x_seq: torch.Tensor, adj_advection: torch.Tensor, node_idx: int):
        """
        Вычисляет градиентную чувствительность (Input * Gradient XAI)
        по всем физическим признакам для выбранного гексагона node_idx.
        """
        self.model.eval()
        x_in = x_seq.clone().detach().requires_grad_(True)
        logits, _, _ = self.model(x_in, adj_advection)
        target_prob = torch.sigmoid(logits[node_idx])
        target_prob.backward()

        # Важность каждого признака усредняется по временному окну
        grads = x_in.grad[node_idx].detach().cpu().numpy()  # (T, F)
        vals = x_in[node_idx].detach().cpu().numpy()
        importance = np.mean(np.abs(grads * vals), axis=0)
        importance = importance / (np.sum(importance) + 1e-8)
        return importance



