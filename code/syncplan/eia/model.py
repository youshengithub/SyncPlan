"""
Environment Impact Assessor (EIA) v5
=====================================
从 v4 大幅升级，参数量从 ~1.5K 提升到 ~1W-10W 级别，增强建模能力。

核心改进：
  1. 左路加入 Task Self-Attention（多头注意力），让任务之间互相关注
  2. 右路 S/D 分支扩展为 3 层更宽 MLP（M → H1 → H2 → 1）
  3. 新增实体间注意力（Entity Cross-Attention），捕获实体间依赖
  4. 新增 E@S 交叉路（任务-状态交互），与 E@D 并行
  5. 输出头从线性聚合改为多层 MLP
  6. 实体交互低秩分解的秩提高

Architecture:
    Left path:  Task-Weighted Entity Relevance + Task Self-Attention
                E_attn = TaskSelfAttention(E)                 ∈ R^{w x n}
                L = (diag(w) @ E_attn + B1) @ N_full + B2    ∈ R^{w x n}

    Right path (dual-branch, deep MLP + entity attention):
        State branch:   Rs = MLP_s(S)                         ∈ R^{n x 1}
        Delta branch:   Rd = MLP_d(D)                         ∈ R^{n x 1}
        Entity Attn:    R_attn = EntityAttention(Rs, Rd)      ∈ R^{n x 1}
        Fusion:         R = γs·Rs + γd·Rd + Rs⊙Rd + γa·R_attn

    Cross path (dual):
        Task-Delta:     C_d = E @ D → Ic_d                   ∈ R^{w x 1}
        Task-State:     C_s = E @ S → Ic_s                   ∈ R^{w x 1}

    Merge + Output MLP:
        I_total = I_orig + α_d · Ic_d + α_s · Ic_s           ∈ R^{w x 1}
        logit = OutputMLP(I_total)                            ∈ R^{1}

Inputs (不变):
    E ∈ {0,1}^{w x n}    Task-Entity Dependency Matrix
    S ∈ [0,1]^{n x m}    Previous Frame Entity State
    D ∈ [0,1]^{n x m}    Entity State Delta (frame diff)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _u_shape_weights(length: int) -> torch.Tensor:
    """
    Generate U-shaped weights for a given length.
    Head and tail have high weights, middle has low weights.

    Examples:
        length=2: [0.8, 0.8]
        length=3: [0.8, 0.3, 0.8]
        length=5: [0.8, 0.5, 0.3, 0.5, 0.8]
    """
    if length == 1:
        return torch.tensor([1.0])

    w = torch.zeros(length)
    for i in range(length):
        center = (length - 1) / 2.0
        dist = abs(i - center) / center  # ∈ [0, 1]
        w[i] = 0.3 + 0.5 * dist
    return w


def _init_u_shape_matrix(L_max: int) -> torch.Tensor:
    """
    Initialize the W matrix (L_max x L_max) where row i contains
    U-shaped weights for chain length (i+1), zero-padded.
    """
    W = torch.zeros(L_max, L_max)
    for l in range(1, L_max + 1):
        W[l - 1, :l] = _u_shape_weights(l)
    return W


class TaskSelfAttention(nn.Module):
    """
    多头自注意力：让任务链中的每个任务关注其他任务。
    输入: (batch, w, d_model)  输出: (batch, w, d_model)
    
    用于捕获任务之间的依赖关系，例如：
    - 前置任务被破坏 → 后续任务也受影响
    - 相似任务共享实体依赖
    """
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert d_model % n_heads == 0, f"d_model({d_model}) must be divisible by n_heads({n_heads})"
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, w, d_model) → (batch, w, d_model)"""
        batch, w, d = x.shape
        residual = x
        
        # 多头注意力
        Q = self.W_q(x).view(batch, w, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, w, d_h)
        K = self.W_k(x).view(batch, w, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_v(x).view(batch, w, self.n_heads, self.d_head).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, w, w)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)  # (B, H, w, d_h)
        out = out.transpose(1, 2).contiguous().view(batch, w, d)  # (B, w, d)
        out = self.W_o(out)
        
        # 残差连接 + LayerNorm
        out = self.layer_norm(residual + self.dropout(out))
        return out


class EntityCrossAttention(nn.Module):
    """
    实体间交叉注意力：让每个实体关注其他实体的状态和变化。
    捕获实体间的空间/功能依赖（如：锅和盘子的关联）。
    
    输入: entity_features (batch, n, d_entity)
    输出: (batch, n, d_entity)
    """
    def __init__(self, d_entity: int, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.d_entity = d_entity
        self.n_heads = n_heads
        self.d_head = max(1, d_entity // n_heads)
        # 如果 d_entity 不能被 n_heads 整除，调整 d_model
        self.d_model = self.d_head * n_heads
        
        self.proj_in = nn.Linear(d_entity, self.d_model, bias=False) if d_entity != self.d_model else nn.Identity()
        self.W_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_o = nn.Linear(self.d_model, d_entity, bias=False)
        self.layer_norm = nn.LayerNorm(d_entity)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, n, d_entity) → (batch, n, d_entity)"""
        batch, n, d = x.shape
        residual = x
        
        h = self.proj_in(x)  # (B, n, d_model)
        Q = self.W_q(h).view(batch, n, self.n_heads, self.d_head).transpose(1, 2)
        K = self.W_k(h).view(batch, n, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_v(h).view(batch, n, self.n_heads, self.d_head).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(batch, n, self.d_model)
        out = self.W_o(out)
        
        out = self.layer_norm(residual + self.dropout(out))
        return out


class EIA(nn.Module):
    """
    Environment Impact Assessor (EIA) v5

    大幅增强版：Task Self-Attention + Deep MLP + Entity Attention + Dual Cross Path + MLP Output Head

    Args:
        L_max: Maximum task chain length (number of subtasks)
        N_max: Maximum number of entities
        M:     Number of entity attributes per frame
        dropout: Dropout rate (default 0.1)
    """

    def __init__(self, L_max: int, N_max: int, M: int, dropout: float = 0.1):
        super().__init__()
        self.L_max = L_max
        self.N_max = N_max
        self.M = M

        # =====================================================================
        # 超参数（控制模型容量）
        # =====================================================================
        self.H1 = 32          # 右路 MLP 第一隐藏层宽度
        self.H2 = 16          # 右路 MLP 第二隐藏层宽度
        self.entity_rank = 8  # 实体交互低秩分解的秩（v4 是 4）
        self.d_task = N_max   # Task Self-Attention 的 d_model（= N_max，因为 E 的列数是 n）
        self.n_task_heads = 4 # Task Self-Attention 头数
        self.d_entity = 4     # 实体特征维度（用于 Entity Attention）
        self.n_entity_heads = 2  # Entity Attention 头数
        self.d_cross = 16     # Cross path MLP 隐藏维度
        self.d_output = 32    # Output MLP 隐藏维度

        # =====================================================================
        # 左路参数 (Left Path)
        # =====================================================================

        # Task Chain Positional Weight Matrix (U-shape initialized)
        self.W = nn.Parameter(_init_u_shape_matrix(L_max))

        # Impact Aggregation Weight Matrix (uniform initialized)
        Q_init = torch.zeros(L_max, L_max)
        for l in range(1, L_max + 1):
            Q_init[l - 1, :l] = 1.0 / l
        self.Q = nn.Parameter(Q_init)

        # Entity Importance Weight
        self.n = nn.Parameter(torch.ones(N_max) * 0.5)

        # Left path biases
        self.B1 = nn.Parameter(torch.zeros(L_max, N_max))
        self.B2 = nn.Parameter(torch.zeros(L_max, N_max))

        # [v5 新增] Task Self-Attention：让任务之间互相关注
        # 注意：d_model 需要能被 n_heads 整除
        # 我们把 N_max 对齐到 n_task_heads 的倍数
        self.d_task_aligned = ((N_max + self.n_task_heads - 1) // self.n_task_heads) * self.n_task_heads
        self.task_proj_in = nn.Linear(N_max, self.d_task_aligned) if N_max != self.d_task_aligned else nn.Identity()
        self.task_self_attn = TaskSelfAttention(
            d_model=self.d_task_aligned,
            n_heads=self.n_task_heads,
            dropout=dropout,
        )
        self.task_proj_out = nn.Linear(self.d_task_aligned, N_max) if N_max != self.d_task_aligned else nn.Identity()

        # 实体交互层（低秩分解）：N_inter = U @ V^T
        self.U_entity = nn.Parameter(torch.empty(N_max, self.entity_rank))
        self.V_entity = nn.Parameter(torch.empty(N_max, self.entity_rank))
        nn.init.xavier_uniform_(self.U_entity)
        nn.init.xavier_uniform_(self.V_entity)

        # =====================================================================
        # 右路参数 (Right Path) — 3 层 MLP + Entity Attention
        # =====================================================================

        # State branch: M → H1 → H2 → 1（3 层 MLP）
        self.state_mlp = nn.Sequential(
            nn.Linear(M, self.H1),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(self.H1, self.H2),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(self.H2, 1),
        )
        self.Bs = nn.Parameter(torch.zeros(N_max))

        # Delta branch: M → H1 → H2 → 1（3 层 MLP）
        self.delta_mlp = nn.Sequential(
            nn.Linear(M, self.H1),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(self.H1, self.H2),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(self.H2, 1),
        )
        self.Bd = nn.Parameter(torch.zeros(N_max))

        # [v5 新增] 实体特征投影 + Entity Cross-Attention
        # 将 Rs, Rd 拼接后投影到 d_entity 维，再做实体间注意力
        self.entity_proj = nn.Linear(2, self.d_entity)
        self.entity_attn = EntityCrossAttention(
            d_entity=self.d_entity,
            n_heads=self.n_entity_heads,
            dropout=dropout,
        )
        self.entity_proj_out = nn.Linear(self.d_entity, 1)

        # 右路融合权重
        self.gamma_s = nn.Parameter(torch.tensor(0.3))    # 状态分支权重
        self.gamma_d = nn.Parameter(torch.tensor(0.3))    # 变化分支权重
        self.gamma_a = nn.Parameter(torch.tensor(0.2))    # 注意力分支权重

        # =====================================================================
        # 交叉路参数 (Cross Path) — 双交叉路 + MLP
        # =====================================================================

        # Cross path 1: E @ D → (w, m) → MLP → (w,)
        self.cross_d_mlp = nn.Sequential(
            nn.Linear(M, self.d_cross),
            nn.LeakyReLU(0.1),
            nn.Linear(self.d_cross, 1),
        )
        self.Bc_d = nn.Parameter(torch.zeros(L_max))

        # [v5 新增] Cross path 2: E @ S → (w, m) → MLP → (w,)
        self.cross_s_mlp = nn.Sequential(
            nn.Linear(M, self.d_cross),
            nn.LeakyReLU(0.1),
            nn.Linear(self.d_cross, 1),
        )
        self.Bc_s = nn.Parameter(torch.zeros(L_max))

        # 交叉路门控
        self.alpha_d_raw = nn.Parameter(torch.tensor(0.0))   # E@D 门控
        self.alpha_s_raw = nn.Parameter(torch.tensor(-1.0))  # E@S 门控（初始较小）

        # =====================================================================
        # Dropout
        # =====================================================================
        self.drop_e = nn.Dropout(p=dropout)
        self.drop_i = nn.Dropout(p=dropout)

        # =====================================================================
        # [v5 新增] 输出头 MLP：从 I_total (w,) → logit (1,)
        # 替代简单的 q^T @ I_total + b4
        # =====================================================================
        self.output_mlp = nn.Sequential(
            nn.Linear(L_max, self.d_output),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(self.d_output, self.d_output // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(self.d_output // 2, 1),
        )

    def forward(
        self,
        E: torch.Tensor,       # (batch, w, n)  Task-Entity Dependency, {0,1}
        S: torch.Tensor,       # (batch, n, m)  Previous frame entity state, [0,1]
        D: torch.Tensor,       # (batch, n, m)  Entity state delta, [0,1]
        chain_length: int,     # current task chain length w
        num_entities: int,     # current number of entities n
    ) -> torch.Tensor:
        """
        Args:
            E: Task-Entity Dependency Matrix, shape (batch, w, n), binary {0,1}
            S: Previous frame entity state, shape (batch, n, m), continuous [0,1]
            D: Entity state delta (frame diff), shape (batch, n, m), continuous [0,1]
            chain_length: current task chain length (w <= L_max)
            num_entities: current number of entities (n <= N_max)

        Returns:
            logit: shape (batch,), raw logit (未经 sigmoid)
        """
        w = chain_length
        n = num_entities
        batch = E.size(0)

        # --- 提取当前维度的参数 ---
        w_vec = self.W[w - 1, :w]                              # (w,)
        n_vec = self.n[:n]                                      # (n,)
        b1 = self.B1[:w, :n]                                    # (w, n)
        b2 = self.B2[:w, :n]                                    # (w, n)
        bs = self.Bs[:n]                                        # (n,)
        bd = self.Bd[:n]                                        # (n,)
        bc_d = self.Bc_d[:w]                                    # (w,)
        bc_s = self.Bc_s[:w]                                    # (w,)

        # --- Dropout on E ---
        E_dropped = self.drop_e(E)

        # --- 左路: Task Self-Attention + Task-Weighted Entity Relevance ---

        # [v5] Task Self-Attention: 让任务之间互相关注
        # E_dropped: (batch, w, n) → 需要 pad 到 (batch, w, N_max) 再投影
        E_padded = F.pad(E_dropped, (0, self.N_max - n))       # (batch, w, N_max)
        E_proj = self.task_proj_in(E_padded)                    # (batch, w, d_task_aligned)
        E_attn = self.task_self_attn(E_proj)                    # (batch, w, d_task_aligned)
        E_attn = self.task_proj_out(E_attn)                     # (batch, w, N_max)
        E_attn = E_attn[:, :, :n]                               # (batch, w, n) 截回实际实体数

        # 任务位置加权
        L = w_vec.unsqueeze(0).unsqueeze(-1) * E_attn           # (batch, w, n)
        L = L + b1.unsqueeze(0)                                 # (batch, w, n)

        # 实体交互：diag(n) + 低秩交互矩阵 U @ V^T
        U_n = self.U_entity[:n, :]                               # (n, r)
        V_n = self.V_entity[:n, :]                               # (n, r)
        N_inter = torch.mm(U_n, V_n.t())                        # (n, n)
        N_full = torch.diag(n_vec) + N_inter                    # (n, n)
        L = torch.matmul(L, N_full)                              # (batch, w, n)
        L = L + b2.unsqueeze(0)                                 # (batch, w, n)

        # --- 右路: Deep MLP + Entity Attention ---

        # State branch: 3 层 MLP
        Rs = self.state_mlp(S).squeeze(-1) + bs.unsqueeze(0)    # (batch, n)
        Rs = F.leaky_relu(Rs, negative_slope=0.1)

        # Delta branch: 3 层 MLP
        Rd = self.delta_mlp(D).squeeze(-1) + bd.unsqueeze(0)    # (batch, n)
        Rd = F.leaky_relu(Rd, negative_slope=0.1)

        # [v5] Entity Cross-Attention
        # 将 Rs, Rd 拼接为实体特征 → 注意力 → 投影回标量
        entity_feat = torch.stack([Rs, Rd], dim=-1)              # (batch, n, 2)
        entity_feat = self.entity_proj(entity_feat)              # (batch, n, d_entity)
        entity_feat = self.entity_attn(entity_feat)              # (batch, n, d_entity)
        R_attn = self.entity_proj_out(entity_feat).squeeze(-1)   # (batch, n)

        # 融合: R = γs·Rs + γd·Rd + Rs⊙Rd + γa·R_attn
        R = (self.gamma_s * Rs + self.gamma_d * Rd
             + Rs * Rd + self.gamma_a * R_attn)                  # (batch, n)

        # --- 合并: Per-Task Impact Score ---
        R_col = R.unsqueeze(-1)                                  # (batch, n, 1)
        I_orig = torch.bmm(L, R_col).squeeze(-1)                # (batch, w)

        # --- 交叉路 1: E @ D ---
        C_d = torch.bmm(E_dropped, D)                           # (batch, w, m)
        Ic_d = self.cross_d_mlp(C_d).squeeze(-1) + bc_d.unsqueeze(0)  # (batch, w)

        # --- [v5] 交叉路 2: E @ S ---
        C_s = torch.bmm(E_dropped, S)                           # (batch, w, m)
        Ic_s = self.cross_s_mlp(C_s).squeeze(-1) + bc_s.unsqueeze(0)  # (batch, w)

        # --- 合并所有路径 ---
        alpha_d = torch.sigmoid(self.alpha_d_raw)
        alpha_s = torch.sigmoid(self.alpha_s_raw)
        I_total = F.leaky_relu(
            I_orig + alpha_d * Ic_d + alpha_s * Ic_s,
            negative_slope=0.1
        )                                                        # (batch, w)

        # Dropout
        I_total = self.drop_i(I_total)

        # --- [v5] 输出头 MLP ---
        # 需要 pad I_total 到 L_max 维度，因为 output_mlp 的输入维度是 L_max
        I_padded = F.pad(I_total, (0, self.L_max - w))          # (batch, L_max)
        logit = self.output_mlp(I_padded).squeeze(-1)            # (batch,)

        return logit

    def count_parameters(self) -> dict:
        """Count learnable parameters by component."""
        # 左路
        left_params = (
            self.W.numel() + self.Q.numel() + self.n.numel()
            + self.B1.numel() + self.B2.numel()
            + self.U_entity.numel() + self.V_entity.numel()
        )
        # Task Self-Attention
        task_attn_params = sum(p.numel() for p in self.task_self_attn.parameters())
        task_proj_params = (
            sum(p.numel() for p in self.task_proj_in.parameters())
            + sum(p.numel() for p in self.task_proj_out.parameters())
        )
        # 右路 MLP
        state_mlp_params = sum(p.numel() for p in self.state_mlp.parameters())
        delta_mlp_params = sum(p.numel() for p in self.delta_mlp.parameters())
        # Entity Attention
        entity_attn_params = (
            sum(p.numel() for p in self.entity_proj.parameters())
            + sum(p.numel() for p in self.entity_attn.parameters())
            + sum(p.numel() for p in self.entity_proj_out.parameters())
        )
        # 交叉路
        cross_d_params = sum(p.numel() for p in self.cross_d_mlp.parameters()) + self.Bc_d.numel()
        cross_s_params = sum(p.numel() for p in self.cross_s_mlp.parameters()) + self.Bc_s.numel()
        # 输出头
        output_params = sum(p.numel() for p in self.output_mlp.parameters())

        return {
            'Left path (W, Q, n, B1, B2, U, V)': left_params,
            'Task Self-Attention': task_attn_params,
            'Task Projection (in/out)': task_proj_params,
            'State MLP (3-layer)': state_mlp_params,
            'Delta MLP (3-layer)': delta_mlp_params,
            'Bs + Bd (entity bias)': self.Bs.numel() + self.Bd.numel(),
            'Entity Cross-Attention': entity_attn_params,
            'Fusion weights (γs, γd, γa)': 3,
            'Cross path D (MLP + bias)': cross_d_params,
            'Cross path S (MLP + bias)': cross_s_params,
            'Cross gates (α_d, α_s)': 2,
            'Output MLP': output_params,
            'Total': sum(p.numel() for p in self.parameters()),
        }

    def explain(
        self,
        E: torch.Tensor,
        S: torch.Tensor,
        D: torch.Tensor,
        chain_length: int,
        num_entities: int,
    ) -> dict:
        """
        Forward pass with interpretable intermediate outputs.
        Returns a dict with all intermediate values.
        """
        w = chain_length
        n = num_entities
        batch = E.size(0)

        w_vec = self.W[w - 1, :w]
        n_vec = self.n[:n]
        b1 = self.B1[:w, :n]
        b2 = self.B2[:w, :n]
        bs = self.Bs[:n]
        bd = self.Bd[:n]
        bc_d = self.Bc_d[:w]
        bc_s = self.Bc_s[:w]

        # 左路
        E_padded = F.pad(E, (0, self.N_max - n))
        E_proj = self.task_proj_in(E_padded)
        E_attn = self.task_self_attn(E_proj)
        E_attn = self.task_proj_out(E_attn)[:, :, :n]

        L = w_vec.unsqueeze(0).unsqueeze(-1) * E_attn
        L = L + b1.unsqueeze(0)
        U_n = self.U_entity[:n, :]
        V_n = self.V_entity[:n, :]
        N_inter = torch.mm(U_n, V_n.t())
        N_full = torch.diag(n_vec) + N_inter
        L = torch.matmul(L, N_full)
        L = L + b2.unsqueeze(0)

        # 右路
        Rs = F.leaky_relu(self.state_mlp(S).squeeze(-1) + bs.unsqueeze(0), 0.1)
        Rd = F.leaky_relu(self.delta_mlp(D).squeeze(-1) + bd.unsqueeze(0), 0.1)

        entity_feat = torch.stack([Rs, Rd], dim=-1)
        entity_feat = self.entity_proj(entity_feat)
        entity_feat = self.entity_attn(entity_feat)
        R_attn = self.entity_proj_out(entity_feat).squeeze(-1)

        R = self.gamma_s * Rs + self.gamma_d * Rd + Rs * Rd + self.gamma_a * R_attn

        R_col = R.unsqueeze(-1)
        I_orig = torch.bmm(L, R_col).squeeze(-1)

        # 交叉路
        C_d = torch.bmm(E, D)
        Ic_d = self.cross_d_mlp(C_d).squeeze(-1) + bc_d.unsqueeze(0)
        C_s = torch.bmm(E, S)
        Ic_s = self.cross_s_mlp(C_s).squeeze(-1) + bc_s.unsqueeze(0)

        alpha_d = torch.sigmoid(self.alpha_d_raw)
        alpha_s = torch.sigmoid(self.alpha_s_raw)
        I_total = F.leaky_relu(I_orig + alpha_d * Ic_d + alpha_s * Ic_s, 0.1)

        I_padded = F.pad(I_total, (0, self.L_max - w))
        logit = self.output_mlp(I_padded).squeeze(-1)
        P = torch.sigmoid(logit)

        return {
            'w_vec': w_vec.detach(),
            'n_vec': n_vec.detach(),
            'alpha_d': alpha_d.detach(),
            'alpha_s': alpha_s.detach(),
            'gamma_s': self.gamma_s.detach(),
            'gamma_d': self.gamma_d.detach(),
            'gamma_a': self.gamma_a.detach(),
            'L': L.detach(),
            'Rs': Rs.detach(),
            'Rd': Rd.detach(),
            'R_attn': R_attn.detach(),
            'R': R.detach(),
            'I_orig': I_orig.detach(),
            'C_d': C_d.detach(),
            'Ic_d': Ic_d.detach(),
            'C_s': C_s.detach(),
            'Ic_s': Ic_s.detach(),
            'I_total': I_total.detach(),
            'logit': logit.detach(),
            'P': P.detach(),
        }


class EIAMultiAgent(EIA):
    """
    多 Agent 整体预测版 EIA — 继承自 EIA v5

    Per-Agent 编码 + 求和聚合 + 四分类头。
    每个 agent 的 E 矩阵独立通过父类编码器（encode()），
    编码器权重在所有 agent 间天然共享（同一实例的同一套参数）。

    输入:
        E_list:       (batch, K_max, L_max, N_max)  per-agent E 矩阵
        S:            (batch, N_max, M)              共享状态矩阵
        D:            (batch, N_max, M)              共享状态变化矩阵
        agent_mask:   (batch, K_max)                 有效 agent 标记 (1=有效, 0=padding)
        chain_lengths:(batch, K_max)                 每个 agent 的任务链长度
        num_entities: int                            实体数量

    输出:
        logits: (batch, num_classes)  四分类 logits
    """

    def __init__(self, L_max: int, N_max: int, M: int,
                 K_max: int = 5, num_classes: int = 4, dropout: float = 0.1):
        super().__init__(L_max, N_max, M, dropout)
        self.K_max = K_max
        self.num_classes = num_classes

        # 四分类头：替换父类的 output_mlp（1维输出）
        self.classifier_head = nn.Sequential(
            nn.Linear(L_max, self.d_output),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(self.d_output, self.d_output // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(self.d_output // 2, num_classes),
        )

    def encode(
        self,
        E: torch.Tensor,       # (batch, w, n)
        S: torch.Tensor,       # (batch, n, m)
        D: torch.Tensor,       # (batch, n, m)
        chain_length: int,
        num_entities: int,
    ) -> torch.Tensor:
        """
        复用父类 EIA 的左路+右路+交叉路+合并逻辑，输出 I_total (batch, L_max)。

        与父类 forward() 的区别：不经过 output_mlp，而是返回 pad 到 L_max 的中间表示。
        """
        w = int(chain_length)
        n = num_entities
        batch = E.size(0)
        if w <= 0:
            return torch.zeros(batch, self.L_max, device=E.device, dtype=E.dtype)

        # --- 提取当前维度的参数 ---
        w_vec = self.W[w - 1, :w]

        n_vec = self.n[:n]
        b1 = self.B1[:w, :n]
        b2 = self.B2[:w, :n]
        bs = self.Bs[:n]
        bd = self.Bd[:n]
        bc_d = self.Bc_d[:w]
        bc_s = self.Bc_s[:w]

        # --- Dropout on E ---
        E_dropped = self.drop_e(E)

        # --- 左路: Task Self-Attention + Task-Weighted Entity Relevance ---
        E_padded = F.pad(E_dropped, (0, self.N_max - n))
        E_proj = self.task_proj_in(E_padded)
        E_attn = self.task_self_attn(E_proj)
        E_attn = self.task_proj_out(E_attn)
        E_attn = E_attn[:, :, :n]

        L = w_vec.unsqueeze(0).unsqueeze(-1) * E_attn
        L = L + b1.unsqueeze(0)

        U_n = self.U_entity[:n, :]
        V_n = self.V_entity[:n, :]
        N_inter = torch.mm(U_n, V_n.t())
        N_full = torch.diag(n_vec) + N_inter
        L = torch.matmul(L, N_full)
        L = L + b2.unsqueeze(0)

        # --- 右路: Deep MLP + Entity Attention ---
        Rs = self.state_mlp(S).squeeze(-1) + bs.unsqueeze(0)
        Rs = F.leaky_relu(Rs, negative_slope=0.1)

        Rd = self.delta_mlp(D).squeeze(-1) + bd.unsqueeze(0)
        Rd = F.leaky_relu(Rd, negative_slope=0.1)

        entity_feat = torch.stack([Rs, Rd], dim=-1)
        entity_feat = self.entity_proj(entity_feat)
        entity_feat = self.entity_attn(entity_feat)
        R_attn = self.entity_proj_out(entity_feat).squeeze(-1)

        R = (self.gamma_s * Rs + self.gamma_d * Rd
             + Rs * Rd + self.gamma_a * R_attn)

        # --- 合并: Per-Task Impact Score ---
        R_col = R.unsqueeze(-1)
        I_orig = torch.bmm(L, R_col).squeeze(-1)

        # --- 交叉路 1: E @ D ---
        C_d = torch.bmm(E_dropped, D)
        Ic_d = self.cross_d_mlp(C_d).squeeze(-1) + bc_d.unsqueeze(0)

        # --- 交叉路 2: E @ S ---
        C_s = torch.bmm(E_dropped, S)
        Ic_s = self.cross_s_mlp(C_s).squeeze(-1) + bc_s.unsqueeze(0)

        # --- 合并所有路径 ---
        alpha_d = torch.sigmoid(self.alpha_d_raw)
        alpha_s = torch.sigmoid(self.alpha_s_raw)
        I_total = F.leaky_relu(
            I_orig + alpha_d * Ic_d + alpha_s * Ic_s,
            negative_slope=0.1
        )

        I_total = self.drop_i(I_total)

        # Pad 到 L_max 维度
        I_padded = F.pad(I_total, (0, self.L_max - w))  # (batch, L_max)
        return I_padded

    def forward(
        self,
        E_list: torch.Tensor,       # (batch, K_max, L_max, N_max)
        S: torch.Tensor,             # (batch, N_max, M)
        D: torch.Tensor,             # (batch, N_max, M)
        agent_mask: torch.Tensor,    # (batch, K_max)
        chain_lengths: torch.Tensor, # (batch, K_max)
        num_entities: int,           # 实体数量
    ) -> torch.Tensor:
        """
        多 Agent 整体预测前向传播。

        对每个 agent 独立编码 → agent_mask 过滤 → 逐元素求和聚合 → 四分类头。

        Returns:
            logits: (batch, num_classes) 四分类 logits
        """
        batch = E_list.size(0)
        device = E_list.device
        dtype = E_list.dtype

        h_agg = torch.zeros(batch, self.L_max, device=device, dtype=dtype)

        for k in range(self.K_max):
            # 获取第 k 个 agent 的 E 矩阵
            E_k = E_list[:, k, :, :]  # (batch, L_max, N_max)

            # 逐样本按自己的 chain_length 编码，避免 batch 内 cl_max 造成结果依赖 batch 组成。
            cl_k = chain_lengths[:, k]  # (batch,)
            for b in range(batch):
                chain_len = int(cl_k[b].item())
                if chain_len <= 0:
                    continue
                chain_len = min(chain_len, self.L_max)

                E_b = E_k[b:b + 1, :chain_len, :num_entities]
                S_b = S[b:b + 1, :num_entities, :]
                D_b = D[b:b + 1, :num_entities, :]

                h_b = self.encode(
                    E_b, S_b, D_b,
                    chain_length=chain_len,
                    num_entities=num_entities,
                )

                mask_b = agent_mask[b, k].view(1, 1).to(dtype=h_b.dtype)
                h_agg[b:b + 1, :] = h_agg[b:b + 1, :] + h_b * mask_b

        # 四分类头

        logits = self.classifier_head(h_agg)  # (batch, num_classes)
        return logits

    def count_parameters(self) -> dict:
        """Count learnable parameters by component."""
        base_params = super().count_parameters()
        classifier_params = sum(p.numel() for p in self.classifier_head.parameters())
        base_params['Classifier Head (4-class)'] = classifier_params
        base_params['Total'] = sum(p.numel() for p in self.parameters())
        return base_params


# ===== Quick Test =====
if __name__ == '__main__':
    # Config
    L_max = 16   # max subtask chain length
    N_max = 20   # max entities
    M = 2        # entity attributes (与实际训练数据一致)

    # Instantiate
    model = EIA(L_max=L_max, N_max=N_max, M=M)
    print("EIA Model v5 (Task Attn + Deep MLP + Entity Attn + Dual Cross + MLP Output)")
    print("=" * 80)

    # Parameter count
    params = model.count_parameters()
    for k, v in params.items():
        print(f"  {k}: {v}")

    # Simulate a batch
    batch_size = 4
    w = 5   # current chain has 5 subtasks
    n = 10  # current scene has 10 entities
    m = M

    E = torch.randint(0, 2, (batch_size, w, n)).float()
    S = torch.rand(batch_size, n, m)
    D = torch.rand(batch_size, n, m) * 0.3

    # Make some entities have large delta
    D[0, 3, :] = torch.rand(m) * 0.5 + 0.5
    D[1, 7, :] = torch.rand(m) * 0.5 + 0.5

    # Forward
    logit = model(E, S, D, chain_length=w, num_entities=n)
    P = torch.sigmoid(logit)
    print(f"\nInput shapes:  E={E.shape}, S={S.shape}, D={D.shape}")
    print(f"Chain length:  {w}")
    print(f"Num entities:  {n}")
    print(f"Output logit:     {logit}")
    print(f"Output P(replan): {P}")

    # Explain mode
    info = model.explain(E, S, D, chain_length=w, num_entities=n)
    print(f"\n--- Interpretable Outputs ---")
    print(f"  Task chain weights (w_vec):      {info['w_vec']}")
    print(f"  Entity importance (n_vec):        {info['n_vec'][:5]}...")
    print(f"  Cross gate alpha_d:               {info['alpha_d']:.4f}")
    print(f"  Cross gate alpha_s:               {info['alpha_s']:.4f}")
    print(f"  Fusion gamma_s:                   {info['gamma_s']:.4f}")
    print(f"  Fusion gamma_d:                   {info['gamma_d']:.4f}")
    print(f"  Fusion gamma_a:                   {info['gamma_a']:.4f}")
    print(f"  State branch scores (Rs[0]):      {info['Rs'][0][:5]}...")
    print(f"  Delta branch scores (Rd[0]):      {info['Rd'][0][:5]}...")
    print(f"  Entity attn scores (R_attn[0]):   {info['R_attn'][0][:5]}...")
    print(f"  Fused entity scores (R[0]):       {info['R'][0][:5]}...")
    print(f"  Original impact (I_orig[0]):      {info['I_orig'][0]}")
    print(f"  Cross-D impact (Ic_d[0]):         {info['Ic_d'][0]}")
    print(f"  Cross-S impact (Ic_s[0]):         {info['Ic_s'][0]}")
    print(f"  Total impact (I_total[0]):        {info['I_total'][0]}")
    print(f"  Replan probability (P):           {info['P']}")

    # Gradient check
    logit_sum = logit.sum()
    logit_sum.backward()
    print(f"\n--- Gradient Check ---")
    print(f"  W.grad exists:       {model.W.grad is not None}")
    print(f"  Q.grad exists:       {model.Q.grad is not None}")
    print(f"  n.grad exists:       {model.n.grad is not None}")
    print(f"  gamma_s.grad exists: {model.gamma_s.grad is not None}")
    print(f"  gamma_d.grad exists: {model.gamma_d.grad is not None}")
    print(f"  gamma_a.grad exists: {model.gamma_a.grad is not None}")

    # U-shape visualization
    print(f"\n--- U-Shape Weight Matrix W (first 6 rows) ---")
    for l in range(1, min(7, L_max + 1)):
        weights = model.W.data[l - 1, :l].tolist()
        bar = ' '.join(f'{v:.2f}' for v in weights)
        print(f"  len={l}: [{bar}]")
