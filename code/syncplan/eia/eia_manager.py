"""
EIA Manager — ONNX 推理版
===========================
基于 ONNX Runtime 的环境影响评估管理器，完全移除 PyTorch 依赖。

使用经典 ML 模型（XGBoost + LightGBM + RandomForest 的 Voting 集成）
通过 ONNX 格式实现跨平台通用推理。

推理流程：
    1. StateBase 提取器提取 (S_prev, D) 矩阵
    2. 构建 per-agent E 矩阵
    3. extract_features_v2 特征工程 → 特征选择 → Scaler 标准化
    4. ONNX 子模型推理 → Weighted Soft Voting → 阈值判断

Usage (from config):
    manager = EIAManager.from_config(config, adapter)

Director integration:
    manager.reset()
    manager.update_state(state)
    triggered, p, debug = manager.check(state, agents, adapter)
"""

import json
import os
import logging
import numpy as np
from typing import Any, Optional, List, TYPE_CHECKING

from eia.e_matrix_utils import (
    extract_task_entity,
    facility_to_entity_indices,
    agent_name_to_entity_index,
    get_other_agent_index,
    is_collaborative_task,
    build_E_row,
    build_hok_E_row,
    hok_agent_name_to_entity_index,
)

if TYPE_CHECKING:
    from adapters.state_base import StateBase
    from core.agent import SyncPlanAgent
    from adapters.base import EnvAdapter

logger = logging.getLogger(__name__)


# ======================================================================
#  特征工程（从 train_classic_v2.py 移植，适配单样本推理）
# ======================================================================

def extract_features_v2_single(E: np.ndarray, S: np.ndarray, D: np.ndarray,
                                chain_length: int = None) -> np.ndarray:
    """
    增强版特征工程 — 单样本版本（无 batch 维度）。

    与训练时的 extract_features_v2 完全一致，但输入是单个样本：
        E: (w_max, n)   任务-实体依赖矩阵
        S: (n, m)       上一帧实体状态
        D: (n, m)       实体状态变化量

    Returns:
        features: (num_features,) 一维特征向量
    """
    w_max = E.shape[0]
    n = E.shape[1]
    m = S.shape[1]

    features = []

    # ===== 1. 基础统计特征 =====

    # E 整体密度
    e_density = E.sum() / (w_max * n)
    features.append(e_density)

    # E 每行（每个任务）的依赖实体数
    e_row_sum = E.sum(axis=1)  # (w_max,)
    features.extend(e_row_sum.tolist())

    # E 每列（每个实体）被依赖次数
    e_col_sum = E.sum(axis=0)  # (n,)
    features.extend(e_col_sum.tolist())

    # S 矩阵统计
    s_entity_mean = S.mean(axis=1)  # (n,)
    features.extend(s_entity_mean.tolist())

    s_entity_max = S.max(axis=1)  # (n,)
    features.extend(s_entity_max.tolist())

    s_entity_std = S.std(axis=1)  # (n,)
    features.extend(s_entity_std.tolist())

    s_global_mean = S.mean()
    s_global_std = S.std()
    s_global_max = S.max()
    features.extend([s_global_mean, s_global_std, s_global_max])

    # D 矩阵统计
    d_entity_mean = D.mean(axis=1)  # (n,)
    features.extend(d_entity_mean.tolist())

    d_entity_max = D.max(axis=1)  # (n,)
    features.extend(d_entity_max.tolist())

    d_entity_norm = np.sqrt((D ** 2).sum(axis=1))  # (n,)
    features.extend(d_entity_norm.tolist())

    d_entity_std = D.std(axis=1)  # (n,)
    features.extend(d_entity_std.tolist())

    d_global_mean = D.mean()
    d_global_std = D.std()
    d_global_max = D.max()
    d_global_sum = D.sum()
    features.extend([d_global_mean, d_global_std, d_global_max, d_global_sum])

    d_nonzero_count = float((D.sum(axis=1) > 1e-6).sum())
    features.append(d_nonzero_count)

    # ===== 2. 交互特征（E 和 D/S 的关系）=====

    ED = E @ D  # (w_max, m)

    ed_task_mean = ED.mean(axis=1)  # (w_max,)
    features.extend(ed_task_mean.tolist())

    ed_task_max = ED.max(axis=1)  # (w_max,)
    features.extend(ed_task_max.tolist())

    ed_task_sum = ED.sum(axis=1)  # (w_max,)
    features.extend(ed_task_sum.tolist())

    ed_global_mean = ED.mean()
    ed_global_max = ED.max()
    ed_global_sum = ED.sum()
    features.extend([ed_global_mean, ed_global_max, ed_global_sum])

    ES = E @ S  # (w_max, m)

    es_task_mean = ES.mean(axis=1)  # (w_max,)
    features.extend(es_task_mean.tolist())

    es_global_mean = ES.mean()
    features.append(es_global_mean)

    # ===== 3. 依赖实体的 D 统计 =====

    e_dep_mask = (E.sum(axis=0) > 0)  # (n,) bool

    dep_entities = e_dep_mask
    if dep_entities.sum() > 0:
        d_dep = D[dep_entities, :]
        d_dep_mean = d_dep.mean()
        d_dep_max = d_dep.max()
        d_dep_sum = d_dep.sum()
    else:
        d_dep_mean = 0.0
        d_dep_max = 0.0
        d_dep_sum = 0.0
    features.extend([d_dep_mean, d_dep_max, d_dep_sum])

    if dep_entities.sum() > 0:
        d_dep_norms = np.sqrt((D[dep_entities, :] ** 2).sum(axis=1))
        d_dep_changed_count = float((d_dep_norms > 0.1).sum())
    else:
        d_dep_changed_count = 0.0
    features.append(d_dep_changed_count)

    # ===== 4. 依赖实体加权特征 =====

    e_col_sum_total = e_col_sum.sum()
    e_col_sum_norm = e_col_sum / (e_col_sum_total + 1e-8)  # (n,)

    weighted_d_mean = (e_col_sum_norm * d_entity_mean).sum()
    features.append(weighted_d_mean)

    weighted_d_max = (e_col_sum_norm * d_entity_max).sum()
    features.append(weighted_d_max)

    weighted_d_norm = (e_col_sum_norm * d_entity_norm).sum()
    features.append(weighted_d_norm)

    weighted_s_mean = (e_col_sum_norm * s_entity_mean).sum()
    features.append(weighted_s_mean)

    # ===== 5. 高阶交互特征 =====

    SD = S * D  # (n, m)
    sd_entity_sum = SD.sum(axis=1)  # (n,)
    features.extend(sd_entity_sum.tolist())

    sd_global_mean = SD.mean()
    sd_global_max = SD.max()
    sd_global_sum = SD.sum()
    features.extend([sd_global_mean, sd_global_max, sd_global_sum])

    ESD = E @ SD  # (w_max, m)
    esd_task_sum = ESD.sum(axis=1)  # (w_max,)
    features.extend(esd_task_sum.tolist())

    esd_global_mean = ESD.mean()
    esd_global_max = ESD.max()
    esd_global_sum = ESD.sum()
    features.extend([esd_global_mean, esd_global_max, esd_global_sum])

    # 依赖实体的 S*D 统计
    if dep_entities.sum() > 0:
        sd_dep = SD[dep_entities, :]
        sd_dep_mean = sd_dep.mean()
        sd_dep_max = sd_dep.max()
        sd_dep_sum = sd_dep.sum()
    else:
        sd_dep_mean = 0.0
        sd_dep_max = 0.0
        sd_dep_sum = 0.0
    features.extend([sd_dep_mean, sd_dep_max, sd_dep_sum])

    # ===== 6. 分位数特征 =====

    d_flat = D.flatten()
    for q in [25, 50, 75, 90, 95]:
        features.append(float(np.percentile(d_flat, q)))

    # D 依赖实体的分位数
    if dep_entities.sum() > 0:
        d_dep_flat = D[dep_entities, :].flatten()
        features.append(float(np.percentile(d_dep_flat, 75)))
        features.append(float(np.percentile(d_dep_flat, 90)))
        features.append(float(np.percentile(d_dep_flat, 95)))
    else:
        features.extend([0.0, 0.0, 0.0])

    # ===== 7. 差异特征（依赖 vs 非依赖实体对比）=====

    nondep = ~dep_entities
    if dep_entities.sum() > 0 and nondep.sum() > 0:
        features.append(D[dep_entities, :].mean() - D[nondep, :].mean())
        features.append(D[dep_entities, :].max() - D[nondep, :].max())
        features.append(S[dep_entities, :].mean() - S[nondep, :].mean())
    else:
        features.extend([0.0, 0.0, 0.0])

    # ===== 8. 任务链位置加权特征（U-shape）=====

    def u_shape_weights(length):
        if length <= 1:
            return np.array([1.0])
        w = np.zeros(length)
        center = (length - 1) / 2.0
        for i in range(length):
            dist = abs(i - center) / center
            w[i] = 0.3 + 0.5 * dist
        return w

    u_weights = u_shape_weights(w_max)  # (w_max,)

    ed_u_weighted = ED * u_weights.reshape(-1, 1)  # (w_max, m)
    ed_u_sum = ed_u_weighted.sum()
    ed_u_max = ed_u_weighted.max()
    features.extend([ed_u_sum, ed_u_max])

    esd_u_weighted = ESD * u_weights.reshape(-1, 1)
    esd_u_sum = esd_u_weighted.sum()
    esd_u_max = esd_u_weighted.max()
    features.extend([esd_u_sum, esd_u_max])

    # ===== 9. 每个属性维度的统计 =====
    for attr_idx in range(m):
        d_attr = D[:, attr_idx]  # (n,)
        features.extend([d_attr.mean(), d_attr.max(), d_attr.std()])

        s_attr = S[:, attr_idx]
        features.extend([s_attr.mean(), s_attr.max()])

    # ===== 10. 最大变化实体的特征 =====

    d_entity_total = D.sum(axis=1)  # (n,)
    max_d_idx = d_entity_total.argmax()

    max_d_is_dep = float(e_dep_mask[max_d_idx])
    features.append(max_d_is_dep)

    max_d_value = float(d_entity_total[max_d_idx])
    features.append(max_d_value)

    max_d_dep_count = float(e_col_sum[max_d_idx])
    features.append(max_d_dep_count)

    max_d_sd = float(SD[max_d_idx, :].sum())
    features.append(max_d_sd)

    # ===== 11. Top-K 变化实体的聚合特征 =====
    for k in [3, 5]:
        top_k_indices = np.argsort(d_entity_total)[-k:]

        top_k_d_sum = float(d_entity_total[top_k_indices].sum())
        features.append(top_k_d_sum)

        top_k_dep_count = float(e_dep_mask[top_k_indices].sum())
        features.append(top_k_dep_count)

        top_k_sd = float(SD[top_k_indices, :].sum())
        features.append(top_k_sd)

    # ===== 12. chain_length 特征 =====
    if chain_length is not None:
        cl = float(chain_length)
        features.extend([cl, cl ** 2])

    # ===== 13. 展平的原始特征 =====
    features.extend(E.flatten().tolist())
    features.extend(S.flatten().tolist())
    features.extend(D.flatten().tolist())

    return np.array(features, dtype=np.float32)


# ======================================================================
#  ONNX 推理引擎
# ======================================================================

class OnnxEIAModel:
    """
    ONNX 推理引擎：加载 scaler + 子模型 ONNX，实现 weighted soft voting。
    支持二分类（向后兼容）和四分类模式。

    目录结构：
        onnx_model/
        ├── eia_metadata.json    # 元数据（权重、阈值、特征索引等）
        ├── scaler.onnx          # StandardScaler
        ├── sub_0_xgb.onnx       # XGBoost 子模型
        ├── sub_1_lgb.onnx       # LightGBM 子模型
        └── sub_2_rf.onnx        # RandomForest 子模型
    """

    def __init__(self, model_dir: str):
        import onnxruntime as ort

        self.model_dir = model_dir

        # 加载元数据
        meta_path = os.path.join(model_dir, "eia_metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.model_type = self.metadata["model_type"]
        self.model_name = self.metadata["model_name"]
        self.threshold = self.metadata.get("best_threshold", 0.5)
        self.feature_indices = np.array(self.metadata["feature_indices"])
        self.feature_names = self.metadata["feature_names"]
        self.voting_weights = self.metadata.get("voting_weights", [1.0])
        self.sub_model_files = self.metadata["sub_models"]
        self.metrics = self.metadata.get("metrics", {})
        self.num_classes = self.metadata.get("num_classes", 2)

        # ONNX 会话选项（禁用多余日志）
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # ERROR only

        # 加载 scaler ONNX
        scaler_path = os.path.join(model_dir, "scaler.onnx")
        self.scaler_sess = ort.InferenceSession(scaler_path, sess_opts)
        self.scaler_input_name = self.scaler_sess.get_inputs()[0].name

        # 加载子模型 ONNX
        self.sub_sessions = []
        for sub_file in self.sub_model_files:
            if sub_file is None:
                self.sub_sessions.append(None)
                continue
            sub_path = os.path.join(model_dir, sub_file)
            sess = ort.InferenceSession(sub_path, sess_opts)
            self.sub_sessions.append(sess)

        logger.info("[EIA-ONNX] 加载完成: model=%s, num_classes=%d, threshold=%.3f, "
                     "子模型=%d, 特征数=%d",
                     self.model_name, self.num_classes, self.threshold,
                     len(self.sub_sessions), len(self.feature_names))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        对单个特征向量进行推理，返回各类别概率。

        Args:
            features: (num_all_features,) 全部特征向量（未选择、未标准化）

        Returns:
            probabilities: (num_classes,) 各类别概率向量
        """
        # 1. 特征选择
        selected = features[self.feature_indices].reshape(1, -1).astype(np.float32)

        # 2. Scaler 标准化
        scaled = self.scaler_sess.run(None, {self.scaler_input_name: selected})[0]
        scaled = scaled.astype(np.float32)

        # 3. 子模型推理 + Weighted Soft Voting
        if self.model_type == "voting":
            total_weight = sum(self.voting_weights)
            weighted_proba = np.zeros(self.num_classes)

            for idx, sess in enumerate(self.sub_sessions):
                if sess is None:
                    continue
                input_name = sess.get_inputs()[0].name
                result = sess.run(None, {input_name: scaled})

                # 解析概率输出（ONNX 输出格式：[labels, probabilities]）
                if len(result) >= 2:
                    proba = result[1]
                    if isinstance(proba, np.ndarray) and proba.ndim == 2:
                        p = proba[0]  # (num_classes,)
                    elif isinstance(proba, list):
                        p_item = proba[0]
                        if isinstance(p_item, dict):
                            p = np.array([float(p_item.get(c, 0)) for c in range(self.num_classes)])
                        elif isinstance(p_item, (list, np.ndarray)):
                            p = np.array(p_item, dtype=np.float32)
                        else:
                            p = np.zeros(self.num_classes)
                            p[0] = float(p_item)
                    else:
                        p = np.zeros(self.num_classes)
                        p[0] = float(proba)
                else:
                    p = np.zeros(self.num_classes)
                    p[int(result[0][0])] = 1.0

                # 确保 p 长度匹配
                if len(p) < self.num_classes:
                    p_full = np.zeros(self.num_classes)
                    p_full[:len(p)] = p
                    p = p_full

                weighted_proba += self.voting_weights[idx] * p

            return weighted_proba / total_weight
        else:
            # 单模型
            sess = self.sub_sessions[0]
            input_name = sess.get_inputs()[0].name
            result = sess.run(None, {input_name: scaled})
            if len(result) >= 2:
                proba = result[1]
                if isinstance(proba, np.ndarray) and proba.ndim == 2:
                    return proba[0]
            return np.zeros(self.num_classes)


# ======================================================================
#  EIA Manager
# ======================================================================

class OnnxNeuralEIAModel:
    """
    ONNX 推理引擎：加载 EIAMultiAgent 神经网络 ONNX 模型。
    支持四分类输出（CONTINUE/REPLAN/SUCCESS/FAIL）。
    """

    def __init__(self, model_path: str):
        import onnxruntime as ort

        self.model_path = model_path
        self.num_classes = 4

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3

        self.session = ort.InferenceSession(model_path, sess_opts)
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        logger.info("[EIA-ONNX-Neural] 加载完成: %s, inputs=%s, outputs=%s",
                     model_path, self.input_names, self.output_names)

    def predict(self, E_list: np.ndarray, S: np.ndarray, D: np.ndarray,
                agent_mask: np.ndarray, chain_lengths: np.ndarray,
                num_entities: int) -> np.ndarray:
        """
        神经网络 ONNX 推理。

        Args:
            E_list: (1, K_max, L_max, N_max)
            S: (1, N_max, M)
            D: (1, N_max, M)
            agent_mask: (1, K_max)
            chain_lengths: (1, K_max)
            num_entities: int

        Returns:
            logits: (num_classes,) 四分类 logits
        """
        feed = {
            "E_list": E_list.astype(np.float32),
            "S": S.astype(np.float32),
            "D": D.astype(np.float32),
            "agent_mask": agent_mask.astype(np.float32),
            "chain_lengths": chain_lengths.astype(np.int64),
            "num_entities": np.array([num_entities], dtype=np.int64),
        }
        result = self.session.run(None, feed)
        logits = result[0][0]  # (num_classes,)
        return logits


class EIAManager:
    """
    基于 ONNX 的环境影响评估管理器。

    支持两种模型类型：
        - classic: 经典 ML 模型（XGBoost + LightGBM + RF Voting）
        - neural: 神经网络模型（EIAMultiAgent）

    支持四元标签输出：
        - 0: CONTINUE（继续执行）
        - 1: REPLAN（重规划）
        - 2: SUCCESS（事件成功完成）
        - 3: FAIL（事件失败）

    推理流程：
        1. StateBase 提取器提取 (S_prev, D)
        2. 构建 per-agent E 矩阵
        3. 根据 model_type 选择推理路径：
           - classic: extract_features_v2 特征工程 → ONNX Voting 推理
           - neural: per-agent E padding → ONNX Neural 推理
        4. 四分类 argmax 判断

    Args:
        extractor: StateBase 子类实例（环境相关）
        onnx_model: OnnxEIAModel 实例（或 None）
        threshold: 重规划概率阈值
        L_max: 最大任务链长度（用于 padding）
        N_max: 最大实体数（用于 padding）
    """

    def __init__(
        self,
        extractor: "StateBase",
        onnx_model: Optional[OnnxEIAModel] = None,
        neural_model: Optional[OnnxNeuralEIAModel] = None,
        threshold: float = 0.5,
        L_max: int = 8,
        N_max: int = 20,
        model_type: str = "classic",
        K_max: int = 5,
    ):
        self.extractor = extractor
        self.model = onnx_model
        self.neural_model = neural_model
        self.threshold = threshold
        self.L_max = L_max
        self.N_max = N_max if N_max >= extractor.n_entities else max(N_max, 64)
        self.model_type = model_type
        self.K_max = K_max

        # 四分类标签名称
        self._LABEL_NAMES = {0: "CONTINUE", 1: "REPLAN", 2: "SUCCESS", 3: "FAIL"}

        # 调试缓存
        self._last_S: Optional[np.ndarray] = None
        self._last_D: Optional[np.ndarray] = None
        self._last_E: Optional[np.ndarray] = None
        self._last_p: Optional[float] = None
        self._last_per_agent_p: dict = {}
        self._last_label: int = 0
        self._last_proba: Optional[np.ndarray] = None

    # ================================================================
    # Factory: Create from config dict
    # ================================================================

    @classmethod
    def from_config(cls, config: dict, adapter: "EnvAdapter") -> Optional["EIAManager"]:
        """
        从配置创建 EIAManager。

        Config keys (under "eia"):
            enabled:    bool
            model_path: str — ONNX 模型目录路径（包含 eia_metadata.json）
            model_type: str — "classic" 或 "neural"（默认 "classic"）
            neural_model_path: str — 神经网络 ONNX 模型路径（仅 neural 模式）
            threshold:  float（可选，默认使用模型自带阈值）
            L_max:      int（默认 8）
            N_max:      int（默认 20）
            K_max:      int（默认 5，仅 neural 模式）
        """
        eia_cfg = config.get("eia", {})
        if not eia_cfg.get("enabled", False):
            return None

        # ── 构建 extractor ──
        extractor = cls._create_extractor(config, adapter)
        if extractor is None:
            logger.warning("[EIA] 无法为环境 '%s' 创建状态提取器",
                           config.get("env_name", "unknown"))
            return None

        L_max = eia_cfg.get("L_max", 8)
        N_max = eia_cfg.get("N_max", 64)
        K_max = eia_cfg.get("K_max", 5)
        model_type = eia_cfg.get("model_type", "classic")

        # ── 加载 ONNX 模型 ──
        model_path = eia_cfg.get("model_path", "")
        onnx_model = None
        neural_model = None

        if model_type == "neural":
            # 神经网络模式：加载 EIAMultiAgent ONNX
            neural_path = eia_cfg.get("neural_model_path", model_path)
            if neural_path:
                if not os.path.isabs(neural_path):
                    syncplan_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    neural_path = os.path.join(syncplan_root, neural_path)
                if os.path.exists(neural_path):
                    try:
                        neural_model = OnnxNeuralEIAModel(neural_path)
                        logger.info("[EIA] Neural ONNX 模型加载成功: %s", neural_path)
                    except Exception as e:
                        logger.error("[EIA] Neural ONNX 模型加载失败: %s — %s", neural_path, e)
                else:
                    logger.warning("[EIA] Neural 模型不存在: %s", neural_path)
        else:
            # 经典 ML 模式
            if model_path:
                if not os.path.isabs(model_path):
                    syncplan_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    model_path = os.path.join(syncplan_root, model_path)
                meta_path = os.path.join(model_path, "eia_metadata.json")
                if os.path.exists(meta_path):
                    try:
                        onnx_model = OnnxEIAModel(model_path)
                        logger.info("[EIA] Classic ONNX 模型加载成功: %s", model_path)
                    except Exception as e:
                        logger.error("[EIA] Classic ONNX 模型加载失败: %s — %s", model_path, e)
                else:
                    logger.warning("[EIA] 模型目录不存在或缺少 eia_metadata.json: %s", model_path)

        threshold = eia_cfg.get("threshold", None)
        if threshold is None and onnx_model is not None:
            threshold = onnx_model.threshold
        elif threshold is None:
            threshold = 0.5

        manager = cls(
            extractor=extractor,
            onnx_model=onnx_model,
            neural_model=neural_model,
            threshold=threshold,
            L_max=L_max,
            N_max=N_max,
            model_type=model_type,
            K_max=K_max,
        )
        logger.info("[EIA] 初始化完成: model_type=%s, n=%d, m=%d, L_max=%d, N_max=%d, K_max=%d, threshold=%.3f",
                     model_type, extractor.n_entities, extractor.m_attributes,
                     L_max, N_max, K_max, threshold)
        return manager

    @staticmethod
    def _create_extractor(config: dict, adapter: "EnvAdapter") -> Optional["StateBase"]:
        """根据环境名称创建对应的 StateBase 子类。"""
        env_name = config.get("env_name", "")
        env_params = config.get("env_params", {})

        if env_name == "overcooked":
            from adapters.state_overcooked import OvercookedStateExtractor
            layout = env_params.get("layout_name", "symmetric_room")
            return OvercookedStateExtractor(layout_name=layout)

        return None

    # ================================================================
    # Public API — called by Director
    # ================================================================

    def reset(self) -> None:
        """重置提取器状态。在 episode 开始时调用。"""
        self.extractor.reset()
        self._last_S = None
        self._last_D = None
        self._last_E = None
        self._last_p = None
        self._last_per_agent_p = {}
        self._last_label = 0
        self._last_proba = None

    def update_state(self, state: Any) -> None:
        """
        更新状态提取器（不执行推理）。
        在第一步或 E 矩阵尚不可用时使用。
        """
        S_prev, D = self.extractor.extract(state)
        self._last_S = S_prev
        self._last_D = D

    def check(
        self,
        state: Any,
        agents: List["SyncPlanAgent"],
        adapter: "EnvAdapter",
    ) -> tuple:
        """
        完整 EIA 检查：提取状态 → 构建 E → 模型推理 → 四分类判断。

        支持两种模型类型：
            - classic: per-agent 合并 E → 特征工程 → Voting 推理 → argmax
            - neural: per-agent E padding → EIAMultiAgent ONNX 推理 → argmax

        Returns:
            (triggered: bool, confidence: float, debug_info: dict)

            triggered:
                - label=0 (CONTINUE): False
                - label=1 (REPLAN):   True
                - label=2 (SUCCESS):  True
                - label=3 (FAIL):     True

            debug_info 新增字段：
                - predicted_label: int (0/1/2/3)
                - predicted_label_name: str
                - class_proba: list[float] (各类别概率)
                - exit: bool (是否事件终止)
                - exit_reason: str ("success" / "fail" / None)
        """
        # 1. 提取状态
        S_prev, D = self.extractor.extract(state)
        self._last_S = S_prev
        self._last_D = D

        # 2. 构建 per-agent E 矩阵
        per_agent_data = self.build_E_matrix_per_agent(agents, adapter)

        if not per_agent_data:
            self._last_p = 0.0
            self._last_E = None
            self._last_per_agent_p = {}
            self._last_label = 0
            self._last_proba = np.array([1.0, 0.0, 0.0, 0.0])
            return False, 0.0, self._build_debug_info()

        # 3. 模型推理
        has_model = (self.model_type == "neural" and self.neural_model is not None) or \
                    (self.model_type == "classic" and self.model is not None)

        if not has_model:
            self._last_p = 0.0
            self._last_E = None
            self._last_per_agent_p = {}
            self._last_label = 0
            self._last_proba = np.array([1.0, 0.0, 0.0, 0.0])
            return False, 0.0, self._build_debug_info()

        if self.model_type == "neural":
            # ── 神经网络模式 ──
            proba = self._forward_neural(S_prev, D, per_agent_data)
        else:
            # ── 经典 ML 模式 ──
            proba = self._forward_classic(S_prev, D, per_agent_data)

        # 4. 四分类 argmax
        predicted_label = int(np.argmax(proba))
        confidence = float(proba[predicted_label])

        self._last_p = confidence
        self._last_label = predicted_label
        self._last_proba = proba

        # 判断是否触发
        triggered = predicted_label != 0  # 非 CONTINUE 均触发

        return triggered, confidence, self._build_debug_info()

    def build_E_matrix_per_agent(
        self,
        agents: List["SyncPlanAgent"],
        adapter: "EnvAdapter",
    ) -> dict:
        """
        构建 per-agent 任务-实体依赖矩阵 E。

        Returns:
            dict: {agent_name: (E: np.ndarray shape (w, n), chain_length: int)}
        """
        n = self.extractor.n_entities
        result = {}

        # Determine if HoK environment (n >= 34 and env_name is hok)
        is_hok = (n >= 34)

        for agent in agents:
            if not agent.has_chain:
                continue

            agent_name = getattr(agent, 'name', None) or getattr(agent, 'agent_name', '')
            tasks = list(agent.subtask_chain)
            w = len(tasks)

            if w == 0:
                continue

            E = np.zeros((w, n), dtype=np.float32)

            for task_idx, task in enumerate(tasks):
                if is_hok:
                    row = build_hok_E_row(task, n_entities=n, agent_name=agent_name)
                else:
                    row = build_E_row(task, n_entities=n, agent_name=agent_name)
                E[task_idx, :] = row

            result[agent_name] = (E, w)

        return result

    def build_E_matrix(
        self,
        agents: List["SyncPlanAgent"],
        adapter: "EnvAdapter",
    ) -> tuple:
        """
        构建所有 agent 合并的 E 矩阵（向后兼容）。

        Returns:
            (E: np.ndarray shape (w, n), chain_length: int)
        """
        n = self.extractor.n_entities

        all_tasks = []
        for agent in agents:
            if agent.has_chain:
                agent_name = getattr(agent, 'name', None) or getattr(agent, 'agent_name', '')
                for task in agent.subtask_chain:
                    all_tasks.append((task, agent_name))

        w = len(all_tasks)
        if w == 0:
            return np.zeros((1, n), dtype=np.float32), 0

        E = np.zeros((w, n), dtype=np.float32)

        for task_idx, (task, agent_name) in enumerate(all_tasks):
            row = build_E_row(task, n_entities=n, agent_name=agent_name)
            E[task_idx, :] = row

        return E, w

    # ── 向后兼容的静态方法 ──

    @staticmethod
    def _agent_name_to_entity_index(agent_name: str) -> int:
        return agent_name_to_entity_index(agent_name)

    @staticmethod
    def _get_other_agent_index(agent_name: str) -> int:
        return get_other_agent_index(agent_name)

    @staticmethod
    def _is_collaborative_task(task_text: str) -> bool:
        return is_collaborative_task(task_text)

    @staticmethod
    def _facility_to_entity_indices(facility: str, entity_names: List[str] = None) -> List[int]:
        return facility_to_entity_indices(facility)

    # ================================================================
    # Internal: ONNX 推理
    # ================================================================

    def _forward(
        self,
        S_prev: np.ndarray,
        D: np.ndarray,
        E: np.ndarray,
        chain_length: int,
    ) -> np.ndarray:
        """
        经典 ML ONNX 模型推理：特征工程 → 特征选择 → Scaler → Voting → 四分类概率。

        Returns:
            (num_classes,) 各类别概率向量
        """
        n = self.extractor.n_entities
        m = self.extractor.m_attributes

        E_padded = _pad_2d(E, self.L_max, self.N_max)
        S_padded = _pad_2d(S_prev, self.N_max, m)
        D_padded = _pad_2d(D, self.N_max, m)

        cl = min(chain_length, self.L_max)
        features = extract_features_v2_single(E_padded, S_padded, D_padded, cl)

        proba = self.model.predict_proba(features)
        return proba

    def _forward_classic(
        self,
        S_prev: np.ndarray,
        D: np.ndarray,
        per_agent_data: dict,
    ) -> np.ndarray:
        """
        经典 ML 模式推理：per-agent E 合并 → 特征工程 → Voting 推理。

        Returns:
            (num_classes,) 各类别概率向量
        """
        # 合并所有 agent 的 E 矩阵
        all_rows = []
        for agent_name, (E, chain_length) in per_agent_data.items():
            if chain_length > 0:
                all_rows.append(E)

        if not all_rows:
            return np.array([1.0, 0.0, 0.0, 0.0])

        E_merged = np.concatenate(all_rows, axis=0)
        total_cl = E_merged.shape[0]

        proba = self._forward(S_prev, D, E_merged, total_cl)

        # 缓存
        self._last_E = E_merged
        self._last_per_agent_p = {
            name: float(np.max(proba)) for name in per_agent_data
        }

        return proba

    def _forward_neural(
        self,
        S_prev: np.ndarray,
        D: np.ndarray,
        per_agent_data: dict,
    ) -> np.ndarray:
        """
        神经网络模式推理：per-agent E padding → EIAMultiAgent ONNX 推理。

        Returns:
            (num_classes,) softmax 概率向量
        """
        n = self.extractor.n_entities
        m = self.extractor.m_attributes

        # 构建 (1, K_max, L_max, N_max) E 张量
        E_list = np.zeros((1, self.K_max, self.L_max, self.N_max), dtype=np.float32)
        agent_mask = np.zeros((1, self.K_max), dtype=np.float32)
        chain_lengths = np.zeros((1, self.K_max), dtype=np.int64)

        agent_names = sorted(per_agent_data.keys())
        for k, agent_name in enumerate(agent_names[:self.K_max]):
            E_agent, cl = per_agent_data[agent_name]
            if cl == 0:
                continue
            cl_clamped = min(cl, self.L_max)
            E_padded = _pad_2d(E_agent[:cl_clamped], self.L_max, self.N_max)
            E_list[0, k] = E_padded
            agent_mask[0, k] = 1.0
            chain_lengths[0, k] = cl_clamped

        # S, D padding
        S_padded = _pad_2d(S_prev, self.N_max, m)[np.newaxis, ...]  # (1, N_max, M)
        D_padded = _pad_2d(D, self.N_max, m)[np.newaxis, ...]      # (1, N_max, M)

        # ONNX 推理
        logits = self.neural_model.predict(
            E_list, S_padded, D_padded,
            agent_mask, chain_lengths,
            num_entities=n
        )

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        proba = exp_logits / exp_logits.sum()

        # 缓存
        self._last_per_agent_p = {
            name: float(np.max(proba)) for name in per_agent_data
        }
        if agent_names:
            self._last_E = per_agent_data[agent_names[0]][0]

        return proba

    # ================================================================
    # Debug / Logging
    # ================================================================

    def _build_debug_info(self) -> dict:
        info = {
            "S_prev": self._last_S,
            "D": self._last_D,
            "E": self._last_E,
            "p_replan": self._last_p,
            "threshold": self.threshold,
            "step_count": self.extractor.step_count,
            "model_type": self.model_type,
            "predicted_label": self._last_label,
            "predicted_label_name": self._LABEL_NAMES.get(self._last_label, "unknown"),
            "class_proba": self._last_proba.tolist() if self._last_proba is not None else None,
        }
        if hasattr(self, '_last_per_agent_p') and self._last_per_agent_p:
            info["per_agent_p"] = self._last_per_agent_p

        # 事件终止标记
        if self._last_label == 2:  # SUCCESS
            info["exit"] = True
            info["exit_reason"] = "success"
        elif self._last_label == 3:  # FAIL
            info["exit"] = True
            info["exit_reason"] = "fail"
        else:
            info["exit"] = False
            info["exit_reason"] = None

        return info

    def get_debug_info(self) -> dict:
        """返回上次评估的中间数据。"""
        return self._build_debug_info()

    def pretty_print_last(self, title: str = "") -> str:
        """格式化打印上次评估的 S 和 D 矩阵。"""
        if self._last_S is None:
            return "(No evaluation yet)"
        text = self.extractor.pretty_print(self._last_S, self._last_D, title=title)
        p = self._last_p if self._last_p is not None else 0.0
        text += f"  P(replan) = {p:.4f}    threshold = {self.threshold}\n"
        if self._last_proba is not None:
            text += f"  Class proba: {self._last_proba.tolist()}\n"
            text += f"  Predicted: {self._LABEL_NAMES.get(self._last_label, 'unknown')} (label={self._last_label})\n"
        return text


# ======================================================================
#  工具函数
# ======================================================================

def _pad_2d(arr: np.ndarray, target_rows: int, target_cols: int) -> np.ndarray:
    """将 2D numpy 数组填充到目标尺寸。"""
    r, c = arr.shape
    padded = np.zeros((target_rows, target_cols), dtype=np.float32)
    padded[:min(r, target_rows), :min(c, target_cols)] = \
        arr[:min(r, target_rows), :min(c, target_cols)]
    return padded
