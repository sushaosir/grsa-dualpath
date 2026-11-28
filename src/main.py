import csv
import numpy as np
import warnings
import os
import re
import glob
import time
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from utils import para_init
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
try:
    from imblearn.ensemble import BalancedRandomForestClassifier
except ImportError:
    pass
from river import forest
warnings.filterwarnings("ignore")
from tqdm import tqdm

class DataStream:
    def __init__(self, X, y):
        self.X = np.array(X)
        self.y = np.array(y)
        self.n_samples = len(self.X)
        self.current_index = 0

    def has_more_samples(self):
        return self.current_index < self.n_samples

    def next_sample(self, batch_size=1):
        end_index = min(self.current_index + batch_size, self.n_samples)
        X_batch = self.X[self.current_index:end_index]
        y_batch = self.y[self.current_index:end_index]
        self.current_index = end_index
        return X_batch, y_batch


def cal_Gmeans(y_real, y_pred, num_classes=4):
    correct_types = np.zeros(num_classes)
    count_types = np.zeros(num_classes)
    for p in range(len(y_real)):
        c = int(y_real[p])
        if c < num_classes:
            count_types[c] += 1
            if y_real[p] == y_pred[p]:
                correct_types[c] += 1
    acc_types = np.zeros(num_classes)
    for p in range(num_classes):
        acc_types[p] = correct_types[p] / count_types[p] if count_types[p] > 0 else 1.0
    return np.power(np.prod(acc_types), 1.0 / num_classes)


if __name__ == '__main__':
    start_time = time.time()

    DATASET_NAME = 'JNU_b15s2'
    batchsize = 5
    n_anchor = 50
    n_round = 30
    n_ratios = [30, 75]
    RUN_TAG = 'BS'
    ENABLE_EXT_BASELINE = False   # True 时才计算 BRF / SVM / ARF（耗时极大）

    data_dir = f'./dataset3/{DATASET_NAME}/'
    _avail = sorted(glob.glob(f'{data_dir}label_off_ratio(*).csv'))
    if not _avail:
        raise FileNotFoundError(f"{data_dir} 下未找到 label_off_ratio(*).csv，请检查数据集是否已生成")
    sample_labels = np.array(pd.read_csv(_avail[0], header=None)).flatten()
    n_class = len(np.unique(sample_labels))
    print(f"当前运行数据集: {DATASET_NAME} | 自动识别类别数: {n_class}")

    # 对照：快头 / 慢头 / 完整框架
    # ===== 2x2x2 消融：原始特征组（A = [H, X]，不含马氏距离特征）=====
    # 原始 + GRSA      : enable_class_mahal=True,  enable_mahal_feature=False  -> 只用几何做准入判据
    # 原始 + 全量       : enable_class_mahal=False, enable_mahal_feature=False  -> 纯原始特征
    # 原始 + GRSA + 双路径 : 同第一行，另开 dual_head
    # ===== 温度校准对照：未校准 vs 校准（α=0.2）=====
    clf_name_list_all = [[
        'M4A_top1_DualHead_dascB5'
    ]]

    _metrics_rows = []
    _inject_logs = {}      # clf_name -> 先验注入/未注入记录
    _mga_cert_cache = {}   # (config, ratio) -> 上岗证结果

    for clf_name_list in clf_name_list_all:
        num_clf = len(clf_name_list)
        num_ratio = len(n_ratios)
        acc_list = [[[[] for _ in range(n_round)] for _ in range(num_clf)] for _ in range(num_ratio)]
        gmeans_list = [[[[] for _ in range(n_round)] for _ in range(num_clf)] for _ in range(num_ratio)]
        f1_list = [[[[] for _ in range(n_round)] for _ in range(num_clf)] for _ in range(num_ratio)]
        recall_list = [[[[] for _ in range(n_round)] for _ in range(num_clf)] for _ in range(num_ratio)]

        for ratio_index, ratio in enumerate(n_ratios):
            data_off = np.array(pd.read_csv(f"{data_dir}data_off_ratio({ratio}).csv", header=None))
            label_off = np.array(pd.read_csv(f"{data_dir}label_off_ratio({ratio}).csv", header=None)).flatten()
            data_stream = np.array(pd.read_csv(f"{data_dir}data_stream_ratio({ratio}).csv", header=None))
            label_stream = np.array(pd.read_csv(f"{data_dir}label_stream_ratio({ratio}).csv", header=None)).flatten()
            max_samples = len(data_stream)

            _suffix = f'_{RUN_TAG}' if RUN_TAG else ''
            directory_path = (f'./result_{DATASET_NAME}_batchsize({batchsize})'
                              f'_nRatios({len(n_ratios)}){_suffix}/')
            os.makedirs(directory_path, exist_ok=True)

            for n_clf in range(len(clf_name_list)):
                clf_name = clf_name_list[n_clf]
                para_clf = para_init(n_anchor=n_anchor)
                y_pred_all, y_true_all = [], []
                t1 = time.time()
                round_path = directory_path + f'Gmean_per_round/'
                os.makedirs(round_path, exist_ok=True)

                _cm_acc = None          # 30 轮累计混淆矩阵
                for round_idx in range(n_round):
                    np.random.seed(round_idx + 42)
                    # 初始化外部基线收集器
                    _brf_preds, _svm_preds = [], []
                    _arf_preds, _arf_trues = [], []
                    _arf_model = forest.ARFClassifier(n_models=10, seed=round_idx + 42) if ENABLE_EXT_BASELINE else None
                    _brf_gmean, _svm_gmean, _arf_gmean = 0.0, 0.0, 0.0
                    import random
                    random.seed(round_idx + 42)

                    clf = para_clf.get_clf("clf_MPOSRVFL_Base")

                    clf.enable_class_mahal = True
                    clf.mahal_rho = 0.2

                    if clf_name == 'M4A_top1':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0

                    elif clf_name == 'M4A_top1_CE_Frozen':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True  # 直接用 CE 头预测

                    elif clf_name == 'M4A_top1_DualHead_a02':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.expert_head_enable = False
                        clf.dual_head_alpha = 0.2

                    elif clf_name == 'M4A_top1_DualHead_a03':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.expert_head_enable = False
                        clf.dual_head_alpha = 0.3

                    elif clf_name == 'M4A_top1_DualHead_adapt_b05':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_adaptive = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_beta = 0.5

                    elif clf_name == 'M4A_top1_DualHead_adapt_b10':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_adaptive = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_beta = 1.0

                    elif clf_name == 'M4A_top1_DualHead_a04':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.4

                    elif clf_name == 'M4A_top1_DualHead_a01':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.1

                    elif clf_name == 'M4A_top1_DualHead_a05':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.5

                    elif clf_name == 'M4A_top1_DualHead_a07':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.7

                    elif clf_name == 'M4A_top1_CE_Online_NoBal':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_output_enable = True
                        clf.ce_online_update = True
                        clf.ce_online_constrained = True
                        clf.ce_use_balanced = False

                    elif clf_name == 'M4A_top1_DualHead_q07':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_weight_q = 0.7

                    elif clf_name == 'M4A_top1_DualHead_C01':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_C = 0.1

                    elif clf_name == 'M4A_top1_DualHead_logq05':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_logpool = True
                        clf.ce_weight_q = 0.5

                    elif clf_name == 'M4A_top1_DualHead_logpool':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_logpool = True

                    elif clf_name == 'M4A_top1_DualHead_q05':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_weight_q = 0.5

                    elif clf_name == 'M4A_top1_DualHead_ema_q05':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.ce_weight_q = 0.5

                    elif clf_name == 'M4A_top1_DualHead_ema_log':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dual_head_logpool = True

                    elif clf_name == 'M4A_top1_DualHead_rb0':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.rvfl_beta = 0.0

                    elif clf_name == 'M4A_top1_DualHead_cra':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5
                        clf.cra_diag = True

                    elif clf_name == 'M4A_top1_CSGOL':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.csgol_mode = True

                    elif clf_name.startswith('RHO_'):
                        # 收缩系数敏感性：逐字段与 dascB5 一致，仅改 rho
                        clf.enable_class_mahal = True
                        clf.mahal_rho = float(clf_name.split('_')[1])
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5

                    elif clf_name == 'ENS_both_update':
                        # 对照1：两条路径都在线更新（取消冻结参照）
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5
                        clf.ce_online_update = True

                    elif clf_name == 'ENS_alpha05':
                        # 对照2：两路径等权融合（取消非对称权重）
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5
                        clf.dual_head_alpha = 0.5

                    elif clf_name.lower().startswith('admit_randmat'):
                        # 等更新预算对照：随机选择 + 每 k 批放行一次（k 与 GRSA 实测准入率对齐）
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5
                        _mt = re.findall(r'(\d+)$', clf_name)
                        clf.grsa_mode = 'random_m'
                        clf.admit_period = int(_mt[0]) if _mt else 6

                    elif clf_name.upper().startswith('ADMIT_'):
                        # 准入策略对照：admit_random / admit_conf / admit_minority / admit_grsa
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5
                        _am = clf_name.lower().replace('admit_','')
                        clf.grsa_mode = {'random':'random','conf':'conf','minority':'minority','grsa':'grsa'}[_am]

                    elif clf_name == 'M4A_top1_DualHead_dascB5':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4
                        clf.rvfl_beta = 0.5

                    elif clf_name == 'M4A_top1_DualHead_dascS':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.3
                        clf.dasc_tau_off = 0.3

                    elif clf_name == 'M4A_top1_DualHead_dascA':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.1
                        clf.dasc_tau_off = 0.3

                    elif clf_name == 'M4A_top1_DualHead_dascB':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dasc_enable = True
                        clf.dasc_tau_on = 0.05
                        clf.dasc_tau_off = 0.4

                    elif clf_name == 'M4A_top1_DualHead_rb07':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.rvfl_beta = 0.7

                    elif clf_name == 'M4A_top1_DualHead_rb05':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.rvfl_beta = 0.5

                    elif clf_name == 'M4A_top1_DualHead_rb1':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.rvfl_beta = 1.0

                    elif clf_name == 'M4A_top1_DualHead_agr2':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dual_head_agree = True
                        clf.pi_ref = 0.0714
                        clf.pi_gamma = 1.0

                    elif clf_name == 'M4A_top1_DualHead_agr':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.dual_head_agree = True

                    elif clf_name == 'M4A_top1_DualHead_ema_a15':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.15
                        clf.ce_ema = True

                    elif clf_name == 'M4A_top1_DualHead_ema_a10':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.1
                        clf.ce_ema = True

                    elif clf_name == 'M4A_top1_DualHead_ema_a30':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.3
                        clf.ce_ema = True

                    elif clf_name == 'M4A_top1_DualHead_ema995':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.ce_ema_mom = 0.995

                    elif clf_name == 'M4A_top1_DualHead_ema999':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True
                        clf.ce_ema_mom = 0.999

                    elif clf_name == 'M4A_top1_DualHead_ema':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_ema = True

                    elif clf_name == 'M4A_top1_CE_ema':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_output_enable = True
                        clf.ce_ema = True

                    elif clf_name == 'M4A_top1_CE_prechk':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_output_enable = True
                        clf.precheck = True

                    elif clf_name == 'M4A_top1_CE_wit':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_output_enable = True
                        clf.wit_enable = True

                    elif clf_name == 'M4A_top1_CE_noMahal':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_output_enable = True
                        clf.ce_input = 'A_nomahal'

                    elif clf_name == 'M4A_top1_CE_Xonly':
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_output_enable = True
                        clf.ce_input = 'X'

                    elif clf_name == 'M4A_top1_DualHead_nls':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_supp_gate = True
                        clf.supp_tau = 0.5
                        clf.supp_k = 10

                    elif clf_name == 'M4A_top1_DualHead_tau1':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.ce_prior_tau = 0.6

                    elif clf_name == 'M4A_top1_DualHead_flip':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_flip_gate = True
                        clf.gate_abs_mode = True
                        clf.gate_tau_r = 0.60
                        clf.gate_tau_c = 0.80

                    elif clf_name == 'M4A_top1_DualHead_condZ':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_cond = True
                        clf.cond_zscore = True
                        clf.cond_alpha = 0.2
                        clf.cond_classes = None

                    elif clf_name == 'M4A_top1_DualHead_cond':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_cond = True
                        clf.cond_alpha = 0.2
                        clf.cond_classes = None

                    elif clf_name == 'M4A_top1_DualHead_clsSoft':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_classwise_auto = True
                        clf.dual_head_classwise_soft = True
                        clf.alpha_min = 0.05
                        clf.alpha_max = 0.40

                    elif clf_name == 'M4A_top1_DualHead_clsCV':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_classwise_auto = True

                    elif clf_name == 'M4A_top1_DualHead_clsB':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_classwise = True
                        clf.dual_head_alpha_class = np.array([0.0, 0.0, 0.0, 0.2, 0.2])

                    elif clf_name == 'M4A_top1_DualHead_a02_geo':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2
                        clf.dual_head_geo_arb = True

                    elif clf_name == 'M4A_top1_DualHead_LRplain_a05':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.5
                        clf.ce_use_balanced = False
                        clf.dual_head_mode = 'prob'

                    elif clf_name == 'M4A_top1_DualHead_vote':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_mode = 'vote'

                    elif clf_name == 'M4A_top1_DualHead_val':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2

                    elif clf_name == 'M4A_top1_MarginExpert_a02':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True  # <--- 必须为 True！
                        clf.expert_head_enable = True  # <--- 开启路径1专家头！
                        clf.dual_head_alpha = 0.2

                    elif clf_name.startswith('HeadSwap_'):
                        # 命名：HeadSwap_<head>_dual / _solo / _a<alpha>，末尾可加 _raw
                        #   例：HeadSwap_svm_dual、HeadSwap_lda_solo_raw
                        _hp = clf_name.split('_')
                        _is_raw = 'raw' in _hp[2:]
                        clf.enable_class_mahal = not _is_raw
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = not _is_raw
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_head_type = _hp[1]
                        _mode = _hp[2]
                        if _mode == 'solo':
                            clf.dual_head_enable = False
                            clf.ce_output_enable = True
                            clf.m4_mode = None          # 纯慢头诊断，不需要在线更新
                        else:
                            clf.dual_head_enable = True
                            clf.dual_head_alpha = (0.2 if _mode == 'dual'
                                                   else float(_mode[1:]))

                    elif clf_name == 'Abl_raw_GRSA_single':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = False  # 不拼几何特征
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0

                    elif clf_name == 'Abl_raw_full_dual':
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = 'full'
                        clf.thresh_major = 0.80      # 多数类置信度硬阈值
                        clf.thresh_minor = 0.65      # 少数类置信度硬阈值
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2

                    elif clf_name == 'Abl_raw_GRSA_dual':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = False
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2

                    elif clf_name == 'Abl_raw_full_single':
                        clf.enable_class_mahal = False      # 不算几何 → 用原始特征
                        clf.enable_mahal_feature = False
                        clf.m4_mode = 'full'                # 真正的全量更新
                        clf.thresh_major = 0.80      # 多数类置信度硬阈值
                        clf.thresh_minor = 0.65      # 少数类置信度硬阈值
                        clf.dual_head_enable = False

                    elif clf_name == 'Abl_CM_full_single':
                        clf.enable_class_mahal = True       # 必须开，否则拼不出几何特征
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.m4_mode = 'full'
                        clf.thresh_major = 0.80      # 多数类置信度硬阈值
                        clf.thresh_minor = 0.65      # 少数类置信度硬阈值
                        clf.dual_head_enable = False

                    elif clf_name == 'Abl_CM_full_dual':
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.m4_mode = 'full'
                        clf.thresh_major = 0.80      # 多数类置信度硬阈值
                        clf.thresh_minor = 0.65      # 少数类置信度硬阈值
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2

                    elif clf_name == 'Abl_raw_ce_only':
                        # 诊断用：原始特征 + 纯离线 CE 头（不融合、不更新）
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None               # 不做任何在线更新
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True      # 预测直接走 CE 头

                    elif clf_name == 'LA_ce_only_off':
                        # 档1：冻结 CE 头 + 输出端离线先验注入（等价于 tau=1 的后验 logit adjustment）
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True
                        clf.ce_use_balanced = True
                        clf.ce_prior_inject = True

                    elif clf_name == 'LA_ce_only_mis':
                        # 档1'：先验失配版——用 5:1 的先验去校正任意比例的流，检验静态校正对先验误差的敏感性
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True
                        clf.ce_use_balanced = True
                        clf.ce_prior_inject = True
                        _mis = np.full(n_class, 1.0 / n_class)  # 均匀先验：与任何真实比例都不同
                        clf.ce_prior_override = _mis

                    elif clf_name == 'LA_tau_off':
                        # 同构对照：与 CE_Frozen 逐字段相同，仅不开启先验注入（τ 曲线 0 点）
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True
                        clf.ce_use_balanced = True
                        clf.ce_prior_inject = False

                    elif clf_name.startswith('LA_tau_'):
                        # tau 敏感性：与上面完全同构，仅打开注入并设定强度
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True
                        clf.ce_use_balanced = True
                        clf.ce_prior_inject = True
                        clf.ce_prior_tau = float(clf_name.split('_')[-1])

                    elif clf_name == 'Abl_raw_rvfl_static':
                        # D7：静态 RVFL（不更新、不融合），用于分离 D6 的崩塌归因
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None
                        clf.dual_head_enable = False
                        clf.ce_output_enable = False

                    elif clf_name == 'Abl_ceInputX_solo_raw':
                        # D3：慢头输入换成 X_enc（不含随机增强节点），检验虚假相关假设
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True
                        clf.ce_input = 'X'

                    elif clf_name == 'Abl_lrplain_solo_raw':
                        # D4：去掉 class_weight='balanced'，检验 H-bal
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None
                        clf.dual_head_enable = False
                        clf.ce_output_enable = True
                        clf.ce_use_balanced = False

                    elif clf_name == 'Abl_raw_fuse_noupdate':
                        # D6：不写入、只融合，分离写入偏置与融合偏置
                        clf.enable_class_mahal = False
                        clf.enable_mahal_feature = False
                        clf.m4_mode = None
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = 0.2

                    elif clf_name.startswith('PN_') or clf_name.startswith('PNb_'):
                        # 先验中性慢头：PN_ = 注入版（保留 balanced，输出端乘先验）
                        #               PNb_ = 重训版（不加 balanced）
                        # 命名：PN_cm_solo / PN_cm_dual / PNb_cm_solo / PNb_cm_dual
                        _pp = clf_name.split('_')
                        _is_b = clf_name.startswith('PNb_')
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = True
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_use_balanced = not _is_b
                        clf.ce_prior_inject = (not _is_b)
                        if _pp[2] == 'dual':
                            clf.dual_head_enable = True
                            clf.dual_head_alpha = 0.2
                        else:
                            clf.dual_head_enable = False
                            clf.ce_output_enable = True

                    elif clf_name.startswith('Anchor_'):
                        # 命名：Anchor_<cm|raw>_<solo|dual>
                        _ap = clf_name.split('_')
                        _is_raw = (_ap[1] == 'raw')
                        clf.enable_class_mahal = True
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = not _is_raw
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_head_type = 'anchor'
                        if _ap[2] == 'dual':
                            clf.dual_head_enable = True
                            clf.dual_head_alpha = 0.2
                        else:
                            clf.dual_head_enable = False
                            clf.ce_output_enable = True

                    elif clf_name.startswith('MGA_'):
                        # 命名：MGA_<raw|cm>_<lr|lda>
                        # 慢头只做写入审计，不进入输出端
                        _mp = clf_name.split('_')
                        _is_raw = (_mp[1] == 'raw')
                        clf.enable_class_mahal = True          # GRSA 需要几何算比值
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = not _is_raw  # 几何特征是否拼入 A
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.ce_head_type = _mp[2]               # lr / lda
                        clf.audit_enable = True                 # 由上岗证覆盖
                        clf.dual_head_enable = False            # 不进输出端
                        clf.ce_output_enable = False

                    elif clf_name.startswith('AblAlphaRaw_a'):
                        # 原始特征 + GRSA + 双路径，扫描融合系数 alpha
                        # 命名：AblAlphaRaw_a0.02 / _a0.05 / _a0.1 / _a0.2
                        _alpha_raw = float(clf_name.split('_a')[-1])
                        clf.enable_class_mahal = True        # GRSA 门控需要几何
                        clf.mahal_rho = 0.2
                        clf.enable_mahal_feature = False     # 但几何不进特征 A
                        clf.update_step = 1.0
                        clf.m4_mode = 'top1'
                        clf.m4_mu_min = 0.3
                        clf.m4_mahal_min = 2.0
                        clf.dual_head_enable = True
                        clf.dual_head_alpha = _alpha_raw

                    # ===== MGA 上岗证：离线 5-fold CV 判定慢头是否有资格审计 =====
                    if clf_name.startswith('MGA_'):
                        from sklearn.model_selection import StratifiedKFold
                        _ck = (clf_name, ratio)
                        if _ck not in _mga_cert_cache:
                            _skf = StratifiedKFold(n_splits=5, shuffle=True,
                                                   random_state=42)
                            _slow_g, _fast_g = [], []
                            for _tr, _va in _skf.split(data_off, label_off.astype(int)):
                                for _role in ('slow', 'fast'):
                                    _c = para_clf.get_clf("clf_MPOSRVFL_Base")
                                    _c.enable_class_mahal = clf.enable_class_mahal
                                    _c.mahal_rho = clf.mahal_rho
                                    _c.enable_mahal_feature = clf.enable_mahal_feature
                                    _c.ce_head_type = clf.ce_head_type
                                    _c.ce_use_balanced = True
                                    _c.m4_mode = 'top1'
                                    _c.m4_mu_min = 0.3
                                    _c.m4_mahal_min = 2.0
                                    if _role == 'slow':
                                        _c.dual_head_enable = False
                                        _c.ce_output_enable = True
                                    else:
                                        _c.dual_head_enable = False
                                        _c.ce_output_enable = False
                                    _c.fit(data_off[_tr], label_off[_tr])
                                    _p = _c.predict(data_off[_va])
                                    _g = cal_Gmeans(label_off[_va].astype(int), _p,
                                                    num_classes=n_class)
                                    if _role == 'slow':
                                        _slow_g.append(_g)
                                    else:
                                        _fast_g.append(_g)
                            _slow_m = float(np.mean(_slow_g))
                            _fast_m = float(np.mean(_fast_g))
                            _cert = (_slow_m >= 0.9 * _fast_m) and (_slow_m >= 0.30)
                            _mga_cert_cache[_ck] = bool(_cert)
                            print(f"[{clf_name} r{ratio}] 上岗证 "
                                  f"{'通过' if _cert else '拒绝'} "
                                  f"(slow={_slow_m:.3f}, fast={_fast_m:.3f})")
                        clf.audit_enable = _mga_cert_cache[_ck]

                    y_pred_list, y_true_list = [], []
                    _adm_n, _adm_ok = 0, 0
                    y_pred_rvfl_list, y_pred_ce_list = [], []
                    _X_diag = []   # 邻域支持率诊断用（最多 2000 样本）
                    _orc = []
                    stream = DataStream(data_stream, label_stream)
                    count = 0
                    online_trace = []

                    # ===== 5-fold CV 选 alpha（仅 DualHead_val 配置） =====
                    if clf_name == 'M4A_top1_DualHead_val':
                        from sklearn.model_selection import StratifiedKFold
                        _skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=round_idx + 42)
                        _alpha_candidates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
                        _alpha_gmeans = {a: [] for a in _alpha_candidates}
                        for _fold_train, _fold_val in _skf.split(data_off, label_off.astype(int)):
                            _tmp_clf = para_clf.get_clf("clf_MPOSRVFL_Base")
                            _tmp_clf.enable_class_mahal = True
                            _tmp_clf.mahal_rho = 0.2
                            _tmp_clf.enable_mahal_feature = True
                            _tmp_clf.update_step = 1.0
                            _tmp_clf.m4_mode = 'top1'
                            _tmp_clf.m4_mu_min = 0.3
                            _tmp_clf.m4_mahal_min = 2.0
                            _tmp_clf.dual_head_enable = True
                            _tmp_clf.dual_head_alpha = 0.2
                            _tmp_clf.fit(data_off[_fold_train], label_off[_fold_train])
                            for _a in _alpha_candidates:
                                _tmp_clf.dual_head_alpha = _a
                                _val_pred = _tmp_clf.predict(data_off[_fold_val])
                                _val_gmean = cal_Gmeans(
                                    label_off[_fold_val].astype(int), _val_pred, num_classes=n_class
                                )
                                _alpha_gmeans[_a].append(_val_gmean)
                        _best_alpha, _best_gmean = None, -1.0
                        for _a in _alpha_candidates:
                            _mean_gmean = float(np.mean(_alpha_gmeans[_a]))
                            if _mean_gmean > _best_gmean:
                                _best_gmean = _mean_gmean
                                _best_alpha = _a
                        clf._cv_selected_alpha = _best_alpha
                        print(f"[Round {round_idx}] CV selected alpha={_best_alpha}, cv_gmean={_best_gmean:.4f}")

                    _t_fit_start = time.time()
                    clf.fit(data_off, label_off)
                    _fit_time_s = time.time() - _t_fit_start


                    if clf_name == 'M4A_top1_DualHead_val':
                        clf.dual_head_alpha = clf._cv_selected_alpha

                    # ===== 决策抖动率：从在线流中固定抽取 200 个探针样本 =====
                    # 探针必须取自流数据（模型未在训练中见过），否则训练集上的预测恒定不动，churn 恒为 0
                    _probe_rng = np.random.RandomState(777)
                    _pi = _probe_rng.choice(len(data_stream), min(200, len(data_stream)), replace=False)
                    _probe_X = data_stream[np.sort(_pi)]
                    _probe_pred0 = None

                    batch_times = []

                    desc_str = f"Ratio {ratio:>2} | Round {round_idx + 1}/{n_round} | {clf_name}"
                    if getattr(clf, 'dasc_enable', False):
                        clf.dasc_skew_r = float(ratio)
                    if getattr(clf, 'dual_head_agree', False):
                        clf.pi_min_override = 1.0 / (ratio + n_class - 1)
                    with tqdm(total=max_samples, desc=desc_str, ncols=100, unit="samples", leave=False) as pbar:
                        while stream.has_more_samples():
                            X, y = stream.next_sample(batchsize)
                            if (os.environ.get('DSH_NEIGHBOR_DIAG', '0') == '1' or os.environ.get('DSH_WITNESS', '0') == '1') and len(_X_diag) < 2000:
                                _X_diag.append(np.asarray(X, dtype=float).copy())
                            count += len(X)

                            y_pred = clf.predict(X)
                            # ===== ARF 在线更新 =====
                            if ENABLE_EXT_BASELINE:
                                for _i in range(len(X)):
                                    _x_dict = {f'f{j}': X[_i, j] for j in range(X.shape[1])}
                                    _p = _arf_model.predict_one(_x_dict)
                                    if _p is not None:
                                        _arf_preds.append(_p)
                                        _arf_trues.append(y[_i])
                                    _arf_model.learn_one(_x_dict, y[_i])
                            pred_rvfl, pred_ce = clf.predict_heads(X)
                            if os.environ.get('DSH_ORACLE','0')=='1' and clf.last_ce_proba is not None:
                                _orc.append((np.asarray(X,float).copy(), clf.last_ce_proba.copy()))
                            y_pred_list.extend(y_pred)
                            y_true_list.extend(y)
                            y_pred_rvfl_list.extend(pred_rvfl)
                            if pred_ce is not None:
                                y_pred_ce_list.extend(pred_ce)

                            t_pf_start = time.time()
                            clf.partial_fit(X)
                            batch_times.append(time.time() - t_pf_start)
                            # ===== GRSA 机制统计：准入数与被准入伪标签的真值一致率（仅评估用）=====
                            _an = int(getattr(clf, 'last_admit_n', 0))
                            if _an > 0:
                                _ai = int(getattr(clf, 'last_admit_idx', -1))
                                _ap = int(getattr(clf, 'last_admit_pseudo', -1))
                                if 0 <= _ai < len(X):
                                    _adm_n += 1
                                    if int(y[_ai]) == _ap:
                                        _adm_ok += 1

                            # ===== 探针评估：当前模型对固定探针的预测 =====
                            _pp_r, _pp_c = clf.predict_heads(_probe_X)
                            _pp_f = clf.predict(_probe_X)
                            if _pp_c is None:
                                _pp_c = np.zeros_like(_pp_r)
                            if _probe_pred0 is None:
                                _probe_pred0 = (_pp_r.copy(), _pp_c.copy(), _pp_f.copy())
                            _churn_r = float((_pp_r != _probe_pred0[0]).mean())
                            _churn_c = float((_pp_c != _probe_pred0[1]).mean())
                            _churn_f = float((_pp_f != _probe_pred0[2]).mean())

                            if len(y_true_list) > 0:
                                _cum_gmean = cal_Gmeans(
                                    np.array(y_true_list), np.array(y_pred_list),
                                    num_classes=n_class
                                )
                            else:
                                _cum_gmean = 0.0
                            _pred_counts = np.bincount(
                                np.array(y_pred_list, dtype=int),
                                minlength=n_class
                            ).tolist() if len(y_pred_list) > 0 else [0] * n_class
                            online_trace.append({
                                'batch': count // batchsize,
                                'cum_gmean': float(_cum_gmean),
                                'cum_acc': float(np.mean(np.array(y_pred_list) == np.array(y_true_list)))
                                if len(y_true_list) > 0 else 0.0,
                                'n_accepted_cum': int(clf.n_accepted_total),
                                'n_accepted_minority_cum': int(clf.n_accepted_minority),
                                'pred_counts': str(_pred_counts),
                                'churn_rvfl': _churn_r,
                                'churn_ce': _churn_c,
                                'churn_fused': _churn_f,
                                'alpha_mean': (
                                    float(clf.last_alpha_mean)
                                    if getattr(clf, 'last_alpha_mean', None) is not None
                                    else float(clf.dual_head_alpha)
                                ) if clf.dual_head_enable else 0.0,
                            })

                            pbar.update(len(X))
                    # ===== 跑离线静态基线 (BRF, SVM) =====
                    # 为了公平，直接用原始数据流测试
                    if ENABLE_EXT_BASELINE:
                        try:
                            _brf = BalancedRandomForestClassifier(n_estimators=100, random_state=round_idx + 42, n_jobs=-1)
                            _brf.fit(data_off, label_off)
                            _brf_preds = _brf.predict(data_stream)
                            _brf_gmean = cal_Gmeans(label_stream.astype(int), _brf_preds, n_class)
                        except Exception:
                            pass

                        _svm = SVC(kernel='rbf', class_weight='balanced', random_state=round_idx + 42)
                        _svm.fit(data_off, label_off)
                        _svm_preds = _svm.predict(data_stream)
                        _svm_gmean = cal_Gmeans(label_stream.astype(int), _svm_preds, n_class)

                    # 计算 ARF G-mean
                    if len(_arf_preds) > 0:
                        # 注意：ARF 第一轮没预测出结果的样本不参与计算
                        _arf_gmean = cal_Gmeans(np.array(_arf_trues), np.array(_arf_preds), n_class)
                    y_true_arr = np.array(y_true_list)
                    y_pred_arr = np.array(y_pred_list)
                    y_rvfl_arr = np.array(y_pred_rvfl_list)
                    y_ce_arr = np.array(y_pred_ce_list) if len(y_pred_ce_list) > 0 else None
                    if os.environ.get('DSH_D2','0')=='1' and y_ce_arr is not None and len(y_ce_arr)==len(y_true_arr):
                        _okr = (y_rvfl_arr==y_true_arr); _okc = (y_ce_arr==y_true_arr); _okf = (y_pred_arr==y_true_arr)
                        A1 = int((_okr & ~_okc & ~_okf).sum()); A2 = int((_okr & ~_okc & _okf).sum())
                        Bx = int((~_okr & _okc & ~_okf).sum()); Cx = int((~_okr & ~_okc & ~_okf).sum())
                        Dx = int((_okr & _okc & ~_okf).sum())
                        _cls = np.bincount(y_true_arr[_okr & ~_okc & ~_okf].astype(int), minlength=int(np.max(y_true_arr)+1))
                        print(f'  [D2] r={ratio} A1={A1} A2={A2} B={Bx} C={Cx} D={Dx} | A1类分布={_cls.tolist()}')
                    if os.environ.get('DSH_CRA','0')=='1' and getattr(clf,'cra_cnt',None) is not None:
                        _cnt = clf.cra_cnt; _tot = max(clf.cra_n, 1)
                        _muo = np.where(_cnt>0, clf.cra_sum_on/np.maximum(_cnt,1), np.nan)
                        _muc = np.where(_cnt>0, clf.cra_sum_off/np.maximum(_cnt,1), np.nan)
                        for _k in range(len(_cnt)):
                            print(f'  [CRA] r={ratio} 类{_k} 入统率={_cnt[_k]/_tot:.4f} n={int(_cnt[_k])} mu_on={_muo[_k]:.2f} mu_off={_muc[_k]:.2f} 差={_muo[_k]-_muc[_k]:.2f}')
                    if os.environ.get('DSH_ENT','0')=='1' and getattr(clf,'last_ent_rvfl',None) is not None and y_ce_arr is not None and len(y_ce_arr)==len(y_true_arr):
                        _er = np.asarray(clf.last_ent_rvfl).ravel(); _ec = np.asarray(clf.last_ent_ce).ravel()
                        _m = min(len(_er), len(_ec), len(y_pred_arr))
                        _er, _ec = _er[:_m], _ec[:_m]
                        _gap = np.abs(_er - _ec)
                        _okr = (y_rvfl_arr[:_m] == y_true_arr[:_m]); _okc = (y_ce_arr[:_m] == y_true_arr[:_m])
                        _okf = (y_pred_arr[:_m] == y_true_arr[:_m])
                        _broke = _okr & _okc & (~_okf); _fixed = (~_okr) & _okc & _okf
                        print(f'  [ENT] r={ratio} 熵差均值={_gap.mean():.3f} 破坏区={_gap[_broke].mean() if _broke.sum()>0 else float("nan"):.3f}(n={int(_broke.sum())}) 修复区={_gap[_fixed].mean() if _fixed.sum()>0 else float("nan"):.3f}(n={int(_fixed.sum())})')
                    if getattr(clf, 'dual_head_agree', False):
                        _ag = getattr(clf, 'last_agree', None)
                        print(f'  [AGR] r={ratio} 一致率={_ag if _ag is None else round(float(_ag),3)} alpha_last={round(float(getattr(clf,"last_agree_alpha", -1)),3)}')
                    if os.environ.get('DSH_ORACLE','0')=='1' and len(_orc)>0 and y_ce_arr is not None:
                        try:
                            from sklearn.metrics import roc_auc_score
                            _Xs = np.vstack([o[0] for o in _orc])
                            _Pc = np.vstack([o[1] for o in _orc])
                            _n = len(_Pc)
                            _yk = np.asarray(y_true_arr[: _n]).astype(int)
                            _ck = (_Pc.argmax(1) == _yk).astype(int)
                            _srt = np.sort(_Pc, axis=1)
                            _Xo = np.asarray(data_off, float); _mu, _sd = _Xo.mean(0), _Xo.std(0)+1e-8
                            _D = ((_Xs[:,None,:]-_Xo[None,:,:])**2).sum(-1).min(1)
                            _K = _Pc.shape[1]
                            _mq = _Pc.mean(axis=0)
                            _pr = np.bincount(_yk, minlength=_K).astype(float) / max(len(_yk), 1)
                            for _cc in (range(_K) if round_idx == 0 else []):
                                _rr = _mq[_cc] / (_pr[_cc] + 1e-9)
                                print(f'  [QE] r={ratio} 类{_cc} 软质量={_mq[_cc]:.4f} 先验={_pr[_cc]:.4f} 比={_rr:.2f}')
                        except Exception as _e:
                            pass
                    if os.environ.get('DSH_WITNESS', '0') == '1' and len(_X_diag) > 0 and y_ce_arr is not None and getattr(clf, 'wit_ref', None) is not None:
                        try:
                            _Xe = clf.normalscaler.transform(np.vstack(_X_diag))
                            _W = clf._witness(_Xe)
                            _n = len(_W)
                            _pc = np.asarray(y_ce_arr[: _n]).astype(int)
                            _ok = (_pc == np.asarray(y_true_arr[: _n]).astype(int))
                            for _c in range(_W.shape[1]):
                                _a = _W[_ok, _c].mean(); _b = _W[~_ok, _c].mean()
                                print(f'  [WIT] r={ratio} 类{_c}: w(CE对)={_a:+.3f} w(CE错)={_b:+.3f} 差={_a-_b:+.3f}')
                        except Exception as _e:
                            import traceback; traceback.print_exc()
                    if os.environ.get('DSH_NEIGHBOR_DIAG', '0') == '1' and len(_X_diag) > 0 and y_ce_arr is not None:
                        try:
                            from sklearn.neighbors import NearestNeighbors
                            _Xo = np.asarray(data_off, dtype=float)
                            _yo = np.asarray(label_off).ravel().astype(int)
                            _mu, _sd = _Xo.mean(0), _Xo.std(0) + 1e-8
                            _Zo = (_Xo - _mu) / _sd
                            _Zs = (np.vstack(_X_diag) - _mu) / _sd
                            _pc = y_ce_arr[:len(_Zs)].astype(int)
                            _K = int(getattr(clf, 'n_classes', 5))
                            _prior = np.bincount(_yo, minlength=_K).astype(float) / len(_yo)
                            _nn = NearestNeighbors(n_neighbors=10).fit(_Zo)
                            _, _ii = _nn.kneighbors(_Zs, n_neighbors=10)
                            _obs = (_yo[_ii] == _pc[:, None]).mean(axis=1)
                            _supp = _obs / (_obs + _prior[_pc] + 1e-8)
                            _ok = (_pc == y_true_arr[:len(_Zs)].astype(int))
                            if _ok.sum() > 0 and (~_ok).sum() > 0:
                                print(f'  [NBD-N] r={ratio} CE对 n={int(_ok.sum())} 支持率={_supp[_ok].mean():.3f}±{_supp[_ok].std():.3f} | '
                                      f'CE错 n={int((~_ok).sum())} 支持率={_supp[~_ok].mean():.3f}±{_supp[~_ok].std():.3f} | '
                                      f'低于0.5: 对={float((_supp[_ok]<0.5).mean()):.3f} 错={float((_supp[~_ok]<0.5).mean()):.3f}')
                        except Exception as _e:
                            print('  [NBD] skip:', _e)

                    if y_ce_arr is not None and len(y_ce_arr) == len(y_true_arr):
                        both_correct = int(np.sum((y_rvfl_arr == y_true_arr) & (y_ce_arr == y_true_arr)))
                        only_rvfl = int(np.sum((y_rvfl_arr == y_true_arr) & (y_ce_arr != y_true_arr)))
                        only_ce = int(np.sum((y_rvfl_arr != y_true_arr) & (y_ce_arr == y_true_arr)))
                        both_wrong = int(np.sum((y_rvfl_arr != y_true_arr) & (y_ce_arr != y_true_arr)))
                        fusion_fixed = int(np.sum(
                            (y_pred_arr == y_true_arr) &
                            ((y_rvfl_arr != y_true_arr) | (y_ce_arr != y_true_arr))
                        ))
                        fusion_broke = int(np.sum(
                            (y_pred_arr != y_true_arr) &
                            (y_rvfl_arr == y_true_arr) &
                            (y_ce_arr == y_true_arr)
                        ))
                    else:
                        both_correct = only_rvfl = only_ce = both_wrong = fusion_fixed = fusion_broke = -1

                    cm = confusion_matrix(
                        y_true_list, y_pred_list, labels=np.arange(n_class)
                    )
                    n_normal_true = cm[0, :].sum()
                    n_fault_true = cm[1:, :].sum()
                    E_N2F = float(cm[0, 1:].sum() / max(n_normal_true, 1))
                    E_F2N = float(cm[1:, 0].sum() / max(n_fault_true, 1))
                    E_F2F = float(
                        (cm[1:, 1:].sum() - np.trace(cm[1:, 1:])) / max(n_fault_true, 1)
                    )

                    diag = {
                        'ratio': ratio,
                        'clf': clf_name,
                        'round': round_idx,
                        'n_accepted_total': int(clf.n_accepted_total),
                        'n_accepted_minority': int(clf.n_accepted_minority),
                        'smw_fail_count': int(clf._smw_fail_count),
                        'n_batches': len(batch_times),
                        'avg_batch_time_ms': float(np.mean(batch_times) * 1000) if batch_times else 0.0,
                        'E_N2F': E_N2F,
                        'E_F2N': E_F2N,
                        'E_F2F': E_F2F,
                        'both_correct': both_correct,
                        'only_rvfl_correct': only_rvfl,
                        'only_ce_correct': only_ce,
                        'both_wrong': both_wrong,
                        'fusion_fixed': fusion_fixed,
                        'fusion_broke': fusion_broke,
                        'offline_fit_time_s': float(_fit_time_s),
                        'selected_alpha': float(clf.dual_head_alpha),
                        'admit_n': int(_adm_n),
                        'admit_pseudo_acc': float(_adm_ok / _adm_n) if _adm_n > 0 else -1.0,
                        'mahal_rho': float(getattr(clf, 'mahal_rho', -1.0)),
                        'mahal_cond_raw_max': float(getattr(clf, 'mahal_cond_raw_max', -1.0)),
                        'mahal_cond_max': float(getattr(clf, 'mahal_cond_max', -1.0)),
                        'mahal_n_min': int(getattr(clf, 'mahal_n_min', -1)),
                        'mahal_active': int(bool(getattr(clf, 'mahal_active', False))),
                        'BRF_gmean': _brf_gmean,
                        'SVM_gmean': _svm_gmean,
                        'ARF_gmean': _arf_gmean
                        if clf.dual_head_enable else -1.0,
                        'is_cv_selected': 1 if clf_name == 'M4A_top1_DualHead_val' else 0,
                        'churn_fused_final': float(online_trace[-1]['churn_fused']) if online_trace else -1.0,
                        'churn_rvfl_final': float(online_trace[-1]['churn_rvfl']) if online_trace else -1.0,
                        'churn_fused_mean': float(np.mean([t['churn_fused'] for t in online_trace]))
                        if online_trace else -1.0,
                    }
                    if 'diagnostics_all' not in locals():
                        diagnostics_all = []
                    diagnostics_all.append(diag)

                    gmeans_list[ratio_index][n_clf][round_idx] = cal_Gmeans(
                        y_true_list, y_pred_list, num_classes=n_class)
                    acc_list[ratio_index][n_clf][round_idx] = accuracy_score(y_true_list, y_pred_list)
                    f1_list[ratio_index][n_clf][round_idx] = f1_score(
                        y_true_list, y_pred_list, average='macro', zero_division=0)
                    recalls = recall_score(y_true_list, y_pred_list, average=None,
                                           labels=np.arange(n_class), zero_division=0)
                    recall_list[ratio_index][n_clf][round_idx] = np.mean(recalls[1:]) if len(recalls) > 1 else 0.0

                    _metrics_rows.append({
                        'dataset': DATASET_NAME, 'ratio': ratio, 'config': clf_name,
                        'round': round_idx,
                        'gmean': float(gmeans_list[ratio_index][n_clf][round_idx]),
                        'acc': float(acc_list[ratio_index][n_clf][round_idx]),
                        'macro_f1': float(f1_list[ratio_index][n_clf][round_idx]),
                        'min_recall': float(recall_list[ratio_index][n_clf][round_idx]),
                        'n_accepted_total': int(clf.n_accepted_total),
                        'selected_alpha': float(clf.dual_head_alpha)
                        if clf.dual_head_enable else -1.0,
                        'dual_head_adaptive': int(getattr(clf, 'dual_head_adaptive', False)),
                        'audit_enable': int(clf.audit_enable),
                        'audit_suspended': int(clf.audit_stat['suspended']),
                        'audit_agree_rate': float(getattr(clf, 'last_audit_agree', -1.0)),
                    })
                    y_pred_all.extend(y_pred_list)
                    y_true_all.extend(y_true_list)

                    safe_clf_name = clf_name.replace('/', '_')
                    _cm_round = confusion_matrix(y_true_list, y_pred_list)
                    _cm_acc = _cm_round.copy() if _cm_acc is None else _cm_acc + _cm_round
                    cm_df = pd.DataFrame(_cm_round)
                    cm_df.to_csv(
                        f'{directory_path}ConfusionMatrix_{safe_clf_name}_ratio({ratio}).csv', index=False)
                    if len(online_trace) > 0:
                        pd.DataFrame(online_trace).to_csv(
                            f'{directory_path}OnlineTrace_{safe_clf_name}_ratio({ratio})_round({round_idx}).csv',
                            index=False
                        )

                if _cm_acc is not None:
                    _safe = clf_name.replace('/', '_')
                    _il = getattr(clf, 'inject_log', None)
                    if _il:
                        _inject_logs.setdefault(clf_name, []).extend(_il)
                        clf.inject_log = []
                    pd.DataFrame(_cm_acc).to_csv(
                        f'{directory_path}ConfusionMatrix_{_safe}_ratio({ratio})_sum30.csv',
                        index=False)

                t2 = time.time()
                print("\n[Ratio %s] %s" % (ratio, clf_name))
                print("  Acc:  %.3f ± %.3f" % (np.mean(acc_list[ratio_index][n_clf]),
                                               np.std(acc_list[ratio_index][n_clf])))
                print("  G-mean: %.3f ± %.3f" % (np.mean(gmeans_list[ratio_index][n_clf]),
                                                 np.std(gmeans_list[ratio_index][n_clf])))
                print("  MacroF1: %.3f ± %.3f" % (np.mean(f1_list[ratio_index][n_clf]),
                                                  np.std(f1_list[ratio_index][n_clf])))
                print("  MinRecall: %.3f ± %.3f" % (np.mean(recall_list[ratio_index][n_clf]),
                                                    np.std(recall_list[ratio_index][n_clf])))
                print("  Time: %.4f s" % ((t2 - t1) / n_round))

        print('\n----------------- Show Final Results --------------------')

        def save_csv(file_path, header, data):
            with open(file_path, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(data)

        save_csv(directory_path + 'Gmean_average.csv', clf_name_list, np.mean(np.array(gmeans_list), axis=2))
        save_csv(directory_path + 'Gmean_std.csv', clf_name_list, np.std(np.array(gmeans_list), axis=2))
        save_csv(directory_path + 'Accuracy_average.csv', clf_name_list, np.mean(np.array(acc_list), axis=2))
        save_csv(directory_path + 'MacroF1_average.csv', clf_name_list, np.mean(np.array(f1_list), axis=2))
        save_csv(directory_path + 'MinorityRecall_average.csv', clf_name_list, np.mean(np.array(recall_list), axis=2))

        if 'diagnostics_all' in locals() and len(diagnostics_all) > 0:
            pd.DataFrame(diagnostics_all).to_csv(directory_path + 'diagnostics_all.csv', index=False)
            print(f"[OK] diagnostics_all.csv: {directory_path}diagnostics_all.csv "
                  f"({len(diagnostics_all)} rows)")

        if _metrics_rows:
            pd.DataFrame(_metrics_rows).to_csv(directory_path + 'metrics.csv', index=False)
            print(f"[OK] metrics.csv: {directory_path}metrics.csv ({len(_metrics_rows)} rows)")

        try:
            _inj_rows = []
            for _c, _il in _inject_logs.items():
                for _e in _il:
                    _row = dict(_e)
                    _row['clf'] = _c
                    _inj_rows.append(_row)
            if _inj_rows:
                pd.DataFrame(_inj_rows).to_csv(directory_path + 'inject_log.csv', index=False)
                print(f"[OK] inject_log.csv: {directory_path}inject_log.csv ({len(_inj_rows)} rows)")
        except Exception as _e:
            print("[warn] inject_log 写盘失败:", _e)

        for r_idx in range(n_round):
            save_csv(round_path + f'Gmean_round_{r_idx}.csv', clf_name_list, np.array(gmeans_list)[:, :, r_idx])
