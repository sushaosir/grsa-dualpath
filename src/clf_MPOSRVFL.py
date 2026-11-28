from __future__ import division
from sklearn import preprocessing
from numpy import *
from scipy.spatial.distance import cdist
import numpy as np


class scaler:
    def __init__(self):
        self._mean = 0
        self._std = 0

    def fit_transform(self, traindata):
        self._mean = traindata.mean(axis=0)
        self._std = traindata.std(axis=0)
        self._std[self._std < 1e-8] = 1.0
        return (traindata - self._mean) / self._std

    def transform(self, testdata):
        return (testdata - self._mean) / self._std


class node_generator:
    def __init__(self):
        self.Wlist = []
        self.blist = []
        self.nonlinear = 0

    def sigmoid(self, data):
        return 1.0 / (1 + np.exp(-data))

    def generator(self, shape, times):
        for i in range(times):
            W = 2 * random.random(size=shape) - 1
            b = 2 * random.random(size=(1, shape[1])) - 1
            yield (W, b)

    def generator_nodes(self, data, times, batchsize, nonlinear):
        self.Wlist = [elem[0] for elem in self.generator((data.shape[1], batchsize), times)]
        self.blist = [elem[1] for elem in self.generator((data.shape[1], batchsize), times)]

        if callable(nonlinear):
            self.nonlinear = nonlinear
        elif isinstance(nonlinear, str):
            self.nonlinear = self.sigmoid
        else:
            self.nonlinear = self.sigmoid

        nodes = self.nonlinear(data.dot(self.Wlist[0]) + self.blist[0])
        for i in range(1, len(self.Wlist)):
            nodes = np.column_stack((nodes, self.nonlinear(data.dot(self.Wlist[i]) + self.blist[i])))
        return nodes

    def transform(self, testdata):
        testnodes = self.nonlinear(testdata.dot(self.Wlist[0]) + self.blist[0])
        for i in range(1, len(self.Wlist)):
            testnodes = np.column_stack((testnodes, self.nonlinear(testdata.dot(self.Wlist[i]) + self.blist[i])))
        return testnodes


class MPOS_RVFL:
    def __init__(self, Ne, N2, enhence_function, reg, gamma, n_anchor, sigma):
        self._Ne = Ne
        self._N2 = N2
        self._reg = reg
        self._gamma = gamma
        self.anchor = n_anchor
        self._sigma = sigma
        self._enhence_function = enhence_function

        # 基础组件
        self.Xf = []
        self.Af = []
        self.Tf = []
        self.normalscaler = scaler()
        self.onehotencoder = preprocessing.OneHotEncoder(sparse_output=False)
        self.enhence_generator = node_generator()

        # 类别权重
        self.c_weight = []
        self.p_global = []

        # 硬阈值（仅 Base 分支使用，但保留字段兼容）
        self.thresh_major = 0.80
        self.thresh_minor = 0.65
        self.update_step = 1.0

        # ============ ClassMahal ============
        self.enable_class_mahal = False
        self.mahal_rho = 0.2
        self.enable_mahal_feature = True
        self.class_means = None
        self.class_covs_inv = None
        self.mahal_cond_threshold = 1e8
        self.mahal_active = False
        self._n_mahal_in_A = 0          # 本次 transform 拼进 A 的马氏距离列数

        # ============ M4A ============
        self.n_classes = None
        self.m4_mode = None
        self.m4_mu_min = 0.3
        self.m4_mahal_min = 0.0

        # ============ 记忆审计（MGA，第二创新点）============
        self.audit_enable = False            # 是否启用慢头写入审计
        self.audit_stat = {'window': [], 'suspended': False}
        self.audit_window = 100              # 熔断观测窗口（批次数）
        self.audit_min_admit_rate = 0.05     # 窗口内接纳率低于此值 → 暂停审计
        self.ce_input = 'A'                  # 'A' = 增强特征；'X' = 仅缩放原始特征
        self.last_audit_agree = -1.0

        # ============ 诊断字段 ============
        self.last_C_diag = None
        self.last_pseudo_label = None
        self.last_T_final = None
        self.last_T_at = None
        self.last_mu = None
        self.last_accepted_mask = None
        self.n_accepted_total = 0
        self.n_accepted_minority = 0
        self._smw_fail_count = 0

        # ============ DualHead ============
        self.dual_head_enable = False
        self.dual_head_alpha = 0.5
        self.dual_head_geo_arb = False   # 分歧时以几何距离仲裁
        self.dual_head_classwise = False   # 类别条件化融合
        self.dual_head_alpha_class = None
        self.dual_head_classwise_auto = False
        self.dual_head_classwise_soft = False
        self.alpha_min = 0.05
        self.alpha_max = 0.40
        self.dual_head_cond = False
        self.cond_alpha = 0.2
        self.cond_lam1 = 10.0
        self.cond_lam2 = 10.0
        self.cond_tau_c = 0.0
        self.cond_tau_r = 0.0
        self.cond_classes = None
        self.cond_zscore = False
        self.dual_head_alpha_vec = None   # 每类融合系数，优先于标量 alpha
        self.ce_prior_tau = 0.0
        self.dual_head_logpool = False   # 乘性(log-linear)融合
        self.ce_weight_q = None          # 类权重指数 q（None=原行为）
        self.ce_C = 1.0                  # 慢头正则强度（越小收缩越强）
        self.wit_enable = False
        self.wit_ref = None
        self.precheck = False
        self.ema_n = 0
        self.ema_var = None
        self.ema_mu = None
        self.ce_ema_mom = 0.99
        self.agree_ema = None
        self.pi_min_override = None
        self.rvfl_beta = 1.0      # 在线头代价敏感指数（1.0=现状）
        self.rvfl_wmax = 1e9      # 权重上限，防止极端档放大稀有类梯度
        self.pi_train = None
        self.dasc_tau_scale = True   # tau_off 随偏斜严重度缩放
        self.dasc_skew_r = None      # 名义不平衡比（工况元数据）
        self.pi_hat_off = None
        self.pi_hat_on = None
        self.dasc_lambda = 0.05
        self.dasc_tau_off = 0.3
        self.dasc_tau_on = 0.1
        self.dasc_enable = False
        self.pi_gamma = 1.0
        self.pi_ref = 0.0714
        self.agree_alpha_min = 0.05
        self.agree_hi = 0.90
        self.agree_lo = 0.50
        self.agree_mom = 0.99
        self.dual_head_agree = False
        self.ce_ema = False
        self.last_ce_proba = None
        self.last_ent_rvfl = None
        self.last_ent_ce = None
        self.cra_n = 0
        self.cra_sum_off = None
        self.cra_sum_on = None
        self.cra_cnt = None
        self.cra_diag = False
        self.last_rvfl_proba = None
        self.dual_head_supp_gate = False   # 邻域标签支持率门控
        self.supp_tau = 0.5
        self.supp_k = 10
        self.ref_X = None
        self.ref_y = None
        self.dual_head_flip_gate = False
        self.gate_margin = 0.25
        self.gate_abs_mode = True
        self.gate_tau_r = 0.60
        self.gate_tau_c = 0.80
        self.last_flip_n = 0
        self.alpha_class_cv_votes = None
        self.last_geo_arb_n = 0
        self.dual_head_mode = 'prob'      # 'prob' / 'vote'
        self.ce_use_balanced = True
        self.ce_prior_inject = False     # True: 输出端注入离线先验（反均衡化）
        self.ce_prior = None             # 离线类先验 p_off(y)
        self.ce_prior_override = None    # 诊断用：强制覆盖先验（失配实验）
        self.ce_lr = None
        self.ce_head_type = 'lr'  # 'lr' / 'lda' / 'svm' / 'rf'

        # ============ 自适应可靠性权重 ============
        self.dual_head_adaptive = False
        self.dual_head_beta = 0.5
        self.last_alpha_mean = None

        # ============ CE Online (对照用) ============
        self.ce_output_enable = False
        self.ce_online_update = False
        self.ce_online_constrained = False
        self.ce_online_lr = None
        self.ce_class_weights = None


    def cal_S(self, X, K):
        distance_matrix = cdist(X, K, metric='euclidean')
        s_matrix = np.exp(- (distance_matrix ** 2) / (2 * self._sigma ** 2))
        row_sums = s_matrix.sum(axis=1) + 1e-10
        return s_matrix / row_sums[:, np.newaxis]

    def softmax_norm(self, array):
        array_shifted = array - np.max(array, axis=1, keepdims=True)
        exp_array = np.exp(array_shifted)
        sum_exp_array = np.sum(exp_array, axis=1, keepdims=True)
        return exp_array / (sum_exp_array + 1e-10)

    def _norm_entropy(self, P):
        """逐行归一化预测熵：0=完全确定，1=均匀分布"""
        P = np.clip(np.asarray(P, dtype=float), 1e-12, 1.0)
        K = P.shape[1]
        if K <= 1:
            return np.zeros(P.shape[0])
        return -(P * np.log(P)).sum(axis=1) / np.log(K)

    def decode(self, Y_onehot):
        Y = []
        for i in range(Y_onehot.shape[0]):
            lis = np.ravel(Y_onehot[i, :]).tolist()
            Y.append(lis.index(max(lis)))
        return np.array(Y)

    def _compute_mahal_features(self, data):
        C = len(self.class_means)
        n = len(data)
        feats = np.zeros((n, C))
        for c in range(C):
            mu = self.class_means[c]
            Sinv = self.class_covs_inv[c]
            diff = data - mu
            d2 = np.sum((diff @ Sinv) * diff, axis=1)
            feats[:, c] = np.sqrt(np.maximum(d2, 1e-10))
        return feats

    def transform(self, data):
        enhencedata = self.enhence_generator.transform(data)
        self._n_mahal_in_A = 0
        if (self.mahal_active
                and self.class_means is not None
                and self.enable_mahal_feature):
            mahal_feats = self._compute_mahal_features(data)
            enhencedata = np.column_stack((enhencedata, mahal_feats))
            self._n_mahal_in_A = mahal_feats.shape[1]
        return np.column_stack((enhencedata, data))

    def cal_weight_old(self):
        if self.n_classes is None or len(self.p_global) == 0:
            self.c_weight = np.ones(np.maximum(1, int(self.n_classes or 1)))
            return
        counts = np.bincount(
            np.asarray(self.p_global, dtype=int),
            minlength=self.n_classes
        ).astype(float)
        counts[counts == 0] = 1.0
        _w = (np.max(counts) / (counts + 1e-10)) ** float(getattr(self, 'rvfl_beta', 1.0))
        self.c_weight = np.clip(_w, 1.0, float(getattr(self, 'rvfl_wmax', 1e9)))

    def _smw_update(self, G_inv, Omega, A_at, C_at, T_at, S_at, eta):
        U_ts = eta * A_at.T.dot(C_at)
        V_ts = A_at
        diff = A_at - S_at.dot(self.Af)
        U_tu = eta * self._gamma * diff.T
        V_tu = diff

        M1 = np.eye(V_ts.shape[0]) + V_ts.dot(G_inv).dot(U_ts)
        Psi_inv = G_inv - (G_inv.dot(U_ts)).dot(np.linalg.pinv(M1)).dot(V_ts).dot(G_inv)
        M2 = np.eye(V_tu.shape[0]) + V_tu.dot(Psi_inv).dot(U_tu)
        new_G_inv = Psi_inv - (Psi_inv.dot(U_tu)).dot(np.linalg.pinv(M2)).dot(V_tu).dot(Psi_inv)
        new_Omega = Omega + eta * A_at.T.dot(C_at).dot(T_at)

        if np.isfinite(new_G_inv).all() and np.isfinite(new_Omega).all():
            new_G_inv = (new_G_inv + new_G_inv.T) / 2.0
            return new_G_inv, new_Omega
        self._smw_fail_count += 1
        return None, None

    def _build_ce_head(self):
        """构建慢头。默认线性逻辑回归；ce_head_type 可换成 LDA / RBF-SVM / 随机森林，
        用于检验“低容量 + 冻结”这一设计选择是否必要，而非在证明某个分类器最优。"""
        if getattr(self, 'ce_weight_q', None) is not None and getattr(self, 'ref_y', None) is not None:
            _cnt = np.bincount(np.asarray(self.ref_y).ravel().astype(int),
                               minlength=int(self.n_classes)).astype(float)
            _cnt[_cnt <= 0] = 1.0
            _cw = {c: float((_cnt.max() / _cnt[c]) ** float(self.ce_weight_q))
                   for c in range(len(_cnt))}
        elif self.ce_use_balanced:
            _cw = 'balanced'
        else:
            _cw = None
        _t = getattr(self, 'ce_head_type', 'lr')

        if _t == 'lda':                      # 类条件高斯，与马氏特征理论上同源
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            return LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')

        if _t == 'svm':                      # 高容量、间隔型
            from sklearn.svm import SVC
            return SVC(kernel='rbf', C=10.0, gamma='scale', class_weight=_cw,
                       probability=True, random_state=0)

        if _t == 'rf':                       # 高容量、非参数
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(n_estimators=200, class_weight=_cw,
                                          random_state=0, n_jobs=-1)

        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000, C=float(getattr(self, 'ce_C', 1.0)), class_weight=_cw)

    def fit(self, X, Y):
        X_enc = self.normalscaler.fit_transform(X)
        self.ref_X = np.asarray(X_enc, dtype=float).copy()
        self.ref_y = np.asarray(Y).ravel().astype(int).copy()
        _c = np.bincount(self.ref_y, minlength=int(np.max(self.ref_y)+1)).astype(float)
        self.pi_train = _c / float(np.maximum(_c.sum(), 1.0))
        Y_enc = self.onehotencoder.fit_transform(Y.reshape(-1, 1))
        self.enhence_generator.generator_nodes(X_enc, self._Ne, self._N2, self._enhence_function)

        # ============ ClassMahal ============
        if self.enable_class_mahal:
            Y_int_m = Y.astype(int)
            classes_m = np.unique(Y_int_m)
            d_feat = X_enc.shape[1]
            Sigma_global = np.cov(X_enc.T) + 1e-6 * np.eye(d_feat)
            means_list = []
            covs_inv_list = []
            diag_info = []
            _cond_raw_list = []
            _cond_s_list = []
            for c in classes_m:
                Xc = X_enc[Y_int_m == c]
                mu_c = Xc.mean(axis=0)
                if len(Xc) < 2:
                    Sigma_c = Sigma_global
                else:
                    Sigma_c = np.cov(Xc.T) + 1e-6 * np.eye(d_feat)
                Sigma_tilde = (1 - self.mahal_rho) * Sigma_c + self.mahal_rho * Sigma_global
                Sigma_tilde_inv = np.linalg.pinv(Sigma_tilde)
                means_list.append(mu_c)
                covs_inv_list.append(Sigma_tilde_inv)
                eigvals = np.linalg.eigvalsh(Sigma_c)
                cond = float(eigvals.max() / (eigvals.min() + 1e-8))
                _ev2 = np.linalg.eigvalsh(Sigma_tilde)
                _cond_s = float(_ev2.max() / (_ev2.min() + 1e-8))
                _cond_raw_list.append(cond)
                _cond_s_list.append(_cond_s)
                diag_info.append({'class': int(c), 'n': len(Xc), 'cond': cond, 'cond_shrunk': _cond_s})
            self.class_means = means_list
            self.class_covs_inv = covs_inv_list

            self.mahal_diag = diag_info
            self.mahal_cond_raw_max = float(np.max(_cond_raw_list)) if _cond_raw_list else -1.0
            self.mahal_cond_max = float(np.max(_cond_s_list)) if _cond_s_list else -1.0
            self.mahal_n_min = int(min([d['n'] for d in diag_info])) if diag_info else -1
            max_cond = self.mahal_cond_max
            self.mahal_active = (max_cond <= self.mahal_cond_threshold)

        self.A = self.transform(X_enc)

        # ============ 锚点选择 ============
        Y_types, count_types = np.unique(Y, return_counts=True)
        count_min = np.min(count_types)
        if count_min >= int(self.anchor / len(Y_types)):
            select_index = []
            for p in Y_types:
                select_index.extend(
                    np.random.choice(np.where(Y == p)[0], int(self.anchor / len(Y_types)), replace=False))
        else:
            select_index = []
            for p in Y_types:
                if p != 0:
                    select_index.extend(np.random.choice(np.where(Y == p)[0], count_min, replace=False))
            remain_num = self.anchor - len(select_index)
            select_index.extend(np.random.choice(np.where(Y == 0)[0], remain_num, replace=False))

        self.Tf = Y_enc[select_index]
        self.Af = self.A[select_index]
        self.Xf = X[select_index]

        r, w = self.A.T.dot(self.A).shape
        self.S = self.cal_S(X, self.Xf)
        self.C = np.eye(X.shape[0])

        # ============ 离线初始化 ============
        n_classes = int(np.max(Y)) + 1
        self.n_classes = n_classes
        _cnt = np.bincount(Y.astype(int), minlength=n_classes).astype(float)
        _cnt[_cnt == 0] = 1.0
        self.ce_prior = _cnt / _cnt.sum()
        if getattr(self, 'ce_prior_override', None) is not None:
            self.ce_prior = np.asarray(self.ce_prior_override, dtype=float)
        counts = np.bincount(Y.astype(int), minlength=n_classes)
        self.p_global = Y.tolist()
        _w = (np.max(counts) / (counts + 1e-10)) ** float(getattr(self, 'rvfl_beta', 1.0))
        self.c_weight = np.clip(_w, 1.0, float(getattr(self, 'rvfl_wmax', 1e9)))

        for t in range(len(self.C)):
            self.C[t][t] = self.c_weight[int(Y[t])]

        self.G = self.A.T.dot(self.C).dot(self.A) + self._reg * np.eye(r) + self._gamma * (
                self.A - self.S.dot(self.Af)).T.dot(self.A - self.S.dot(self.Af))
        self.Omega = self.A.T.dot(self.C).dot(Y_enc)

        self.G_inv = np.linalg.pinv(self.G)
        self.G_inv = (self.G_inv + self.G_inv.T) / 2.0
        self.W = self.G_inv.dot(self.Omega)

        # ============ 经典原版 DualHead / CE 头初始化 ============
        if (self.dual_head_enable or self.ce_output_enable
                or self.audit_enable):
            # 慢头输入：默认全量增强特征 A；ce_input='X' 时仅用缩放后的原始特征（诊断用）
            X_train_head = self._ce_feat(self.A, X_enc)

            if self.ce_head_type == 'anchor':
                # 锚点 Parzen 记忆头：零训练，直接用 fit 阶段选好的 Xf / Tf
                self.ce_lr = None

            else:
                self.ce_lr = self._build_ce_head()
                self.ce_lr.fit(X_train_head, Y.astype(int))

            if self.ce_online_update:
                from sklearn.linear_model import SGDClassifier
                from sklearn.utils.class_weight import compute_class_weight
                _classes = np.arange(self.n_classes)
                _cw_arr = compute_class_weight(
                    class_weight='balanced', classes=_classes, y=Y.astype(int)
                )
                self.ce_class_weights = np.ones(self.n_classes)
                for _k, _c in enumerate(_classes):
                    self.ce_class_weights[_c] = _cw_arr[_k]
                self.ce_online_lr = SGDClassifier(
                    loss='log_loss', learning_rate='constant',
                    eta0=0.01, random_state=42
                )
                if self.ce_online_constrained:
                    _sw_init = np.ones(len(Y))
                else:
                    _sw_init = self.ce_class_weights[Y.astype(int)]

                self.ce_online_lr.partial_fit(
                    X_train_head, Y.astype(int),
                    classes=_classes, sample_weight=_sw_init
                )

        self.n_accepted_total = 0
        self.n_accepted_minority = 0

        if getattr(self, 'precheck', False):
            self._precheck_witness(Y)

        if getattr(self, 'wit_enable', False):
            try:
                self._witness_fit(self.ref_X, self.ref_y)
            except Exception as _e:
                print('[WIT] fit skip:', _e)

        if getattr(self, 'dual_head_classwise_auto', False):
            if getattr(self, 'dual_head_classwise_soft', False):
                self.dual_head_alpha_class = self._select_alpha_class_soft(Y)
            else:
                self.dual_head_alpha_class = self._select_alpha_class_by_cv(Y)
            self.dual_head_classwise = True
    def _anchor_proba(self, raw_X):
        """锚点 Parzen 记忆头：以高斯核相似度对锚点标签做加权投票，零训练零超参。

        S = cal_S(raw_X, Xf) 为行归一化的核相似度，Tf 为锚点 one-hot 标签，
        因此 S·Tf 已是合法的类后验（行和为 1）。
        """
        if self.Xf is None or len(self.Xf) == 0:
            raise RuntimeError("锚点尚未初始化：请确认 fit 已执行")
        S = self.cal_S(raw_X, self.Xf)
        P = np.asarray(S).dot(np.asarray(self.Tf))
        P = np.clip(P, 1e-12, None)
        return P / P.sum(axis=1, keepdims=True)

    def _has_slow_head(self):
        return (self.ce_lr is not None) or (getattr(self, 'ce_head_type', 'lr') == 'anchor')

    def _ema_adj(self, X):
        """流端 EMA 统计量对齐：用流上滚动均值/方差重新标准化 CE 输入。"""
        if not getattr(self, 'ce_ema', False):
            return X
        X = np.asarray(X, dtype=float)
        bm, bv = X.mean(0), X.var(0)
        if self.ema_mu is None:
            self.ema_mu = np.zeros_like(bm); self.ema_var = np.ones_like(bv); self.ema_n = 1
            return X
        m = float(self.ce_ema_mom)
        self.ema_mu = m * self.ema_mu + (1.0 - m) * bm
        self.ema_var = m * self.ema_var + (1.0 - m) * bv
        self.ema_n += 1
        if self.ema_n < 10:
            return X
        return (X - self.ema_mu) / np.sqrt(self.ema_var + 1e-6)

    def _ce_feat(self, A, X_enc):
        """按 ce_input 组装慢头输入；raw 尾块统一经过流端 EMA 对齐。"""
        _X = self._ema_adj(X_enc)
        if self.ce_input == 'X':
            return _X
        _K = int(self.n_classes)
        _nr = int(X_enc.shape[1])
        _ne = int(A.shape[1]) - _K - _nr
        _head = A[:, :_ne] if self.ce_input == 'A_nomahal' else A[:, :_ne + _K]
        return np.hstack([_head, _X])
        _K = int(self.n_classes)
        _nr = int(X_enc.shape[1])
        _ne = int(A.shape[1]) - _K - _nr
        return np.hstack([A[:, :_ne], A[:, _ne + _K:]])

    def _slow_proba(self, raw_X, A_X):
        _p = self._slow_proba_raw(raw_X, A_X)
        self.last_ce_proba = np.asarray(_p, dtype=float)
        return _p

    def _slow_proba_raw(self, raw_X, A_X):
        """统一取慢头后验：anchor 走核投票，其余走 sklearn 模型。

        ce_prior_inject=True 时做输出端先验注入：p_nat ∝ p_eq · p_off(y)。
        决策先验由“均衡/均匀”恢复为部署先验，无需重训、无需估计混淆矩阵。
        """
        if getattr(self, 'ce_head_type', 'lr') == 'anchor':
            P = self._anchor_proba(raw_X)
        else:
            P = np.clip(self.ce_lr.predict_proba(A_X), 1e-12, 1.0)

        if getattr(self, 'ce_prior_inject', False) and self.ce_prior is not None:
            P = P * np.asarray(self.ce_prior).reshape(1, -1)
            P = P / (P.sum(axis=1, keepdims=True) + 1e-12)
        return P

    def _update_audit_stat(self, admitted):
        """审计熔断：窗口内接纳率跌破下限 → 暂停审计，退化为纯置信度 top1。

        防止“审计员否决一切”导致在线头静默停止更新。
        """
        st = self.audit_stat
        st['window'].append(int(admitted))
        if len(st['window']) > self.audit_window:
            st['window'].pop(0)
        if (not st['suspended']) and len(st['window']) == self.audit_window:
            rate = sum(st['window']) / float(self.audit_window)
            if rate < self.audit_min_admit_rate:
                st['suspended'] = True



    def _select_alpha_class_by_cv(self, Y, n_folds=5, alpha_pos=0.2):
        """离线分层交叉验证：CE 头相对 RVFL 头在每类上的 F1 增益为正，则给该类的融合权重。"""
        try:
            from sklearn.model_selection import StratifiedKFold
            from sklearn.metrics import f1_score
            X = np.asarray(self.A, dtype=float)
            y = np.asarray(Y, dtype=int).ravel()
            K = int(self.n_classes)
            labels = list(range(K))
            p_r = np.argmax(self.softmax_norm(X.dot(self.W)), axis=1)
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
            votes = []
            for tr, va in skf.split(X, y):
                head = self._build_ce_head()
                head.fit(X[tr], y[tr])
                p_c = head.predict(X[va])
                f1_r = f1_score(y[va], p_r[va], average=None, labels=labels, zero_division=0)
                f1_c = f1_score(y[va], p_c, average=None, labels=labels, zero_division=0)
                votes.append((np.asarray(f1_c) > np.asarray(f1_r)).astype(float))
            V = np.asarray(votes)
            self.alpha_class_cv_votes = V
            return (V.mean(axis=0) >= 0.5).astype(float) * float(alpha_pos)
        except Exception:
            return np.ones(int(self.n_classes), dtype=float) * float(alpha_pos)

    def _select_alpha_class_soft(self, Y, n_folds=5):
        """离线交叉验证估计两个头在各类的 F1，按相对可靠性给出逐类 alpha。"""
        try:
            from sklearn.model_selection import StratifiedKFold
            from sklearn.metrics import f1_score
            X = np.asarray(self.A, dtype=float)
            y = np.asarray(Y, dtype=int).ravel()
            K = int(self.n_classes)
            labels = list(range(K))
            p_r = np.argmax(self.softmax_norm(X.dot(self.W)), axis=1)
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
            FR, FC = [], []
            for tr, va in skf.split(X, y):
                head = self._build_ce_head()
                head.fit(X[tr], y[tr])
                p_c = head.predict(X[va])
                FR.append(f1_score(y[va], p_r[va], average=None, labels=labels, zero_division=0))
                FC.append(f1_score(y[va], p_c, average=None, labels=labels, zero_division=0))
            fr = np.asarray(FR).mean(axis=0)
            fc = np.asarray(FC).mean(axis=0)
            ratio = fc / (fc + fr + 1e-8)
            a = np.clip(self.alpha_max * ratio, self.alpha_min, self.alpha_max)
            self.alpha_class_cv_votes = np.vstack([fr, fc])
            return a
        except Exception:
            return np.ones(int(self.n_classes), dtype=float) * float(self.dual_head_alpha)

    def _witness_fit(self, X_enc, Y):
        """离线标定：每类见证分的双面分位参照。"""
        y = self._label_vec(Y)
        K = int(self.n_classes)
        self.wit_ref = []
        for c in range(K):
            e = -0.5 * np.array([self._mahal_sq(x, c) for x in X_enc])
            ep = np.sort(e[y == c]); en = np.sort(e[y != c])
            self.wit_ref.append((ep, en))

    def _witness(self, Xq):
        """见证分 w_c = v+ - v-（双面分位差）。"""
        K = int(self.n_classes)
        out = np.zeros((len(Xq), K))
        for c in range(K):
            ep, en = self.wit_ref[c]
            e = -0.5 * np.array([self._mahal_sq(x, c) for x in Xq])
            vp = np.searchsorted(ep, e, side='right') / float(len(ep) if len(ep) > 0 else 1)
            vn = np.searchsorted(en, e, side='right') / float(len(en) if len(en) > 0 else 1)
            out[:, c] = vp - vn
        return out


    def _label_vec(self, Y):
        _Y = np.asarray(Y)
        if _Y.ndim > 1 and _Y.shape[1] > 1:
            return np.argmax(_Y, axis=1).astype(int)
        return _Y.ravel().astype(int)

    def _precheck_witness(self, Y, n_folds=5):
        """离线 OOF 预检：各见证分对 CE 正误的判别力（AUC / ΔAUC）。"""
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score
        from sklearn.linear_model import LogisticRegression
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        _A = np.asarray(self.A, dtype=float)
        _nr = int(np.asarray(self.ref_X).shape[1])
        _K = int(self.n_classes)
        X = np.asarray(self.ref_X, dtype=float)          # 仅原始特征，最接近真实难度
        y = self._label_vec(Y)
        rows = {k: [] for k in ['ptop', 'ent', 'engy', 'marg', 'lda']}; corr = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            h = self._build_ce_head(); h.fit(X[tr], y[tr])
            P = h.predict_proba(X[va]); Lg = np.log(np.clip(P, 1e-12, None))
            s = np.sort(P, axis=1)
            rows['ptop'].append(P.max(1)); rows['marg'].append(s[:, -1] - s[:, -2])
            rows['ent'].append(-(P * Lg).sum(1)); rows['engy'].append(-np.log(np.exp(Lg).sum(1) + 1e-12) + Lg.max(1))
            try:
                l = LinearDiscriminantAnalysis().fit(X[tr], y[tr])
                D = l.decision_function(X[va]); D = D.reshape(len(D), -1) if D.ndim == 1 else D
                ds = np.sort(D, axis=1); rows['lda'].append(ds[:, -1] - ds[:, -2])
            except Exception:
                rows['lda'].append(np.zeros(len(va)))
            corr.append((np.argmax(P, 1) == y[va]).astype(int))
        c = np.concatenate(corr).astype(int)
        if c.min() == c.max():
            print('[PRECHK] 单一类别，跳过'); return
        base = np.column_stack([np.concatenate(rows['ptop']), np.concatenate(rows['ent'])])
        bl = LogisticRegression(max_iter=1000).fit(base, c)
        auc_b = roc_auc_score(c, bl.predict_proba(base)[:, 1])
        print(f'[PRECHK] 基线(P_top1+熵) AUC={auc_b:.3f}')
        for k, v in rows.items():
            sc = np.concatenate(v)
            try: a = roc_auc_score(c, sc)
            except Exception: continue
            try:
                pb = LogisticRegression(max_iter=1000).fit(np.column_stack([base, sc]), c)
                ab = roc_auc_score(c, pb.predict_proba(np.column_stack([base, sc]))[:, 1])
            except Exception:
                ab = a
            print(f'[PRECHK] {k:5s} AUC={a:.3f}  ΔAUC={ab-auc_b:+.3f}')

    def _mahal_sq(self, x, c):
        """样本 x 到第 c 类的平方马氏距离（对协方差存储形式做兼容）。"""
        cm = self.class_means
        ci = self.class_covs_inv
        mu = cm[c] if not isinstance(cm, dict) else cm.get(c)
        inv = ci[c] if not isinstance(ci, dict) else ci.get(c)
        d = np.asarray(x, dtype=float).ravel() - np.asarray(mu, dtype=float).ravel()
        return float(d.dot(np.asarray(inv, dtype=float)).dot(d))

    def partial_fit(self, X_at):
        self._batch_cnt = int(getattr(self, '_batch_cnt', 0)) + 1
        """在线增量更新。

        m4_mode='top1' : GRSA 单样本准入（默认）
        m4_mode='full' : 全量接纳（消融对照）
        其它取值       : 不更新
        """
        mode = getattr(self, 'm4_mode', None)
        if mode not in ('top1', 'full'):
            return

        X_at_enc = self.normalscaler.transform(X_at)
        A_at = self.transform(X_at_enc)
        S_at = self.cal_S(X_at, self.Xf)

        T_soft_model = self.softmax_norm(A_at.dot(self.W))
        pseudo_label = np.argmax(T_soft_model, axis=1)
        mu = T_soft_model[np.arange(len(X_at)), pseudo_label]

        if mode == 'full':
            # 全量更新：按预测类别取硬阈值（多数类 thresh_major / 少数类 thresh_minor），
            # 置信度达标的样本全部参与更新，不限制数量
            _thr = np.where(pseudo_label == 0, self.thresh_major, self.thresh_minor)
            pass_mask = mu >= _thr
            C_at = np.zeros((len(X_at), len(X_at)))
            C_at[np.diag_indices(len(X_at))] = pass_mask.astype(float)
            accepted_mask = pass_mask
            T_at = T_soft_model.copy()
            n_acc = int(pass_mask.sum())
            n_min = int(np.sum(pseudo_label[pass_mask] != 0)) if n_acc > 0 else 0
        else:
            if self.class_means is None:
                return
            mahal_feats = self._compute_mahal_features(X_at_enc)
            d_major = mahal_feats[:, 0]
            d_minor_min = np.min(mahal_feats[:, 1:], axis=1)
            mahal_ratio = d_major / (d_minor_min + 1e-8)

            C_at = np.zeros((len(X_at), len(X_at)))
            accepted_mask = np.zeros(len(X_at), dtype=bool)
            top1_idx = int(np.argmax(mahal_ratio))
            # ---- 准入策略（对照实验用：grsa / conf / minority / random），默认 grsa ----
            _mode = getattr(self, 'grsa_mode', 'grsa')
            if _mode == 'conf':
                _cand = np.where(pseudo_label != 0)[0]
                top1_idx = int(_cand[np.argmax(mu[_cand])]) if len(_cand) > 0 else int(np.argmax(mu))
            elif _mode == 'minority':
                _cand = np.where(pseudo_label != 0)[0]
                top1_idx = int(_cand[0]) if len(_cand) > 0 else 0
            elif _mode in ('random', 'random_m'):
                top1_idx = int(np.random.randint(len(mahal_ratio)))

            # ---- 记忆审计：慢头是否同意该样本的伪标签 ----
            _audit_ok = True
            # ===== 简化版 CSGOL：代价敏感在线更新 =====
            if getattr(self, 'csgol_mode', False):
                if pseudo_label[top1_idx] != 0:
                    _majority_count = np.maximum(1, np.sum(pseudo_label == 0))
                    _minority_count = np.maximum(1, np.sum(pseudo_label != 0))
                    _cost_ratio = _majority_count / _minority_count
                    _label = int(pseudo_label[top1_idx])
                    C_at[top1_idx, top1_idx] = _cost_ratio if _label != 0 else 1.0
                    accepted_mask[top1_idx] = True
                # 跳过下面的常规 M4A 判定
            else:
                pass  # 门控统一在下方按 grsa_mode 执行

            if (self.audit_enable and self._has_slow_head()
                    and not self.audit_stat['suspended']):
                _slow_in = A_at if self.ce_input == 'A' else X_at_enc
                _slow_lab = np.argmax(self._slow_proba(X_at, _slow_in), axis=1)
                _audit_ok = bool(_slow_lab[top1_idx] == pseudo_label[top1_idx])
                self.last_audit_agree = float(np.mean(_slow_lab == pseudo_label))

            if _mode == 'grsa':
                _gate_ok = (pseudo_label[top1_idx] != 0
                            and mu[top1_idx] >= self.m4_mu_min
                            and mahal_ratio[top1_idx] >= self.m4_mahal_min
                            and _audit_ok)
            elif _mode == 'conf':
                _gate_ok = (pseudo_label[top1_idx] != 0
                            and mu[top1_idx] >= self.m4_mu_min
                            and _audit_ok)
            elif _mode == 'minority':
                _gate_ok = (pseudo_label[top1_idx] != 0 and _audit_ok)
            elif _mode == 'random_m':  # 随机选择 + 按周期放行，用于等更新预算对照
                _k = int(getattr(self, 'admit_period', 6))
                if _k < 1:
                    _k = 1
                _gate_ok = (int(getattr(self, '_batch_cnt', 0)) % _k == 0)
            else:  # random：每批固定放行 1 个
                _gate_ok = True
            if _gate_ok:
                C_at[top1_idx, top1_idx] = 1.0
                accepted_mask[top1_idx] = True

            # ---- 记录本批准入结果（供机制验证在评估阶段比对真值，不参与任何决策）----
            self.last_admit_n = int(accepted_mask.sum())
            self.last_admit_idx = int(np.argmax(accepted_mask)) if self.last_admit_n > 0 else -1
            self.last_admit_pseudo = int(pseudo_label[self.last_admit_idx]) if self.last_admit_n > 0 else -1

            T_at = T_soft_model.copy()
            T_at[:, 0] = 0.0
            _row_sum = T_at.sum(axis=1, keepdims=True) + 1e-8
            T_at = T_at / _row_sum

            accepted_idx = np.where(np.diag(C_at) > 0)[0]
            n_acc = len(accepted_idx)
            n_min = int(np.sum(pseudo_label[accepted_idx] != 0)) if n_acc > 0 else 0

        if self.audit_enable:
            self._update_audit_stat(bool(C_at.diagonal().any()))

        self.last_C_diag = np.diag(C_at).copy()
        self.last_pseudo_label = pseudo_label.copy()
        self.last_T_final = T_soft_model.copy()
        self.last_T_at = T_at.copy()
        self.last_mu = mu.copy()
        self.last_accepted_mask = accepted_mask.copy()
        self.n_accepted_total += n_acc
        self.n_accepted_minority += n_min

        new_G_inv, new_Omega = self._smw_update(
            self.G_inv, self.Omega, A_at, C_at, T_at, S_at, self.update_step
        )
        if new_G_inv is not None:
            self.G_inv = new_G_inv
            self.Omega = new_Omega
            self.W = self.G_inv.dot(self.Omega)

        if self.ce_output_enable and self.ce_online_update and self.ce_online_lr is not None:
            if accepted_mask.any():
                _X_ce = A_at[accepted_mask]
                _y_ce = pseudo_label[accepted_mask]
                if len(_y_ce) > 0:
                    if self.ce_online_constrained:
                        _sw_ce = np.ones(len(_y_ce))
                    else:
                        _sw_ce = self.ce_class_weights[_y_ce]
                    self.ce_online_lr.partial_fit(
                        _X_ce, _y_ce, sample_weight=_sw_ce
                    )

    def predict(self, testdata):
        testdata_enc = self.normalscaler.transform(testdata)
        test_inputdata = self.transform(testdata_enc)
        _ce_in = self._ce_feat(test_inputdata, testdata_enc)

        if self.dual_head_enable and self._has_slow_head():
            _logit_rvfl = test_inputdata.dot(self.W)
            _proba_rvfl = self.softmax_norm(_logit_rvfl)

            if self.dual_head_mode == 'vote':
                # 硬投票：两票一致时取共同判决；分歧时由置信度更高的一方决定。
                # （仅有两位投票者时，若无置信度回退，硬投票将退化为单一读头。）
                _proba_ce = self._slow_proba(testdata, _ce_in)
                _pred_rvfl = np.argmax(_proba_rvfl, axis=1)
                _pred_ce = np.argmax(_proba_ce, axis=1)
                _conf_rvfl = np.max(_proba_rvfl, axis=1)
                _conf_ce = np.max(_proba_ce, axis=1)
                return np.where(
                    _pred_rvfl == _pred_ce,
                    _pred_rvfl,
                    np.where(_conf_rvfl >= _conf_ce, _pred_rvfl, _pred_ce),
                )

            # 【回退点】直接使用全局特征进行第二头预测
            _proba_ce = self._slow_proba(testdata, _ce_in)
            if getattr(self, 'ce_prior_tau', 0.0) > 0 and getattr(self, 'ce_prior', None) is not None:
                _pp = np.power(np.asarray(self.ce_prior, dtype=float).ravel(), float(self.ce_prior_tau))
                _proba_ce = _proba_ce * _pp.reshape(1, -1)
                _proba_ce = _proba_ce / (_proba_ce.sum(axis=1, keepdims=True) + 1e-12)

            if getattr(self, 'dual_head_adaptive', False):
                # 慢头话语权 = 基础权重 + beta*(快头相对熵 - 慢头相对熵)
                # 快头越不确定、慢头越确定，慢头权重越大
                _e_r = self._norm_entropy(_proba_rvfl)
                _e_c = self._norm_entropy(_proba_ce)
                _d = _e_r - _e_c
                _d = _d - _d.mean()  # 批内中心化
                _a = np.clip(self.dual_head_alpha + self.dual_head_beta * _d, 0.0, 1.0)
                _a = _a[:, None]
                self.last_alpha_mean = float(_a.mean())
            else:
                _a = self.dual_head_alpha

            if getattr(self, 'dual_head_agree', False) and _proba_ce is not None:
                _pra = np.argmax(_proba_rvfl, axis=1).astype(int)
                _pca = np.argmax(_proba_ce, axis=1).astype(int)
                _ag = float((_pra == _pca).mean())
                if self.agree_ema is None:
                    self.agree_ema = _ag
                else:
                    m = float(self.agree_mom)
                    self.agree_ema = m * self.agree_ema + (1.0 - m) * _ag
                _phi = float(np.clip((self.agree_ema - self.agree_lo) /
                                     (self.agree_hi - self.agree_lo + 1e-9), 0.0, 1.0))
                _abase = float(self.dual_head_alpha)
                _pi = getattr(self, 'pi_min_override', None)
                if _pi is None:
                    _cnt = np.bincount(np.argmax(_proba_rvfl, axis=1).astype(int), minlength=int(self.n_classes)).astype(float)
                    _cnt = _cnt / float(np.maximum(_cnt.sum(), 1.0))
                    _pi = float(_cnt.min())
                _floor = _abase * (float(_pi) / float(self.pi_ref)) ** float(self.pi_gamma)
                _floor = float(np.clip(_floor, float(self.agree_alpha_min), _abase))
                _a = _floor + (_abase - _floor) * _phi
                self.last_agree = self.agree_ema
                self.last_agree_alpha = float(_a)
            if getattr(self, 'dual_head_alpha_vec', None) is not None:
                _a = np.asarray(self.dual_head_alpha_vec, dtype=float).reshape(1, -1)
                self.last_alpha_mean = float(np.mean(_a))
            if getattr(self, 'cra_diag', False):
                _K = _proba_rvfl.shape[1]
                if self.cra_cnt is None:
                    self.cra_cnt = np.zeros(_K); self.cra_sum_on = np.zeros(_K); self.cra_sum_off = np.zeros(_K)
                _pa = np.argmax(_proba_rvfl, axis=1).astype(int); _pb = np.argmax(_proba_ce, axis=1).astype(int)
                _ag = (_pa == _pb)
                _lo = np.log(np.clip(_proba_rvfl, 1e-12, None)); _lc = np.log(np.clip(_proba_ce, 1e-12, None))
                for _k in range(_K):
                    _m = _ag & (_pa == _k)
                    if _m.sum() == 0: continue
                    self.cra_cnt[_k] += int(_m.sum())
                    self.cra_sum_on[_k] += float(_lo[_m, _k].sum())
                    self.cra_sum_off[_k] += float(_lc[_m, _k].sum())
                self.cra_n += int(len(_pa))
            if getattr(self, 'dasc_enable', False) and _proba_ce is not None and getattr(self, 'pi_train', None) is not None:
                _K = len(self.pi_train)
                _pa = np.bincount(np.argmax(_proba_rvfl, axis=1).astype(int), minlength=_K).astype(float) / len(_proba_rvfl)
                _pb = np.bincount(np.argmax(_proba_ce, axis=1).astype(int), minlength=_K).astype(float) / len(_proba_ce)
                _lam = float(self.dasc_lambda)
                self.pi_hat_on = _pa if self.pi_hat_on is None else (1-_lam)*self.pi_hat_on + _lam*_pa
                self.pi_hat_off = _pb if self.pi_hat_off is None else (1-_lam)*self.pi_hat_off + _lam*_pb
                _lp = np.log(np.clip(_proba_rvfl, 1e-12, None)) - float(self.dasc_tau_on) * np.log((self.pi_hat_on + 1e-9) / (self.pi_train + 1e-9))
                _lp = _lp - _lp.max(axis=1, keepdims=True); _e = np.exp(_lp); _proba_rvfl = _e / _e.sum(axis=1, keepdims=True)
                _Kc = len(self.pi_train)
                _pi5 = 1.0 / (5.0 + _Kc - 1.0)
                _piref = 1.0 / (10.0 + _Kc - 1.0)
                _pimin = float(np.min(self.pi_hat_off))
                _r0 = getattr(self, 'dasc_skew_r', None)
                _sc = float(np.clip((5.0 - float(_r0)) / -5.0, 0.0, 1.0)) if _r0 is not None else 1.0
                _tau_off_eff = float(self.dasc_tau_off) * _sc
                _lq = np.log(np.clip(_proba_ce, 1e-12, None)) - _tau_off_eff * np.log((self.pi_hat_off + 1e-9) / (self.pi_train + 1e-9))
                _lq = _lq - _lq.max(axis=1, keepdims=True); _f = np.exp(_lq); _proba_ce = _f / _f.sum(axis=1, keepdims=True)
            if getattr(self, 'dual_head_supp_gate', False) and getattr(self, 'ref_X', None) is not None:
                try:
                    _pc = np.argmax(_proba_ce, axis=1).astype(int)
                    _ry = np.asarray(self.ref_y, dtype=int).ravel()
                    _K = int(getattr(self, 'n_classes', int(_ry.max()) + 1))
                    _pr0 = np.bincount(_ry, minlength=_K).astype(float)
                    _pr0 = _pr0 / float(np.maximum(_pr0.sum(), 1.0))
                    _d2 = ((testdata_enc[:, None, :] - self.ref_X[None, :, :]) ** 2).sum(-1)
                    _kk = int(self.supp_k)
                    _order = np.argsort(_d2, axis=1)[:, :_kk]
                    _obs = (_ry[_order] == _pc[:, None]).mean(axis=1)
                    _s = _obs / (_obs + _pr0[_pc] + 1e-8)
                    _mask = (_s >= float(self.supp_tau)).astype(float).reshape(-1, 1)
                    _a = np.full((int(_pc.shape[0]), 1), float(self.dual_head_alpha)) * _mask
                    self._nls_rate = float(1.0 - _mask.mean())
                except Exception as _e:
                    print('[NLS] skip:', _e)
            if getattr(self, 'dual_head_cond', False):
                _sr = np.sort(_proba_rvfl, axis=1)
                _sc = np.sort(_proba_ce, axis=1)
                _mr = _sr[:, -1] - _sr[:, -2]
                _mc = _sc[:, -1] - _sc[:, -2]
                if getattr(self, 'cond_zscore', False):
                    _zc = (_mc - _mc.mean()) / (_mc.std() + 1e-8)
                    _zr = (_mr - _mr.mean()) / (_mr.std() + 1e-8)
                    _z = self.cond_lam1 * _zc - self.cond_lam2 * _zr
                else:
                    _z = self.cond_lam1 * (_mc - self.cond_tau_c) - self.cond_lam2 * (_mr - self.cond_tau_r)
                _g = 1.0 / (1.0 + np.exp(-np.clip(_z, -60.0, 60.0)))
                _pc = np.argmax(_proba_ce, axis=1)
                if self.cond_classes is None:
                    _allow = np.ones(len(_pc), dtype=bool)
                else:
                    _allow = np.isin(_pc, np.asarray(self.cond_classes, dtype=int))
                _ai = np.where(_allow, self.cond_alpha * _g, 0.0).reshape(-1, 1)
                _proba = (1.0 - _ai) * _proba_rvfl + _ai * _proba_ce
            elif getattr(self, 'dual_head_classwise', False):
                _av = np.asarray(self.dual_head_alpha_class, dtype=float).ravel()
                if _av.size == _proba_rvfl.shape[1]:
                    _av = np.clip(_av, 0.0, 1.0).reshape(1, -1)
                    _proba = (1 - _av) * _proba_rvfl + _av * _proba_ce
                else:
                    _proba = ((1 - _a) * np.log(np.clip(_proba_rvfl, 1e-12, None)) + _a * np.log(np.clip(_proba_ce, 1e-12, None))) if getattr(self, 'dual_head_logpool', False) else ((1 - _a) * _proba_rvfl + _a * _proba_ce)
            else:
                _proba = ((1 - _a) * np.log(np.clip(_proba_rvfl, 1e-12, None)) + _a * np.log(np.clip(_proba_ce, 1e-12, None))) if getattr(self, 'dual_head_logpool', False) else ((1 - _a) * _proba_rvfl + _a * _proba_ce)
            _out = np.argmax(_proba, axis=1)
            self.last_rvfl_proba = np.asarray(_proba_rvfl, dtype=float)
            self.last_ce_proba = np.asarray(_proba_ce, dtype=float)
            if getattr(self, 'dual_head_flip_gate', False):
                _pr = np.argmax(_proba_rvfl, axis=1)
                _pc = np.argmax(_proba_ce, axis=1)
                _cr = np.max(_proba_rvfl, axis=1)
                _cc = np.max(_proba_ce, axis=1)
                _dis = _pr != _pc
                if getattr(self, 'gate_abs_mode', True):
                    _ok = _dis & (_cr < self.gate_tau_r) & (_cc > self.gate_tau_c)
                else:
                    _ok = _dis & ((_cc - _cr) > self.gate_margin)
                self.last_flip_n = int(_ok.sum())
                _out = np.where(_ok, _pc, _pr)
            if getattr(self, 'dual_head_geo_arb', False):
                _pr = np.argmax(_proba_rvfl, axis=1)
                _pc = np.argmax(_proba_ce, axis=1)
                _dis = np.where(_pr != _pc)[0]
                self.last_geo_arb_n = int(len(_dis))
                if len(_dis) > 0:
                    try:
                        for _i in _dis:
                            _a1 = self._mahal_sq(testdata_enc[_i], _pr[_i])
                            _b1 = self._mahal_sq(testdata_enc[_i], _pc[_i])
                            _out[_i] = _pr[_i] if _a1 <= _b1 else _pc[_i]
                    except Exception:
                        pass
            return _out

        if self.ce_output_enable and self.ce_online_update and self.ce_online_lr is not None:
            return self.ce_online_lr.predict(test_inputdata)
        if self.ce_output_enable and self._has_slow_head():
            if getattr(self, 'ce_head_type', 'lr') == 'anchor':
                return np.argmax(self._anchor_proba(testdata), axis=1)
            _P = np.clip(self.ce_lr.predict_proba(_ce_in), 1e-12, 1.0)
            if not hasattr(self, 'inject_log'):
                self.inject_log = []
            if getattr(self, 'ce_prior_inject', False) and self.ce_prior is not None:
                _tau = float(getattr(self, 'ce_prior_tau', 0.0))
                _tau = 1.0 if _tau <= 0 else _tau
                if len(self.inject_log) < 200:
                    self.inject_log.append({
                        'inject': 1, 'tau': round(_tau, 4),
                        'prior': str(np.round(np.asarray(self.ce_prior).ravel(), 4).tolist()),
                        'batch_size': int(_P.shape[0])})
                _pr = np.power(np.asarray(self.ce_prior, dtype=float).ravel(), _tau).reshape(1, -1)
                _P = _P * _pr
                _P = _P / _P.sum(axis=1, keepdims=True)
            else:
                if len(self.inject_log) < 200:
                    self.inject_log.append({
                        'inject': 0, 'tau': 0.0, 'prior': 'none',
                        'batch_size': int(_P.shape[0])})
            return np.argmax(_P, axis=1)

        _logit = test_inputdata.dot(self.W)
        return self.decode(self.softmax_norm(_logit))

    def predict_heads(self, testdata):
        testdata_enc = self.normalscaler.transform(testdata)
        test_inputdata = self.transform(testdata_enc)
        _ce_in = self._ce_feat(test_inputdata, testdata_enc)
        _logit_rvfl = test_inputdata.dot(self.W)
        _proba_rvfl = self.softmax_norm(_logit_rvfl)
        pred_rvfl = np.argmax(_proba_rvfl, axis=1)
        _e1 = -(np.clip(_proba_rvfl,1e-12,1)*np.log(np.clip(_proba_rvfl,1e-12,1))).sum(axis=1)
        self.last_ent_rvfl = _e1
        pred_ce = None
        if self._has_slow_head():
            if getattr(self, 'ce_head_type', 'lr') == 'anchor':
                pred_ce = np.argmax(self._anchor_proba(testdata), axis=1)
            else:
                _pc_p = self.ce_lr.predict_proba(_ce_in)
                self.last_ce_proba = np.asarray(_pc_p, dtype=float)
                self.last_ent_ce = -(np.clip(_pc_p,1e-12,1)*np.log(np.clip(_pc_p,1e-12,1))).sum(axis=1)
                pred_ce = np.argmax(_pc_p, axis=1)

        return pred_rvfl, pred_ce

    def predict_proba(self, testdata):
        testdata_enc = self.normalscaler.transform(testdata)
        test_inputdata = self.transform(testdata_enc)
        org_prediction = test_inputdata.dot(self.W)
        return self.softmax_norm(org_prediction)
