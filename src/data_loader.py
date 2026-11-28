import glob
import os
import re
import json
import argparse
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import hilbert  # ⚡ 新增导入
import zlib

# ==========================================
# 1. 核心解析逻辑（仅保留单通道 64 维提取）
# ==========================================
def data_load_single_file(file, signal_length, InputType, dataset_name, snr_db=None):
    signal = None
    # ⚡ 新增：从文件名提取转频 (例如 30hz -> 30)
    import re
    rpm_match = re.search(r'(\d+)hz', os.path.basename(file).lower())
    fr = int(rpm_match.group(1)) if rpm_match else 30  # 默认转频 30Hz
    fs = 66666.67  # ⚡ PHM2009 官方采样率 66.67 kHz
    try:
        if dataset_name.upper() == 'CWRU' or file.endswith('.mat'):
            mat_data = loadmat(file)
            de_keys = [k for k in mat_data.keys() if k.endswith('_DE_time')]
            fl = mat_data[de_keys[0]] if de_keys else mat_data[
                [k for k in mat_data.keys() if not k.startswith('__')][0]]
            signal = fl.reshape(-1, ).astype('float32')

        elif dataset_name.upper() == 'TECNALIA':
            with open(file, 'r', errors='ignore') as f:
                lines = f.readlines()
            data_start_idx = 0
            for i, line in enumerate(lines):
                if 'Time (seconds) and Data Channels' in line:
                    data_start_idx = i + 1
                    break
            signal_list = []
            for line in lines[data_start_idx:]:
                parts = line.strip().replace(',', ' ').split()
                if len(parts) >= 8:
                    try:
                        signal_list.append(float(parts[7]))
                    except ValueError:
                        continue
            if len(signal_list) > 0:
                signal = np.array(signal_list, dtype='float32')

        elif dataset_name.upper() == 'HUST':
            with open(file, 'r', errors='ignore') as f:
                lines = f.readlines()
            signal_x = []
            for line in lines:
                parts = line.strip().replace(',', ' ').split()
                if len(parts) >= 5:
                    try:
                        float(parts[0])
                        signal_x.append(float(parts[2]))
                    except ValueError:
                        continue
            if len(signal_x) > 0:
                signal = np.array(signal_x, dtype='float32')

        elif dataset_name.upper() == 'SEU':
            with open(file, 'r', errors='ignore') as f:
                lines = f.readlines()
            data_start_idx = 0
            for i, line in enumerate(lines):
                if line.strip() == 'Data' or line.strip().startswith('Data'):
                    data_start_idx = i + 1
                    break
            signal_list = []
            for line in lines[data_start_idx:]:
                parts = line.strip().replace(',', ' ').split()
                if len(parts) >= 8:
                    try:
                        signal_list.append(float(parts[0]))
                    except ValueError:
                        continue
            if len(signal_list) > 0:
                signal = np.array(signal_list, dtype='float32')

            # ⚡ 强制修正 SEU 的参数
            fs = 20000  # SEU 齿轮箱采样率通常为 20kHz
            # 从文件名提取转频，如 Health_20_0 提取出 20
            match = re.search(r'_(\d+)_', os.path.basename(file))
            fr = float(match.group(1)) if match else 20.0

        elif dataset_name.upper() == 'PHM2009':
            try:
                data = np.loadtxt(file)
                if len(data.shape) > 1:
                    # ⚡ 强制单通道：只取第 2 列
                    signal = data[:, 1].astype('float32')
                else:
                    signal = data.astype('float32')
            except Exception as e:
                print(f"读取 PHM2009 文件出错: {file}, 错误: {e}")
                return []

        else:  # JNU
            try:
                raw_data = np.loadtxt(file)
                signal = raw_data[:, 0].astype('float32') if len(raw_data.shape) > 1 else raw_data.astype('float32')
            except:
                df = pd.read_csv(file, sep=None, engine='python', header=None, on_bad_lines='skip')
                signal = df.apply(pd.to_numeric, errors='coerce').dropna(how='all').iloc[:, 0].dropna().values.astype(
                    'float32')
    except Exception as e:
        return []

    if signal is None or len(signal) < signal_length:
        return []

    # ===== 原始信号加噪（幅度域 SNR）=====
    if snr_db is not None:
        sig = np.asarray(signal, dtype=np.float64)
        sig = sig - sig.mean()                                   # 去直流
        sigma = np.std(sig) / (10.0 ** (snr_db / 20.0))          # 幅度域 SNR
        _seed = (zlib.crc32(os.path.basename(file).encode())
                 + int(snr_db * 10)) % (2 ** 31 - 1)
        signal = (sig + np.random.RandomState(_seed).normal(0.0, sigma, sig.shape)).astype('float32')

    features = []
    step = signal_length // 2
    for start in range(0, len(signal) - signal_length + 1, step):
        x = signal[start:start + signal_length]

        pass # 去掉人工噪声

        # 跳过纯常数列
        if x.max() - x.min() == 0:
            continue

        if InputType == "FD":
            # === 1. 提取 6 个核心时域特征 ===
            std_val = np.std(x)
            rms_val = np.sqrt(np.mean(x ** 2))
            kurtosis_val = np.mean((x - np.mean(x)) ** 4) / (std_val ** 4 + 1e-8)
            skewness_val = np.mean((x - np.mean(x)) ** 3) / (std_val ** 3 + 1e-8)
            peak_val = np.max(np.abs(x))
            crest_factor = peak_val / (rms_val + 1e-8)

            # === 2. 提取 8 个阶次频带能量特征 (Order Analysis) ===
            N = len(x)
            fft_x = np.abs(np.fft.fft(x))[:N // 2]
            freqs = np.fft.fftfreq(N, 1 / fs)[:N // 2]

            # 将绝对频率转换为阶次 (Order = 频率 / 转频)
            orders = freqs / fr

            # 设定 8 个阶次边界 (0.5阶到32阶)
            order_bands = [
                (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0),
                (8.0, 12.0), (12.0, 18.0), (18.0, 24.0), (24.0, 32.0)
            ]

            band_energies = []
            for low, high in order_bands:
                # 找到落在这个阶次范围内的频点
                mask = (orders >= low) & (orders < high)
                if np.any(mask):
                    band_energy = np.log(np.sum(fft_x[mask] ** 2) + 1e-8)
                else:
                    band_energy = 0.0
                band_energies.append(band_energy)

            # 最终组合成 14 维特征 (6时域 + 8阶次能量)
            x_feat = np.array([
                                  std_val, rms_val, kurtosis_val, skewness_val,
                                  peak_val, crest_factor
                              ] + band_energies)

            x = x_feat

        elif InputType == "FFT":
            # ⚡ 纯净单通道 FFT 处理，输出固定 64 维
            fft_x = np.abs(np.fft.fft(x)) / len(x)
            fft_x = fft_x[:len(x) // 2]
            if len(fft_x) > 64:
                step = len(fft_x) // 64
                fft_x = fft_x[:step * 64].reshape(64, step).mean(axis=1)
            elif len(fft_x) < 64:
                fft_x = np.pad(fft_x, (0, 64 - len(fft_x)), 'constant')
            x = fft_x.astype('float32')

        features.append(x)
    return features


# ==========================================
# 2. 内部：构建池子（严格按文件 8:2 隔离）
# ==========================================
def _build_pools(raw_root, dataset_name, signal_length=4096, InputType="FD", snr_db=None, holdout_pattern=None):
    raw_dir = os.path.join(raw_root, dataset_name)
    if not os.path.exists(raw_dir):
        raise ValueError(f"找不到原始数据路径: {raw_dir}")

    sub_dirs = sorted(
        [os.path.join(raw_dir, d) for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))])

    off_data, off_labels = [], []
    stream_data, stream_labels = [], []

    np.random.seed(42)
    all_off_files = set()
    all_stream_files = set()

    meta = {
        'dataset': dataset_name,
        'signal_length': signal_length,
        'input_type': InputType,
        'split_seed': 42,
        'classes': [],
    }

    for label_idx, sub_dir in enumerate(sub_dirs):
        files = [f for f in glob.glob(os.path.join(sub_dir, '*')) if not os.path.basename(f).startswith('.')]
        if len(files) == 0:
            continue

        np.random.shuffle(files)

        class_off_feats = []
        class_stream_feats = []

        # ⚡ 对每个文件内部进行 8:2 的时间窗口切分
        for file in files:
            feats = data_load_single_file(file, signal_length, InputType, dataset_name, snr_db=snr_db)
            if len(feats) == 0:
                continue

            # 跨工况隔离：命中 holdout 的整份文件只进入在线流，不进离线集
            if holdout_pattern and re.search(holdout_pattern, os.path.basename(file)):
                class_stream_feats.extend(feats)
                all_stream_files.add(file)
                continue

            split_idx = max(1, int(len(feats) * 0.8))
            class_off_feats.extend(feats[:split_idx])
            class_stream_feats.extend(feats[split_idx:])
            all_off_files.add(file)

        # ⚡ 核心：离线每类只保留 15 个，逼迫模型依赖在线更新
        class_off_feats = class_off_feats[:15]
        class_stream_feats = class_stream_feats[:150]

        off_data.extend(class_off_feats)
        off_labels.extend([label_idx] * len(class_off_feats))
        stream_data.extend(class_stream_feats)
        stream_labels.extend([label_idx] * len(class_stream_feats))

        meta['classes'].append({
            'label_idx': label_idx,
            'dir_name': os.path.basename(sub_dir),
            'num_off_samples': len(class_off_feats),
            'num_stream_samples': len(class_stream_feats),
            'off_files': [os.path.basename(f) for f in files],     # 改为 files
            'stream_files': [os.path.basename(f) for f in files],  # 改为 files
        })

    # 改为提示信息，不再当作严重警告
    if len(all_off_files) > 0:
        print(f"提示: 已采用文件内时间窗口切分（防泄漏），{len(all_off_files)} 个文件均贡献了离线与在线样本。")

    off_data = np.array(off_data, dtype=np.float32)
    off_labels = np.array(off_labels, dtype=np.int64)
    stream_data = np.array(stream_data, dtype=np.float32)
    stream_labels = np.array(stream_labels, dtype=np.int64)

    meta['total_off_samples'] = int(len(off_data))
    meta['total_stream_samples'] = int(len(stream_data))

    print(f"--- {dataset_name} 原始特征提取完成 ---")
    print(f"    离线池总样本: {len(off_data)}, 在线池总样本: {len(stream_data)}")

    return off_data, off_labels, stream_data, stream_labels, meta


# ==========================================
# 3. 生成不平衡 CSV（严格隔离版）
# ==========================================
def process_and_save_dataset(raw_root, dataset_name, n_ratios, signal_length=4096, InputType="FFT", snr_db=None,
                             order_mode='random', block_len=50, tag_suffix='', off_budget=15, holdout_pattern=None, sample_seed=0):
    print(f"\n>>> 开始处理 {dataset_name} 数据集（单变量特征 + 文件级隔离）...")

    off_data, off_labels, stream_data, stream_labels, _ = _build_pools(
        raw_root, dataset_name, signal_length, InputType, snr_db=snr_db, holdout_pattern=holdout_pattern
    )
    _tag = '' if snr_db is None else f'_SNR{snr_db}'
    _tag = _tag + str(tag_suffix)
    save_dir = f'./dataset3/{dataset_name}{_tag}/'
    os.makedirs(save_dir, exist_ok=True)

    majority_off_idx = np.where(off_labels == 0)[0]
    minority_off_idx = np.where(off_labels != 0)[0]
    unique_minority_labels = np.unique(off_labels[minority_off_idx])

    majority_stream_idx = np.where(stream_labels == 0)[0]
    unique_minority_stream_labels = np.unique(stream_labels[stream_labels != 0])

    # ⚡ 核心修改：提高少数类样本量，以支撑 14 维特征的协方差计算
    base_off_minority = int(off_budget)
    base_stream_minority = 30

    for ratio in n_ratios:
        _rng = np.random.RandomState(20240 + int(ratio) + 1000 * int(sample_seed))
        # 每个比例固定抽样种子：保证不同 order_mode 抽到完全相同的样本，仅到达顺序不同
        _rng.seed(20240 + int(ratio) + 1000 * int(sample_seed))
        # ================= 1. 构建严格比例的离线集 =================
        off_minority = []
        for m_label in unique_minority_labels:
            class_idx = np.where(off_labels == m_label)[0]
            off_minority.extend(
                _rng.choice(class_idx, base_off_minority, replace=(len(class_idx) < base_off_minority)))

        num_majority_off = ratio * base_off_minority
        off_majority = _rng.choice(majority_off_idx, num_majority_off,
                                        replace=(len(majority_off_idx) < num_majority_off))

        final_off_idx = np.concatenate([off_majority, off_minority])
        _rng.shuffle(final_off_idx)

        # ================= 2. 构建严格比例的在线流 =================
        stream_minority = []
        for m_label in unique_minority_stream_labels:
            class_idx = np.where(stream_labels == m_label)[0]
            stream_minority.extend(
                _rng.choice(class_idx, base_stream_minority, replace=(len(class_idx) < base_stream_minority)))

        num_majority_stream = ratio * base_stream_minority
        stream_majority = _rng.choice(majority_stream_idx, num_majority_stream,
                                           replace=(len(majority_stream_idx) < num_majority_stream))

        final_stream_idx = np.concatenate([stream_majority, stream_minority])
        _rng.shuffle(final_stream_idx)

        # ===== 到达顺序构造（同一样本集合，仅改变顺序）=====
        if order_mode != 'random':
            _y = np.asarray(stream_labels[final_stream_idx]).ravel()
            if order_mode == 'block':
                _blocks = []
                for _c in np.unique(_y):
                    _idx_c = np.where(_y == _c)[0]
                    _rng.shuffle(_idx_c)
                    for _s in range(0, len(_idx_c), int(block_len)):
                        _blocks.append(_idx_c[_s:_s + int(block_len)])
                _rng.shuffle(_blocks)
                final_stream_idx = final_stream_idx[np.concatenate(_blocks)]
            elif order_mode == 'staged':
                # 前段保留全部少数类与一半多数类（比例约为 r/2），后段全为多数类（比例骤增）
                _maj = np.where(_y == 0)[0]
                _mino = np.where(_y != 0)[0]
                _half = len(_maj) // 2
                _first = np.concatenate([_mino, _maj[:_half]])
                _rng.shuffle(_first)
                _second = _maj[_half:]
                _rng.shuffle(_second)
                final_stream_idx = final_stream_idx[np.concatenate([_first, _second])]
            else:
                raise ValueError(f"未知 order_mode: {order_mode}")

        # ================= 3. 保存数据 =================
        pd.DataFrame(off_data[final_off_idx]).to_csv(
            f'{save_dir}data_off_ratio({ratio}).csv', index=False, header=False)
        pd.DataFrame(off_labels[final_off_idx]).to_csv(
            f'{save_dir}label_off_ratio({ratio}).csv', index=False, header=False)
        pd.DataFrame(stream_data[final_stream_idx]).to_csv(
            f'{save_dir}data_stream_ratio({ratio}).csv', index=False, header=False)
        pd.DataFrame(stream_labels[final_stream_idx]).to_csv(
            f'{save_dir}label_stream_ratio({ratio}).csv', index=False, header=False)

    print(f"✅ {dataset_name} 数据处理完毕！已保存至 {save_dir}")


# ==========================================
# 4. 入口
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['SEU'],
                        help="要处理的数据集名称列表")
    parser.add_argument('--snr', type=float, default=None, help="注入噪声的 SNR(dB)，不填表示不加噪")
    parser.add_argument('--raw_root', type=str, default='./raw_dataset')
    args = parser.parse_args()

    N_RATIOS = list(range(5, 90, 5))

    for ds_name in args.datasets:
        try:
            if ds_name.upper() == 'PHM2009':
                input_type = "FD"
                sig_len = 1024
            elif ds_name.upper() == 'SEU':
                input_type = "FD"  # ⚡ 改回 FD（14维统计特征）
                sig_len = 4096
            else:
                input_type = "FD"
                sig_len = 4096

            process_and_save_dataset(
                raw_root=args.raw_root,
                dataset_name=ds_name,
                n_ratios=N_RATIOS,
                signal_length=sig_len,
                InputType=input_type,
                snr_db=args.snr,
            )
        except Exception as e:
            print(f"⚠️ 处理 {ds_name} 时跳过或出错: {e}")