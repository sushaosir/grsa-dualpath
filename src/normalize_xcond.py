# -*- coding: utf-8 -*-
"""跨工况抢救：对频带能量做逐样本归一化，消除转速导致的整体平移。

只处理 _xcond* 目录，输出 *_norm 目录，不改动主实验数据。

规则：把每行最后 n_band 列（频带能量）除以该行这些列之和，变为能量占比；
其余列（时域统计量）保持不变。

用法：
  python normalize_xcond.py --src dataset3/JNU_xcond1000 --n_band 8
  python normalize_xcond.py --src dataset3/SEU_xcond30 --n_band 8
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n_band", type=int, default=8)
    ap.add_argument("--suffix", default="_norm")
    a = ap.parse_args()

    dst = a.src.rstrip("/\\") + a.suffix
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(a.src):
        if not f.endswith(".csv"):
            continue
        path = os.path.join(a.src, f)
        df = pd.read_csv(path, header=None)
        if f.startswith("data_"):
            X = df.values.astype(float)
            nb = a.n_band
            band = X[:, -nb:]
            s = band.sum(axis=1, keepdims=True)
            s[s <= 0] = 1.0
            X[:, -nb:] = band / s
            pd.DataFrame(X).to_csv(os.path.join(dst, f), index=False, header=False)
        else:
            shutil.copy(path, os.path.join(dst, f))
        print("ok", f)
    print(f"\n[OK] 归一化数据已写入 {dst}")


if __name__ == "__main__":
    main()
