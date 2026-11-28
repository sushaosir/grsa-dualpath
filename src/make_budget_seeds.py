# -*- coding: utf-8 -*-
"""预算稳健性：每个离线预算用 3 个独立抽样种子，检验结论是否依赖具体抽样。

只生成预算 5 与 15（结论拐点）两档，其余预算沿用已有单次抽样结果。
输出目录：dataset3/<ds>_b<budget>s<seed>/，不覆盖主实验与已有预算数据。

用法：
  python make_budget_seeds.py --raw ./raw_dataset --datasets SEU JNU --ratios 30 75 \
      --budgets 5 15 --seeds 0 1 2
"""
import argparse

from data_loader import process_and_save_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="./raw_dataset")
    ap.add_argument("--datasets", nargs="+", default=["SEU", "JNU"])
    ap.add_argument("--ratios", nargs="+", type=int, default=[30, 75])
    ap.add_argument("--budgets", nargs="+", type=int, default=[5, 15])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()

    for ds in a.datasets:
        for b in a.budgets:
            for s in a.seeds:
                tag = f"_b{b}s{s}"
                print(f"\n##### {ds} 每类 {b} 例 抽样种子 {s} #####")
                process_and_save_dataset(a.raw, ds, a.ratios, signal_length=4096, InputType="FD",
                                         order_mode="random", tag_suffix=tag,
                                         off_budget=b, sample_seed=s)
    print("\n[OK] 预算×抽样种子数据集已生成")


if __name__ == "__main__":
    main()
