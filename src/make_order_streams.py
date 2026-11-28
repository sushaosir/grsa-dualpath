# -*- coding: utf-8 -*-
"""实验 A：流顺序与非平稳性压力测试的数据构造（同一样本集合，只改到达顺序）。

生成两种新流并保存到独立目录，不覆盖主实验数据：
  <ds>_orderblock50 : 同一类别按 50 个样本成块到达，块间随机排列
  <ds>_orderstaged  : 前段 = 全部少数类 + 一半多数类（比例约 r/2），后段全为多数类（先验突变）

用法：
  python make_order_streams.py --raw ./raw_dataset --datasets SEU JNU --ratios 30 75
之后在 main.py 里把 DATASET_NAME 改成 'SEU_orderblock50' 等即可。
"""
import argparse

from data_loader import process_and_save_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="./raw_dataset")
    ap.add_argument("--datasets", nargs="+", default=["SEU", "JNU"])
    ap.add_argument("--ratios", nargs="+", type=int, default=[30, 75])
    ap.add_argument("--block_len", type=int, default=50)
    a = ap.parse_args()

    for ds in a.datasets:
        print(f"\n########## {ds} ##########")
        process_and_save_dataset(a.raw, ds, a.ratios, signal_length=4096, InputType="FD",
                                 order_mode="block", block_len=a.block_len,
                                 tag_suffix=f"_orderblock{a.block_len}")
        process_and_save_dataset(a.raw, ds, a.ratios, signal_length=4096, InputType="FD",
                                 order_mode="staged", tag_suffix="_orderstaged")
    print("\n[OK] 三种顺序的数据已生成：", ", ".join(f"{d}_order*" for d in a.datasets))


if __name__ == "__main__":
    main()
