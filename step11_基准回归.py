# -*- coding: utf-8 -*-
r"""
============================================================================
第 11 步：基准回归（DID）—— 异质性检验与机制分析的地基
============================================================================
研究设计：
  X（核心解释变量）= 综试区政策实施（treat × post 的 DID 交乘项）
                    企业所在城市获批综试区的当年及以后 = 1，否则 = 0
  Y（被解释变量）  = 供应链稳定性（真实变量）；另跑供应链风险水平做参照
  控制变量         = Size, Lev, ROA, Growth, TobinQ, Top1, Board, INST, FirmAge, Cashflow
  固定效应         = 企业 FE + 年份 FE
  标准误           = 企业层面聚类
  注：SOE / 企业区域 / 省份在企业 FE 下会被吸收，故不放进基准回归，
      但可以用作异质性检验的分组变量（分组变量不进回归）。

回归式：
  Y_it = β · 综试区政策实施_it + γ · Controls_it + μ_i + λ_t + ε_it
============================================================================
"""

from pathlib import Path

import pandas as pd
from linearmodels.panel import PanelOLS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "output" / "step4_合并数据_含综试区.dta"

# 基准回归控制变量（均为时变变量，不会被企业FE吸收）
CONTROLS = ["Size", "Lev", "ROA", "Growth", "TobinQ",
            "Top1", "Board", "INST", "FirmAge", "Cashflow"]
X = "综试区政策实施"


def winsorize(s, p=0.01):
    """1%/99% 缩尾，消除极端值。"""
    return s.clip(s.quantile(p), s.quantile(1 - p))


def run_baseline(df, y, winsor=False):
    d = df[["stkcd", "year", X, y] + CONTROLS].copy()
    if winsor:
        d[y] = winsorize(d[y].dropna()) if False else d[y].clip(
            d[y].quantile(0.01), d[y].quantile(0.99))
    d = d.dropna()
    d = d.set_index(["stkcd", "year"])
    mod = PanelOLS(d[y], d[[X] + CONTROLS],
                   entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    return res, len(d)


def main():
    df = pd.read_stata(DATA, convert_categoricals=False)
    df = df[df["匹配状态"] == 2]
    print(f"读入匹配成功样本 {len(df):,} 行\n")

    for y, winsor in [("供应链稳定性", False), ("供应链风险水平", True)]:
        res, n = run_baseline(df, y, winsor)
        b = float(res.params[X]); se = float(res.std_errors[X]); t = float(res.tstats[X])
        p = float(res.pvalues[X])
        sig = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
        print(f"=== Y = {y}{'(缩尾)' if winsor else ''}  N={n:,} ===")
        print(f"  β({X}) = {b:.4f}{sig}   se={se:.4f}   t={t:.2f}   p={p:.4f}")
        print(f"  R²(within) = {res.rsquared_within:.4f}\n")

    # 异质性分组变量分布诊断
    print("=== 异质性分组变量候选 ===")
    for c in ["企业区域", "SOE"]:
        print(f"  {c}: {df[c].value_counts().to_dict()}")
    # 事前 Size（每家公司最早年份）中位数分组
    first = df.sort_values("year").groupby("stkcd").first()
    med = first["Size"].median()
    print(f"  事前Size中位数 = {med:.2f}, 大企业 {(first['Size'] > med).sum()} 家 / 小企业 {(first['Size'] <= med).sum()} 家")

    # 机制变量候选（非控制变量的时变变量）
    print("\n=== 机制变量候选（非控制、时变）===")
    for c in ["供应链稳定性", "供应链风险水平", "生产量季度标准差", "需求量季度标准差"]:
        print(f"  {c}: 缺失 {df[c].isna().mean()*100:.1f}%  唯一值 {df[c].nunique()}")


if __name__ == "__main__":
    main()
