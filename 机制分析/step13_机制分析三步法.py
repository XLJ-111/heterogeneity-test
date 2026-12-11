# -*- coding: utf-8 -*-
r"""
============================================================================
第 13 步：机制分析完整三步法（逐步回归法 Baron & Kenny，含 Sobel 检验）
============================================================================
把 step12 里"只做了第一步(X→M)"的机制分析补成完整三步：

  Step 1   M = a0 + a1·X + 控制 + FE   →  a1：政策是否影响机制变量 M
  Step 2   Y = b0 + b1·X + 控制 + FE   →  b1：政策对 Y 的总效应（=基准回归）
  Step 3   Y = c0 + c1·X + c2·M + 控制 + FE
                                        →  c1：控制 M 后政策的"直接效应"
                                           c2：机制变量 M 对 Y 的影响
  间接效应 = a1 × c2，用 Sobel 检验显著性（Z 值）。

判定规则：
  · a1 与 c2 都显著 → 存在中介效应；再看 c1：
      c1 不显著 → 完全中介；c1 仍显著但变小 → 部分中介。
  · a1 不显著 → 政策并不驱动该机制变量，机制链条在第一步就断了（本例即此情况）。

【⚠️ 演示设定与局限】
  当前 Y=供应链稳定性、M=供应链风险水平，两者都是供应链指标，
  存在"自己解释自己"的问题，仅作【方法演示】。这不是学术上规范的机制变量。
  正式版做法（拿到出口规模数据后）：
    · Y 改成"出口规模"（CSMAR 海外业务收入）
    · M 改成真正由政策驱动的机制变量（如数字化转型、融资约束、创新能力）
    · 只改下面 Y / M 两行即可，三步法与三线表全自动重出。

【出表格式】(1)(2)(3) 三列模型对比的学术三线表（顶线/表头线/底线，列间无竖线）
============================================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "output" / "step4_合并数据_含综试区.dta"
OUT = ROOT / "output"

X = "综试区政策实施"
Y = "供应链稳定性"        # ★ 正式版改成"出口规模"
M = "供应链风险水平"       # ★ 正式版改成真正的机制变量
CONTROLS = ["Size", "Lev", "ROA", "Growth", "TobinQ",
            "Top1", "Board", "INST", "FirmAge", "Cashflow"]


def stars(p):
    return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))


def load():
    df = pd.read_stata(DATA, convert_categoricals=False)
    df = df[df["匹配状态"] == 2].copy()
    # 机制变量(风险水平)存在极端值，做 1%/99% 缩尾（论文标准做法）
    lo, hi = df[M].quantile(0.01), df[M].quantile(0.99)
    df[M] = df[M].clip(lo, hi)
    return df


def fit(df, y, xs):
    """跑一个双向固定效应 + 企业层聚面的面板回归。"""
    cols = ["stkcd", "year", y] + xs
    d = df[cols].dropna().set_index(["stkcd", "year"])
    res = PanelOLS(d[y], d[xs], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True)
    coef = {k: (float(res.params[k]), float(res.std_errors[k]),
                float(res.tstats[k]), float(res.pvalues[k])) for k in xs}
    return coef, int(res.nobs), float(res.rsquared_within)


def sobel(a1, sa1, c2, sc2):
    """Sobel 检验：间接效应 a1*c2 的 Z 值与 p 值。"""
    indirect = a1 * c2
    se = np.sqrt(a1**2 * sc2**2 + c2**2 * sa1**2)
    z = indirect / se if se > 0 else 0.0
    p = 2 * (1 - norm.cdf(abs(z)))
    return indirect, se, z, p


def main():
    df = load()
    print(f"读入匹配成功样本 {len(df):,} 行（M 已 1%/99% 缩尾）\n")

    # ---- 三步回归 ----
    c1, n1, r2_1 = fit(df, M, [X] + CONTROLS)          # Step1: X -> M
    c2, n2, r2_2 = fit(df, Y, [X] + CONTROLS)          # Step2: X -> Y
    c3, n3, r2_3 = fit(df, Y, [X, M] + CONTROLS)       # Step3: X + M -> Y

    a1, sa1, ta1, pa1 = c1[X]     # a1：政策对机制变量
    b1, sb1, tb1, pb1 = c2[X]     # b1：总效应
    cc1, sc1, tc1, pc1 = c3[X]    # c1：直接效应
    c2m, s2m, t2m, p2m = c3[M]    # c2：机制变量对 Y

    indirect, se_ind, z_ind, p_ind = sobel(a1, sa1, c2m, s2m)

    # ---- 三线表：三列模型对比 ----
    def b(v, p):
        return f"{v:.4f}{stars(p)}"
    def t(v):
        return f"({v:.2f})"

    cols = ["(1) Step1\nX→M", "(2) Step2\nX→Y", "(3) Step3\nX+M→Y"]
    rows = [
        ["综试区政策实施", b(a1, pa1), b(b1, pb1), b(cc1, pc1)],
        ["", t(ta1), t(tb1), t(tc1)],
        ["机制变量 M\n(供应链风险)", "—", "—", b(c2m, p2m)],
        ["", "", "", t(t2m)],
        ["控制变量", "控制", "控制", "控制"],
        ["企业固定效应", "是", "是", "是"],
        ["年份固定效应", "是", "是", "是"],
        ["N", f"{n1:,}", f"{n2:,}", f"{n3:,}"],
        ["R²(within)", f"{r2_1:.4f}", f"{r2_2:.4f}", f"{r2_3:.4f}"],
    ]

    lines = ["表  机制分析：三步法逐步回归（演示设定）",
             "═" * 76,
             "".ljust(22) + "".join(c.replace("\n", " ").center(18) for c in cols),
             "─" * 76]
    for r in rows:
        lines.append(str(r[0]).ljust(22) + "".join(str(x).center(18) for x in r[1:]))
    lines.append("═" * 76)
    lines.append("注：*** p<0.01, ** p<0.05, * p<0.1；括号内为 t 值，标准误在企业层面聚类。")
    lines.append("")
    lines.append("【Sobel 间接效应检验】")
    lines.append(f"  间接效应 a1×c2 = {indirect:.5f}，标准误 = {se_ind:.5f}，"
                 f"Z = {z_ind:.2f}，p = {p_ind:.3f}")
    conclusion = ("间接效应显著，存在中介效应。" if p_ind < 0.1
                  else "间接效应不显著 → 不存在显著中介效应。")
    lines.append(f"  结论：{conclusion}")
    if pa1 >= 0.1:
        lines.append(f"  注意：Step1 中政策对 M 的影响不显著(p={pa1:.2f})，"
                     "机制链条在第一步即断开——该变量不是有效机制。")
    txt = "\n".join(lines)
    with open(OUT / "step13_机制分析三步法_文本.txt", "w", encoding="utf-8-sig") as f:
        f.write(txt)
    print(txt)

    # ---- Excel 三线表（单 sheet）----
    wb = Workbook()
    ws = wb.active
    ws.title = "机制三步法"
    thin = Side(style="medium", color="000000")
    ws.cell(1, 1, "表  机制分析：三步法逐步回归（演示设定）").font = Font(bold=True, size=11)
    for j, c in enumerate(cols, start=2):
        cell = ws.cell(3, j, c.replace("\n", " "))
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.cell(3, 1, "变量")
    for j in range(1, 5):
        ws.cell(1, j).border = Border(top=thin)
        ws.cell(3, j).border = Border(bottom=thin)
    for i, r in enumerate(rows, start=4):
        for j, v in enumerate(r, start=1):
            cell = ws.cell(i, j, v)
            if j > 1:
                cell.alignment = Alignment(horizontal="center")
    last = 3 + len(rows)
    for j in range(1, 5):
        ws.cell(last, j).border = Border(bottom=thin)
    ws.cell(last + 2, 1, f"Sobel 检验：间接效应={indirect:.5f}, Z={z_ind:.2f}, p={p_ind:.3f} → {conclusion}")
    ws.column_dimensions["A"].width = 24
    for col in "BCD":
        ws.column_dimensions[col].width = 18
    wb.save(OUT / "step13_机制分析三步法_三线表.xlsx")
    print("\n已保存：step13_机制分析三步法_文本.txt / step13_机制分析三步法_三线表.xlsx")


if __name__ == "__main__":
    main()
