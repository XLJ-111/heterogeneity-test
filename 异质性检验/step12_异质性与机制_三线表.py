# -*- coding: utf-8 -*-
r"""
============================================================================
第 12 步：异质性检验（分组回归）+ 机制分析（X→M）+ 学术三线表
============================================================================
【研究设计】
  X（核心解释变量）= 综试区政策实施（DID 交乘项 treat×post）
  Y（被解释变量）  = 出口规模（★需下载 CSMAR 海外业务收入；到位后改 Y_MAIN）
                     本脚本用"供应链稳定性"作为【演示 Y】跑通全流程（真实数据）
  M（机制变量）    = 供应链风险水平（现成、非控制变量、时变、被X驱动）→ 机制第一步 X→M 现在就能真实跑
  分组变量（外生）  = ① 所有制 SOE  ② 事前规模(政策前Size中位数)  ③ 企业区域

【两类分析的正确打开方式】（做完基准回归后用来"扩展故事"）
  异质性检验 = 分组回归：把样本按外生分组变量劈成两组，各跑一次基准回归，
               比较 X 的系数差异。虚拟变量直接分组，连续变量按【事前】中位数分组。
               因果推断下分组变量必须外生 → 用不随时间变化的量，或用政策前的值分组。
  机制分析   = 问 X 通过什么渠道影响 Y。方式一（替换Y）：把被解释变量换成 M，
               看 X 是否显著影响 M（本脚本 MECH_STEP=1 跑的就是这一步，真数据）。
               方式二（调节效应）：加 X×调节变量交互项，调节变量本身应由 X 驱动。

【三线表格式】(1)(2) 两列模型对比：顶线 / 表头线 / 底线，列间无竖线

【数据到位后怎么出正式版】
  1) 把出口规模数据按 stkcd+year 合并进 step4 数据（方法见 step3 脚本）
  2) 把下面 Y_MAIN 改成出口规模列名，MEDIATOR 保持不变
  3) 重跑本脚本 → 异质性、机制、三线表全部自动换成正式结果
============================================================================
"""

from pathlib import Path

import pandas as pd
from linearmodels.panel import PanelOLS
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "output" / "step4_合并数据_含综试区.dta"
OUT = ROOT / "output"

X = "综试区政策实施"
CONTROLS = ["Size", "Lev", "ROA", "Growth", "TobinQ",
            "Top1", "Board", "INST", "FirmAge", "Cashflow"]

# ★★★ 拿到出口规模数据后只改这一行 ★★★
Y_MAIN = "供应链稳定性"          # 演示Y（真实变量）；正式版改成 "出口规模" 之类
MEDIATOR = "供应链风险水平"       # 机制变量 M（现成、非控制、时变、可被X驱动）
WINSOR_Y = False                 # 出口规模通常取 ln(1+出口)，无需缩尾；风险水平要缩尾
WINSOR_M = True


def stars(p):
    return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))


def load():
    df = pd.read_stata(DATA, convert_categoricals=False)
    df = df[df["匹配状态"] == 2].copy()
    return df


def make_groups(df):
    """生成三个外生分组变量。返回加了分组列的数据 + 企业层面分组对照表。"""
    # ① 所有制（本身固定不变，天然外生）
    df["分组_所有制"] = df["SOE"].map({1.0: "国企", 0.0: "民企"})

    # ② 事前规模：用每家企业【最早年份】的 Size（政策前，外生），按全样本中位数切分
    first = df.sort_values("year").groupby("stkcd")["Size"].first()
    med = first.median()
    big = set(first[first > med].index)
    df["分组_规模"] = df["stkcd"].apply(lambda s: "大企业" if s in big else "小企业")

    # ③ 企业区域：0/1/2 → 东部 / 中西部（合并 1、2）
    df["分组_区域"] = df["企业区域"].map(
        {0.0: "中西部", 1.0: "中西部", 2.0: "东部"})

    # 企业层面分组对照表（供以后直接 merge）
    panel = (df.sort_values("year").groupby("stkcd")
             .agg(分组_所有制=("分组_所有制", "first"),
                  分组_规模=("分组_规模", "first"),
                  分组_区域=("分组_区域", "first"),
                  事前Size=("Size", "first")).reset_index())
    return df, panel, med


def regress(df_sub, y, winsor=False):
    """跑一次基准回归，返回结果字典。"""
    cols = ["stkcd", "year", X, y] + CONTROLS
    d = df_sub[cols].copy()
    if winsor:
        d[y] = d[y].clip(d[y].quantile(0.01), d[y].quantile(0.99))
    d = d.dropna().set_index(["stkcd", "year"])
    if len(d) < 50 or d[X].nunique() < 2:
        return None
    try:
        res = PanelOLS(d[y], d[[X] + CONTROLS],
                       entity_effects=True, time_effects=True
                       ).fit(cov_type="clustered", cluster_entity=True)
    except Exception:
        return None
    b = float(res.params[X]); se = float(res.std_errors[X])
    return {"b": b, "t": float(res.tstats[X]), "p": float(res.pvalues[X]),
            "n": int(res.nobs), "r2": float(res.rsquared_within)}


def build_models(df):
    """产出所有要进表的模型：基准 / 异质性(3组×2列) / 机制(2列)。"""
    out = {}

    # 基准回归两列：(1)不加控制 (2)加控制
    base1 = _reg_no_ctrl(df, Y_MAIN, WINSOR_Y)
    base2 = regress(df, Y_MAIN, WINSOR_Y)
    out["基准回归"] = {"cols": ["(1)\n基准", "(2)\n加控制"],
                       "models": [base1, base2], "ctrl": [False, True],
                       "title": "表1  基准回归结果"}

    # 异质性：每个分组维度一张 (1)(2) 两列表
    for g, labels in [("分组_所有制", ["(1)\n国企", "(2)\n民企"]),
                      ("分组_规模", ["(1)\n大企业", "(2)\n小企业"]),
                      ("分组_区域", ["(1)\n东部", "(2)\n中西部"])]:
        ms = [regress(df[df[g] == lab.split("\n")[1]], Y_MAIN, WINSOR_Y)
              for lab in labels]
        out[f"异质性_{g}"] = {"cols": labels, "models": ms, "ctrl": [True, True],
                             "title": f"表  异质性检验：按{g.replace('分组_','')}分组"}

    # 机制检验 X→M：(1)不加控制 (2)加控制，被解释变量换成机制变量 M
    m1 = _reg_no_ctrl(df, MEDIATOR, WINSOR_M)
    m2 = regress(df, MEDIATOR, WINSOR_M)
    out["机制检验"] = {"cols": ["(1)\n机制M", "(2)\n加控制"],
                       "models": [m1, m2], "ctrl": [False, True],
                       "title": "表  机制检验（第一步）：政策 X → 机制变量 M"}
    return out


def _reg_no_ctrl(df_sub, y, winsor=False):
    """只放 X 的精简回归（表第1列常用）。"""
    d = df_sub[["stkcd", "year", X, y]].copy()
    if winsor:
        d[y] = d[y].clip(d[y].quantile(0.01), d[y].quantile(0.99))
    d = d.dropna().set_index(["stkcd", "year"])
    if len(d) < 50 or d[X].nunique() < 2:
        return None
    try:
        res = PanelOLS(d[y], d[[X]], entity_effects=True, time_effects=True
                       ).fit(cov_type="clustered", cluster_entity=True)
    except Exception:
        return None
    return {"b": float(res.params[X]), "t": float(res.tstats[X]),
            "p": float(res.pvalues[X]), "n": int(res.nobs),
            "r2": float(res.rsquared_within)}


def fmt(m, key):
    if m is None:
        return "—"
    if key == "b":
        return f"{m['b']:.4f}{stars(m['p'])}"
    if key == "t":
        return f"({m['t']:.2f})"
    if key == "n":
        return f"{m['n']:,}"
    if key == "r2":
        return f"{m['r2']:.4f}"
    return ""


def table_rows(spec):
    """把一组模型转成三线表的行（每个模型两行：系数 + t值）。"""
    ms = spec["models"]
    rows = [
        [X] + [fmt(m, "b") for m in ms],
        [""] + [fmt(m, "t") for m in ms],
        ["控制变量"] + [("控制" if c else "不控制") for c in spec["ctrl"]],
        ["企业固定效应"] + ["是"] * len(ms),
        ["年份固定效应"] + ["是"] * len(ms),
        ["N"] + [fmt(m, "n") for m in ms],
        ["R²(within)"] + [fmt(m, "r2") for m in ms],
    ]
    return rows


def write_text_tables(all_specs):
    """生成可直接贴进论文/作业的文本版三线表。"""
    lines = []
    for key, spec in all_specs.items():
        cols = [c.replace("\n", " ") for c in spec["cols"]]
        rows = table_rows(spec)
        width = 20
        cw = 16
        sep_top = "═" * (width + cw * len(cols))
        sep_mid = "─" * (width + cw * len(cols))
        lines.append(spec["title"])
        lines.append(sep_top)
        lines.append("".ljust(width) + "".join(c.center(cw) for c in cols))
        lines.append(sep_mid)
        for r in rows:
            lines.append(str(r[0]).ljust(width) + "".join(str(x).center(cw) for x in r[1:]))
        lines.append(sep_top)
        lines.append("注：*** p<0.01, ** p<0.05, * p<0.1；括号内为 t 值，标准误在企业层面聚类。")
        lines.append("")
    txt = "\n".join(lines)
    with open(OUT / "step12_三线表_文本.txt", "w", encoding="utf-8-sig") as f:
        f.write(txt)
    return txt


def write_excel_tables(all_specs):
    """生成带三条横线的 Excel 三线表，每张表一个 sheet。"""
    wb = Workbook()
    wb.remove(wb.active)
    thin = Side(style="medium", color="000000")
    for key, spec in all_specs.items():
        ws = wb.create_sheet(title=key[:31])
        cols = spec["cols"]
        rows = table_rows(spec)

        # 标题行
        ws.cell(1, 1, spec["title"])
        ws.cell(1, 1).font = Font(bold=True, size=11)
        # 表头行（列标题）
        ws.cell(3, 1, "变量")
        for j, c in enumerate(cols, start=2):
            cell = ws.cell(3, j, c.replace("\n", " "))
            cell.alignment = Alignment(horizontal="center", wrap_text=True)
        # 顶线 + 表头线
        for j in range(1, len(cols) + 2):
            ws.cell(1, j).border = Border(top=thin)
            ws.cell(3, j).border = Border(bottom=thin)
        # 数据行
        for i, r in enumerate(rows, start=4):
            for j, v in enumerate(r, start=1):
                cell = ws.cell(i, j, v)
                if j > 1:
                    cell.alignment = Alignment(horizontal="center")
        # 底线
        last = 3 + len(rows)
        for j in range(1, len(cols) + 2):
            ws.cell(last, j).border = Border(bottom=thin)
        # 注释
        ws.cell(last + 1, 1,
                "注：*** p<0.01, ** p<0.05, * p<0.1；括号内为 t 值，标准误在企业层面聚类。")
        ws.column_dimensions["A"].width = 20
        for j in range(2, len(cols) + 2):
            ws.column_dimensions[chr(64 + j)].width = 16
    wb.save(OUT / "step12_异质性机制_三线表.xlsx")


def main():
    df = load()
    print(f"读入匹配成功样本 {len(df):,} 行")
    df, panel, med = make_groups(df)
    print(f"事前规模中位数 = {med:.2f}")

    # 保存分组变量（企业层面对照表 + 合并后的完整数据）
    panel.to_csv(OUT / "step12_企业分组变量对照表.csv", index=False, encoding="utf-8-sig")
    keep = ["stkcd", "year", X, Y_MAIN, MEDIATOR,
            "分组_所有制", "分组_规模", "分组_区域"] + CONTROLS
    df[keep].to_stata(OUT / "step12_含分组变量.dta", write_index=False, version=118)
    print("已保存：分组变量对照表.csv、含分组变量.dta")

    # 跑所有回归 + 出三线表
    specs = build_models(df)
    txt = write_text_tables(specs)
    write_excel_tables(specs)
    print("\n" + txt)

    # 打印关键系数速览
    print("=== 关键系数速览（真实数据，演示Y=供应链稳定性）===")
    for key, spec in specs.items():
        bs = [fmt(m, "b") if m else "—" for m in spec["models"]]
        print(f"  {key:<16} X系数: {bs}")


if __name__ == "__main__":
    main()
