"""第一步。按基因名配对。保存原始观测，让任何汇总值都能追溯到各个样本。"""
import numpy as np
import pandas as pd

from sources import RAW, OUT, ensure


def get_table(n, sheet, header):
    # 名称只去除两端空格，不改大小写，不用模糊匹配。重复行需要人工核实。
    t = pd.read_excel(RAW / f"source{n}.xlsx", sheet_name=sheet, header=header,
                      keep_default_na=False)
    t.index = t.iloc[:, 0].astype(str).str.strip()
    t.index.name = "gene"
    if not t.index.is_unique or (t.index == "").any():
        raise ValueError(f"{sheet} 存在空白或重复名称")
    return t


def observations(species):
    if species == "human":
        protein = get_table(0, "ST4", 1).iloc[:, -27:]
        rna = get_table(1, "ST5", 1).iloc[:, -27:]
    else:
        protein = get_table(2, "union_all_protein_exp_cluster", 0).iloc[:, 1:7]
        rna = get_table(2, "union_all_mRNA_exp", 0)[[
            "Ave_Zygote", "Ave_2cell", "Ave_4cell", "Ave_8cell", "Ave_Morula", "Ave_Blastocyste"
        ]]
        rna.columns = ["zygote", "2-cell", "4-cell", "8-cell", "morula", "blastocyst"]
    if not protein.columns.equals(rna.columns) or not rna.columns.is_unique:
        raise ValueError("两表的样本或发育阶段不一致，禁止按位置直接配对。")
    return protein.astype(float), rna.astype(float)


def summarize(protein, rna, human):
    # 对人类，暂把校正后数值当成 log2 相对信号，再变回正值。
    # 这一步无法恢复绝对蛋白量，也没有证据表明原作者用了同一变换。
    p = np.exp2(protein) if human else protein
    if (not np.isfinite(p.values).all() or not np.isfinite(rna.values).all()
            or (rna.values < 0).any() or (p.values < 0).any()):
        raise ValueError("输入有无效观测")
    # 两种顺序结果可能很不一样。零分母不填入任意小数，记录有多少对有效。
    ratio = p.div(rna.where(rna > 0))
    avg = rna.mean(axis=1)
    return pd.DataFrame({
        "valid_pairs": ratio.count(axis=1),
        "protein_mean": p.mean(axis=1),
        "rna_mean": avg,
        "median_of_ratios": ratio.median(axis=1),
        "ratio_of_means": p.mean(axis=1) / avg.where(avg > 0),
        "inverse_rna": 1 / avg.where(avg > 0),
    })


def main():
    ensure()
    for species in ["human", "mouse"]:
        p, r = observations(species)
        joined = p.join(r, how="outer", lsuffix="_protein", rsuffix="_rna")
        joined["has_protein"] = joined.index.isin(p.index)
        joined["has_rna"] = joined.index.isin(r.index)
        joined.to_csv(OUT / f"{species}_observations.csv")
        common = p.index.intersection(r.index).sort_values()
        stats = summarize(p.loc[common], r.loc[common], species == "human")
        stats.to_csv(OUT / f"{species}_paired.csv")
        print(species, "蛋白 / RNA / 交集", len(p), len(r), len(common))
        print(stats.describe().round(4).to_string())


if __name__ == "__main__":
    main()
