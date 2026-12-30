"""跟踪一个基因的去向。示例 python trace.py AATF 或 python trace.py Sgip1 --mouse。"""
import argparse
import csv
import math
from sources import OUT

REASONS = {"unmapped": "未找到匹配的代表转录本", "missing_region": "缺少完整的三段",
           "ambiguous": "匹配了多个转录本", "non_acgt": "含非标准字符",
           "annotation_mismatch": "长度或注释不一致"}
LABELS = {"-1": "中间组，不进入二分类", "0": "低比值组", "1": "高比值组"}


def trace(gene, species):
    def find(name):
        with (OUT / f"{species}_{name}.csv").open(encoding="utf-8", newline="") as f:
            return next((row for row in csv.DictReader(f) if row["gene"] == gene), None)

    print(f"\n{gene}  /  {species}")
    raw = find("observations")
    if not raw:
        print("两个表达表都没有这个名字，注意区分大小写。")
        return
    pair = find("paired")
    if not pair:
        print("未配对。蛋白表存在", raw["has_protein"], "RNA 表存在", raw["has_rna"])
        return
    print("① 有效配对数", pair["valid_pairs"])
    # 演示一条原始记录。中位数使用所有有效记录，并非只取这一个。
    for col in raw:
        if col.endswith("_rna") and col != "has_rna" and float(raw[col]) > 0:
            sample = col[:-4]
            p, r = float(raw[sample+"_protein"]), float(raw[col])
            value = math.exp2(p) if species == "human" else p
            print(f"   例如 {sample}，蛋白表值 {p:.4f}，换算后 {value:.4f} ÷ RNA {r:.4f} = {value/r:.4f}")
            break
    seq = find("selection")
    if seq["status"] != "ok":
        print("② 筛除原因", REASONS[seq["status"]])
        return
    print("② 转录本", seq["transcript"], "三个区段的长度", *(int(float(seq[k])) for k in ("utr5", "cds", "utr3")))
    label = find("labels")
    if not label:
        print("③ 缺少有效正比值，不参与训练。")
        return
    for col, text in [("median_of_ratios", "③ 逐对相除后取中位数"), ("ratio_of_means", "   改成两边先求均值再相除")]:
        print(f"{text} {float(label[col]):.5f} → 缩放后 {float(label['scaled_'+col]):.5f} → {LABELS[label['class_'+col]]}")
    pred = find("predictions")
    if pred:
        source = "人类第 " + pred["fold"] + " 折的留出样本" if species == "human" else "小鼠外部验证样本"
        print(f"④ {source}，SVR 得分 {float(pred['SVR']):.4f}。这是排序分数，不能当成概率。")
    else:
        print("④ 该基因只进入连续值分析。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gene", nargs="*", default=["A2M", "A1BG", "AATF"])
    parser.add_argument("--mouse", action="store_true")
    args = parser.parse_args()
    for item in args.gene:
        trace(item, "mouse" if args.mouse else "human")
