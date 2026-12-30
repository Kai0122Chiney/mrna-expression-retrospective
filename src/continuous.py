"""第五步。连续值预测不再排除中间组。使用同一套特征与同一个预先指定的 SVR。"""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from sources import OUT
from evaluate import SEED, score, cross_validate


def load_all(species):
    table = pd.read_csv(OUT / f"{species}_labels.csv", keep_default_na=False, index_col="gene")
    with np.load(OUT / f"{species}_features.npz", allow_pickle=False) as features:
        order = pd.Index(features["genes"]).get_indexer(table.index)
        if (order < 0).any():
            raise ValueError("特征与标签不匹配")
        return table, features["X"][order]


def metrics(y, pred):
    r = float(pearsonr(y, pred).statistic)
    return {"Pearson_r": r, "Pearson_squared": r*r, "R2": float(r2_score(y, pred)),
            "Spearman": float(spearmanr(y, pred).statistic)}


def main(repeats):
    h, x = load_all("human")
    m, mx = load_all("mouse")
    y = h.scaled_median_of_ratios.to_numpy()
    my = m.scaled_median_of_ratios.to_numpy()
    trials = []
    # 随机分折会影响结果。多轮时先逐轮算指标，再平均，不挑最好的一轮。
    result = pd.DataFrame({"target": y}, index=h.index)
    for i in range(repeats):
        folds = list(KFold(n_splits=10, shuffle=True, random_state=SEED+i).split(x))
        pred = cross_validate("SVR", x, y, folds)
        result[f"prediction_{i+1}"] = pred
        trials.append(metrics(y, pred))
        print("human", i+1, trials[-1], flush=True)
    result.to_csv(OUT / "human_continuous.csv")
    # 全人类样本训练的最终模型与分折无关，跨物种只需评估一次。
    mp = score("SVR", x, y, mx)
    pd.DataFrame({"target": my, "prediction": mp}, index=m.index).to_csv(OUT / "mouse_continuous.csv")
    summary = {"repeats": repeats, "human_mean": pd.DataFrame(trials).mean().to_dict(),
               "human_runs": trials, "mouse": metrics(my, mp)}
    print("mouse", summary["mouse"])
    (OUT / "continuous.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("至少运行一次")
    with threadpool_limits(limits=1):
        main(args.repeats)
