"""从逐条折外预测重新计算指标，并比较小鼠的两种打分方法。只输出汇总。"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import boxcox
from scipy.stats import boxcox as fit_boxcox
from sklearn.metrics import roc_auc_score
from history import transform
from evaluate import groups
from continuous import metrics


def check(folder, mode):
    result = json.loads((folder/f"{mode}.json").read_text(encoding="utf8"))
    with np.load(folder/f"{mode}.npz") as data:
        y, my = data["y"], data["my"]
        genes, mgenes = data["genes"], data["mgenes"]
    human = pd.read_csv(folder/f"{mode}_oof.csv", keep_default_na=False)
    mouse = pd.read_csv(folder/f"{mode}_mouse.csv", keep_default_na=False)
    cls = groups(y, "human")
    np.testing.assert_array_equal(human.gene, genes[cls >= 0])
    np.testing.assert_array_equal(human.label, cls[cls >= 0])
    np.testing.assert_array_equal(mouse.gene, mgenes)
    np.testing.assert_allclose(mouse.archived, my)
    for name, value in result["auc"].items():
        target = human.shuffled_label if name == "shuffled" else human.label
        np.testing.assert_allclose(roc_auc_score(target, human[name]), value)
    for i, expected in enumerate(result["human_trials"]):
        scores = np.load(folder/f"{mode}_continuous_{i}.npy")
        for k, v in metrics(y, scores).items():
            np.testing.assert_allclose(v, expected[k])
    for k, v in metrics(my, mouse.reg_score).items():
        np.testing.assert_allclose(v, result["mouse_continuous"][k])
    label = groups(my, "mouse")
    def auc(label, score):
        use = label >= 0
        return float(roc_auc_score(label[use], score[use]))
    np.testing.assert_allclose(auc(label, mouse.class_score), result["mouse"]["auc"])
    report = {"n_mouse": len(my), "trials": len(result["human_trials"])}
    for name in ["class_score", "reg_score"]:
        score = mouse[name].to_numpy()
        report[name] = dict(auc=auc(label, score),
                            high_iqr=np.quantile(score[label == 1], [.25, .5, .75]).tolist(),
                            low_iqr=np.quantile(score[label == 0], [.25, .5, .75]).tolist())
    table = pd.read_csv(folder/"mouse.csv", keep_default_na=False).set_index("gene").loc[mgenes]
    if "matched" in table:
        # 固定跨期比值拟合出的变换，再将它原样用于同期比值。不要截断超界值。
        raw = table.ratio.to_numpy(float)
        matched = table.matched.to_numpy(float)
        b, lam = fit_boxcox(raw)
        extreme = groups((b-b.min())/np.ptp(b), "mouse")
        same = groups((boxcox(matched, lam)-b.min())/np.ptp(b), "mouse")
        refit = groups(transform(matched)[0], "mouse")
        np.testing.assert_allclose(auc(extreme, mouse.class_score), result["refit_extreme"]["auc"])
        np.testing.assert_allclose(auc(refit, mouse.class_score), result["matched"]["auc"])
        report["common_scale"] = dict(lambda_extreme=float(lam),
                                      changed=int((same != extreme).sum()),
                                      same_high=int((same == 1).sum()),
                                      same_auc=auc(same, mouse.class_score),
                                      extreme_auc=auc(extreme, mouse.class_score))
    print(json.dumps(report, indent=2))
    (folder/f"{mode}_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=["paper", "early"], default="paper")
    args = parser.parse_args()
    check(args.folder, args.mode)
