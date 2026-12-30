"""额外对照。先完成 history.py 的 paper 运行，要求 human.csv 有 rank 列。"""
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from evaluate import splits, groups, cross_validate


def run(folder):
    human = pd.read_csv(folder/"human.csv", keep_default_na=False)
    mouse = pd.read_csv(folder/"paper_mouse.csv", keep_default_na=False)
    with np.load(folder/"paper.npz") as data:
        np.testing.assert_array_equal(human.gene, data["genes"])
        np.testing.assert_array_equal(mouse.gene, data["mgenes"])
        x, y = data["x"], data["y"]
    # 旧排名也在 0 至 1 之间，但同一个数字代表的意义不同。
    label = groups(human["rank"].to_numpy(float), "human")
    use = label >= 0
    score = cross_validate("SVR", x[use], label[use], splits(label[use]))
    out = dict(rank_counts=np.bincount(label[use]).tolist(),
               rank_auc=float(roc_auc_score(label[use], score)),
               changed=int((label != groups(y, "human")).sum()))
    # 只改小鼠入组范围，复用已有的两套分数。
    extremes = groups(mouse.archived.to_numpy(float), "human")
    active = extremes >= 0
    out["mouse_extreme_counts"] = np.bincount(extremes[active]).tolist()
    for name in ("class_score", "reg_score"):
        out["mouse_extreme_"+name] = float(roc_auc_score(extremes[active], mouse[name][active]))
    print(out)
    (folder/"comparison.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().folder)
