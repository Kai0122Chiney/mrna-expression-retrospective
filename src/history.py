"""V2 uses local tables only. See README for the exact input contract."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import boxcox, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from features import COMPLEMENT, vocabulary, windows
from evaluate import SEED, groups, splits, cross_validate, score
from continuous import metrics


def transform(x):
    """复原假设。先在该队列的正值上拟合 Box-Cox，再缩放至 0 至 1。"""
    b, lam = boxcox(np.asarray(x, float))
    return (b-b.min())/np.ptp(b), float(lam)


def matrix(frame, lookup, mode):
    # paper 对应文字描述。early 是从早期三联词处理外推到三段的敏感性分析。
    features = []
    for row in frame.itertuples():
        blocks = []
        for s, k in zip([row.left, row.coding, row.right], [3, 8, 3]):
            s = s.upper()
            if mode == "paper":
                idx = windows(s.translate(COMPLEMENT), k)
            else:
                idx = windows(s, k)[:-1]
            blocks.append(lookup[k][idx].sum(axis=0, dtype=np.float64))
        cds = row.coding.upper()
        gc = 100 * (cds.count("C")+cds.count("G")) / len(cds)
        features.append(np.r_[*blocks, gc])
    return np.stack(features)


def trial(task):
    folder, mode, i = task
    with threadpool_limits(limits=1):
        with np.load(folder / (mode+".npz")) as data:
            x, y = data["x"], data["y"]
        folds = list(KFold(10, shuffle=True, random_state=SEED+i).split(x))
        pred = cross_validate("SVR", x, y, folds)
        np.save(folder/f"{mode}_continuous_{i}.npy", pred)
        return metrics(y, pred)


def main(folder, repeats, workers, mode):
    h = pd.read_csv(folder/"human.csv", keep_default_na=False)
    m = pd.read_csv(folder/"mouse.csv", keep_default_na=False)
    # 分母为零的条目不应因已有标准化值就自动入组。
    valid = (pd.to_numeric(m.ratio, errors="coerce") > 0) & (m.denominator > 0)
    m = m.loc[valid].copy()
    m["ratio"] = m.ratio.astype(float)
    for frame in (h, m):
        if not frame.gene.is_unique or not all(frame[c].str.fullmatch("[acgtACGT]+").all()
                                                for c in ("left", "coding", "right")):
            raise ValueError("输入必须按基因唯一对齐，并提供未经填充的三个区段")
    y, lam = transform(h.ratio)
    my = m.archived_y.to_numpy(float)
    lookup = vocabulary()
    if mode == "early":
        lookup = {k: v.astype(float).round(6) for k,v in lookup.items()}
    x, mx = matrix(h, lookup, mode), matrix(m, lookup, mode)
    result = dict(mode=mode, seed=SEED, human=len(h), mouse=len(m), features=x.shape[1],
                  lambda_h=lam, mean_h=float(y.mean()), mean_m=float(my.mean()),
                  human_rho_inverse=float(spearmanr(y, 1/h.denominator).statistic))
    np.savez(folder/(mode+".npz"), x=x, y=y, mx=mx, my=my,
             genes=h.gene.to_numpy(str), mgenes=m.gene.to_numpy(str))
    labels, mlabels = groups(y,"human"), groups(my,"mouse")
    active = labels >= 0
    bx, by = x[active], labels[active]
    result.update(human_counts=np.bincount(by).tolist(),
                  mouse_counts=np.bincount(mlabels[mlabels>=0]).tolist(),
                  denominator_auc=float(roc_auc_score(by,1/h.denominator.to_numpy()[active])))
    print(result, flush=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(trial, (folder, mode, i)) for i in range(repeats)]
        result["auc"] = {}
        store = pd.DataFrame({"gene":h.gene[active].values, "label":by})
        for key in (["SVR","LR","RF","KNN","shuffled"] if mode=="paper" else ["SVR"]):
            yy = np.random.default_rng(SEED).permutation(by) if key=="shuffled" else by
            if key=="shuffled":
                store["shuffled_label"] = yy
            pred = cross_validate("SVR" if key=="shuffled" else key, bx, yy, splits(yy))
            result["auc"][key] = float(roc_auc_score(yy,pred))
            store[key] = pred
            print(key, result["auc"][key], flush=True)
        store.to_csv(folder/f"{mode}_oof.csv", index=False)
        # 唯一一次跨物种预测。对同一组预测改用同期比值重新打标签。
        pred_m = score("SVR", bx, by, mx)
        cont_m = score("SVR", x, y, mx)
        result["mouse_continuous"] = metrics(my,cont_m)
        diagnostics = pd.DataFrame({"gene":m.gene, "archived":my, "class_score":pred_m, "reg_score":cont_m})
        def compare(target):
            group = groups(target, "mouse")
            mask = group >= 0
            return {"auc":float(roc_auc_score(group[mask],pred_m[mask])),
                    "n_high": int((group==1).sum()), "n_low":int((group==0).sum()),
                    "changed":int((group!=mlabels).sum())}
        result["mouse"] = compare(my)
        if "matched" in m:
            matched = m.matched.to_numpy(float)
            alt, _ = transform(matched)
            current, _ = transform(m.ratio)
            # 这个比较的两组分别重拟合变换，另报原始比值之差。
            result["matched"] = compare(alt)
            result["refit_extreme"] = compare(current)
            result["raw_ratio_inflation"] = dict(
                above=int((m.ratio > matched*(1+1e-5)).sum()),
                median=float(np.median(m.ratio/matched)),
                p90=float(np.quantile(m.ratio/matched,.9)),
                rho=float(spearmanr(m.ratio,matched).statistic))
            diagnostics["matched_scaled"] = alt
        diagnostics.to_csv(folder/f"{mode}_mouse.csv",index=False)
        print(result["mouse"],result["mouse_continuous"],flush=True)
        trials = [j.result() for j in jobs]
    result["human_trials"] = trials
    result["human_continuous"] = pd.DataFrame(trials).mean().to_dict()
    print(result["human_continuous"],flush=True)
    (folder/f"{mode}.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--mode",choices=["paper","early"],default="paper")
    parser.add_argument("--repeats",type=int,default=10)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with threadpool_limits(limits=1):
        main(args.folder,args.repeats,args.workers,args.mode)
