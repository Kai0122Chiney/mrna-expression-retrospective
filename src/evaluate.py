"""第四步。用人类数据做十折验证，最后用全部入组的人类数据训练 SVR，给小鼠打分。"""
import json
import numpy as np
import pandas as pd
from scipy.stats import boxcox, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from sources import OUT

SEED = 20261214


def groups(y, species):
    # 缺失/未入组为 -1。人类去掉中间区域，小鼠按 0.55 严格切开。
    if species == "human":
        return np.select([y <= .45, y >= .65], [0, 1], default=-1)
    return np.select([y < .55, y > .55], [0, 1], default=-1)


def load_group(species):
    frame = pd.read_csv(OUT / f"{species}_paired.csv", index_col="gene",
                        keep_default_na=False, na_values=[""])
    with np.load(OUT / f"{species}_features.npz", allow_pickle=False) as data:
        frame = frame.loc[data["genes"]].copy()
        X, lengths = data["X"], data["lengths"]
    if not frame.index.is_unique or X.shape != (len(frame), 301) or not np.isfinite(X).all():
        raise ValueError("基因或特征矩阵异常")
    valid = frame.median_of_ratios.gt(0) & np.isfinite(frame.median_of_ratios)
    frame = frame[valid].copy()
    info = {"usable": len(frame)}
    for col in ["median_of_ratios", "ratio_of_means", "inverse_rna"]:
        # 这是对论文的假设性还原。按物种整体定义标签，与训练折内的 X 缩放分开。
        # 目标来自本队列的分布，所以不能把这个分组阈值直接用于未来单个样本。
        b, lam = boxcox(frame[col].to_numpy())
        scaled = (b - b.min()) / np.ptp(b)
        frame[f"scaled_{col}"] = scaled
        frame[f"class_{col}"] = groups(scaled, species)
        info[col] = dict(boxcox_lambda=float(lam), scaled_mean=float(scaled.mean()),
                         rho_inverse_rna=float(spearmanr(frame[col], frame.inverse_rna).statistic),
                         low=int((groups(scaled, species) == 0).sum()),
                         high=int((groups(scaled, species) == 1).sum()))
    frame.to_csv(OUT / f"{species}_labels.csv")
    chosen = frame.class_median_of_ratios.to_numpy() >= 0
    y = frame.class_median_of_ratios.to_numpy()[chosen]
    info["entered"] = int(chosen.sum())
    info["changed_group_with_ratio_of_means"] = int(
        (frame.class_median_of_ratios != frame.class_ratio_of_means).sum())
    # 分母直接参与标签的构造，仅用于诊断，永远不喂给机器学习模型。
    info["denominator_diagnostic_auc"] = float(roc_auc_score(y, frame.inverse_rna.to_numpy()[chosen]))
    return frame.index[chosen], X[valid.to_numpy()][chosen], lengths[valid.to_numpy()][chosen], y, info


def model(name):
    if name == "SVR":
        # 论文没有写核函数。先显式保留 sklearn 默认 RBF，此时 degree 不生效。
        estimator = SVR(C=5, kernel="rbf", degree=5)
    elif name == "LR":
        estimator = LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                                       max_iter=5000, random_state=SEED)
    elif name == "RF":
        estimator = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2)
    elif name == "KNN":
        estimator = KNeighborsClassifier(n_neighbors=100)
    else:
        raise ValueError(name)
    return make_pipeline(MinMaxScaler(), estimator)


def score(name, train_x, train_y, test_x):
    pipe = model(name).fit(train_x, train_y)
    # AUC 使用连续得分。SVR 的输出不是概率，也无需裁剪到 0 到 1。
    if name == "SVR":
        return pipe.predict(test_x)
    return pipe.predict_proba(test_x)[:, 1]


def cross_validate(name, X, y, folds):
    predictions = np.full(len(y), np.nan)
    for train, test in folds:
        predictions[test] = score(name, X[train], y[train], X[test])
    if np.isnan(predictions).any():
        raise ValueError("存在未获得折外预测的样本")
    return predictions


def splits(y):
    return list(StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def main():
    genes, x, lengths, y, human = load_group("human")
    mgenes, mx, _, my, mouse = load_group("mouse")
    result = {"seed": SEED, "features": x.shape[1], "human": human, "mouse": mouse}
    folds = splits(y)
    scores = pd.DataFrame({"gene": genes, "label": y, "fold": 0})
    for i, (_, test) in enumerate(folds, 1):
        scores.loc[test, "fold"] = i
    human["oof_auc"] = {}
    for key in ("SVR", "LR", "RF", "KNN", "length_only", "shuffled"):
        method = key if key in ("LR", "RF", "KNN") else "SVR"
        data = lengths if key == "length_only" else x
        labels = y
        if key == "shuffled":
            # 从头分层，评价打乱后的标签。不要拿真实标签评价这个负对照。
            labels = np.random.default_rng(SEED).permutation(y)
            scores["shuffled_label"] = labels
            folds = splits(labels)
            for i, (_, test) in enumerate(folds, 1):
                scores.loc[test, "shuffled_fold"] = i
        scores[key] = cross_validate(method, data, labels, folds)
        human["oof_auc"][key] = float(roc_auc_score(labels, scores[key]))
        print(key, human["oof_auc"][key], flush=True)
    scores.to_csv(OUT / "human_predictions.csv", index=False)
    prediction = score("SVR", x, y, mx)
    mouse["external_auc"] = float(roc_auc_score(my, prediction))
    print("mouse", mouse["external_auc"], flush=True)
    pd.DataFrame({"gene": mgenes, "label": my, "SVR": prediction}).to_csv(
        OUT / "mouse_predictions.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
