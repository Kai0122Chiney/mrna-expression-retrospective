"""第三步。将不等长的转录本变为等长的数值行，只使用序列本身。"""
import re
import numpy as np
from sources import RAW, OUT, ensure, FILES

# 将 A/C/G/T 当成四进制的 0/1/2/3。先算每个滑动窗口的整数索引，再批量查表。
DIGITS = np.full(256, -1, dtype=np.int32)
DIGITS[list(b"ACGT")] = range(4)
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def windows(seq, k):
    """例如 ACGT 的两个连续三联词为 ACG 和 CGT，编号各为 6 和 27。"""
    if len(seq) < k:
        return np.empty(0, dtype=np.int32)
    bases = DIGITS[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    if (bases < 0).any():
        raise ValueError("序列含未识别字符")
    n = len(seq)-k+1
    pos = np.zeros(n, dtype=np.int32)
    for offset in range(k):
        pos = pos*4 + bases[offset:offset+n]
    return pos


def vocabulary():
    # 只读公开的纯文本词表，逐格检查 3-mer 和 8-mer 是否齐全。
    lookup = {k: np.full((4**k, 100), np.nan, np.float32) for k in (3, 8)}
    with (RAW / next(x for x in FILES if x.endswith(".w2v"))).open(encoding="ascii") as f:
        if next(f).split() != ["87360", "100"]:
            raise ValueError("请检查词向量文件版本")
        for line in f:
            word, text = line.split(" ", 1)
            k = len(word)
            if k in lookup:
                lookup[k][int(word.translate(str.maketrans("ACGT", "0123")), 4)] = np.fromstring(
                    text, sep=" ", dtype=np.float32)
    if any(not np.isfinite(x).all() for x in lookup.values()):
        raise ValueError("词表不完整")
    return lookup


def split(seq):
    result = re.fullmatch(r"([acgt]+)([ACGT]+)([acgt]+)", seq)
    if not result:
        raise ValueError("需要 小写 UTR + 大写 CDS + 小写 UTR")
    return tuple(x.upper() for x in result.groups())


def encode(seq, lookup):
    parts = split(seq)
    vectors = []
    for region, k in zip(parts, [3, 8, 3]):
        # §2.10.2 写的是“互补”，这里不倒序。短于窗口时对空集求和为零。
        indices = windows(region.translate(COMPLEMENT), k)
        vectors.append(lookup[k][indices].sum(axis=0, dtype=np.float64))
    cds = parts[1]
    gc = 100 * (cds.count("G") + cds.count("C")) / len(cds)
    # 论文还包括 CAI 与自由能，均未用占位值冒充。
    return np.concatenate([*vectors, [gc]])


def main():
    ensure()
    lookup = vocabulary()
    for species in ("human", "mouse"):
        ids, features, lengths = [], [], []
        with (OUT / f"{species}_sequences.fa").open(encoding="ascii") as f:
            for line in f:
                if not line.startswith(">"):
                    raise ValueError("本程序需要 transcripts.py 写出的每条序列单行格式")
                ids.append(line[1:].strip())
                seq = next(f).strip()
                features.append(encode(seq, lookup))
                lengths.append([len(x) for x in split(seq)])
        matrix = np.array(features)
        np.savez_compressed(OUT / f"{species}_features.npz", genes=ids, X=matrix, lengths=lengths)
        print(species, matrix.shape, "短于窗口的区段数", (np.array(lengths) < [3, 8, 3]).sum(axis=0))


if __name__ == "__main__":
    main()
