"""第二步。从公开注释读取代表转录本，将每条转录本拆成前段、编码区、后段。"""
from collections import defaultdict
import gzip
import re

import pandas as pd

from sources import RAW, OUT, ensure

MANE = "MANE.GRCh38.v1.1."


def fasta(path):
    """FASTA 的 > 行是名字，后面一行或多行是同一条序列。"""
    name, parts = None, []
    with gzip.open(RAW / path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts).upper()
                name, parts = line[1:].strip(), []
            else:
                parts.append(line.strip())
    if name is not None:
        yield name, "".join(parts).upper()


def spans(exons, coding, strand):
    """GFF 两端都计数。负链的转录起点在较大的基因组坐标一侧。"""
    left = min(a for a, b in coding)
    right = max(b for a, b in coding)
    before = sum(max(0, min(b, left-1) - a + 1) for a, b in exons)
    after = sum(max(0, b - max(a, right+1) + 1) for a, b in exons)
    size = sum(b-a+1 for a, b in coding)
    if before + size + after != sum(b-a+1 for a, b in exons):
        return None
    return (before, size, after) if strand == "+" else (after, size, before)


def human_genes(genes):
    t = pd.read_csv(RAW / (MANE + "summary.txt.gz"), sep="\t", keep_default_na=False)
    selected = t[(t.MANE_status == "MANE Select") & t.symbol.isin(genes)]
    mapping = dict(zip(selected.RefSeq_nuc, selected.symbol))
    exons, coding, strand = defaultdict(list), defaultdict(list), {}
    with gzip.open(RAW / (MANE + "refseq_genomic.gff.gz"), "rt") as gff:
        for line in gff:
            if line.startswith("#"):
                continue
            f = line.rstrip().split("\t")
            if f[2] not in {"exon", "CDS"}:
                continue
            acc = f[8].split("Parent=rna-")[-1].split(";")[0]
            if acc in mapping:
                strand[acc] = f[6]
                group = exons if f[2] == "exon" else coding
                group[acc].append((int(f[3]), int(f[4])))
    for header, seq in fasta(MANE + "refseq_rna.fna.gz"):
        acc = header.split()[0]
        if acc in mapping and exons[acc] and coding[acc]:
            yield mapping[acc], acc, seq, spans(exons[acc], coding[acc], strand[acc])


def mouse_genes(genes):
    # 用注释文件自带的代表性标记，避免在看到结果之后挑一条表现好的序列。
    selected = set()
    with gzip.open(RAW / "gencode.vM32.annotation.gtf.gz", "rt") as f:
        for line in f:
            if '\ttranscript\t' in line and 'tag "Ensembl_canonical"' in line:
                selected.add(line.split('transcript_id "')[1].split('"')[0])
    for header, seq in fasta("gencode.vM32.pc_transcripts.fa.gz"):
        parts = header.split("|")
        acc, gene = parts[0], parts[5]
        if acc in selected and gene in genes:
            hits = re.findall(r"\|CDS:(\d+)-(\d+)\|", header)
            lengths = None
            if len(hits) == 1:
                start, end = map(int, hits[0])
                lengths = (start-1, end-start+1, len(seq)-end)
            yield gene, acc, seq, lengths


def inspect(seq, lengths):
    if not lengths or min(lengths) < 0 or sum(lengths) != len(seq):
        return "annotation_mismatch"
    if not set(seq) <= set("ACGT"):
        return "non_acgt"
    if min(lengths) == 0:
        return "missing_region"
    return "ok"


def select(species, genes):
    by_gene = defaultdict(list)
    reader = human_genes if species == "human" else mouse_genes
    for gene, acc, seq, sizes in reader(set(genes)):
        by_gene[gene].append((acc, seq, sizes))
    records, passed = [], {}
    for gene in genes:
        hits = by_gene[gene]
        if len(hits) != 1:
            records.append((gene, "", "ambiguous" if hits else "unmapped", None, None, None))
            continue
        acc, seq, sizes = hits[0]
        reason = inspect(seq, sizes)
        records.append((gene, acc, reason, *(sizes or (None, None, None))))
        if reason == "ok":
            a, c, b = sizes
            # 模拟论文 UCSC 格式，两个 UTR 小写，中间 CDS 大写。
            passed[gene] = seq[:a].lower() + seq[a:a+c] + seq[a+c:].lower()
    table = pd.DataFrame(records, columns=["gene", "transcript", "status", "utr5", "cds", "utr3"])
    table.to_csv(OUT / f"{species}_selection.csv", index=False)
    with (OUT / f"{species}_sequences.fa").open("w", encoding="ascii") as f:
        for gene, seq in passed.items():
            f.write(f">{gene}\n{seq}\n")
    print(species, table.status.value_counts().to_dict())


if __name__ == "__main__":
    ensure()
    for species in ("human", "mouse"):
        names = pd.read_csv(OUT / f"{species}_paired.csv", keep_default_na=False)["gene"]
        select(species, names)
