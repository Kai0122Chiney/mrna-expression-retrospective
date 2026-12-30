"""管理公开输入。已有文件的内容若改变，先报错，不悄悄覆盖历史数据。"""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "local/raw"
OUT = ROOT / "local/tables"
FILES = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))


def ensure(online=False):
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, info in FILES.items():
        path = RAW / name
        if not path.exists():
            if not online:
                raise FileNotFoundError(f"{name} 缺失。先运行 python sources.py 下载公开资料。")
            print("下载", name, flush=True)
            with urlopen(Request(info["url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=180) as r:
                data = r.read(150_000_000)
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError(f"{name} 下载内容与记录不符。请检查来源是否更新。")
            path.write_bytes(data)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"{name} 本地文件与记录不符。请保留原件并核查。")


if __name__ == "__main__":
    ensure(online=True)
    print("公开输入文件数量及校验状态", len(FILES), "全部通过")
