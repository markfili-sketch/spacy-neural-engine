"""Downloads the public datasets used by run_external.py (nothing is redistributed)."""

import gzip
import sys
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/"
FILES = {
    "en.json": "rajpurkar/SQuAD-explorer/master/dataset/train-v1.1.json",
    "it.json": "crux82/squad-it/master/SQuAD_it-train.json.gz",
    "zh.json": "ymcui/cmrc2018/master/squad-style-data/cmrc2018_train.json",
    "zh_dev.json": "ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json",
    "pud_en.conllu": "UniversalDependencies/UD_English-PUD/master/en_pud-ud-test.conllu",
    "pud_it.conllu": "UniversalDependencies/UD_Italian-PUD/master/it_pud-ud-test.conllu",
    "pud_zh.conllu": "UniversalDependencies/UD_Chinese-PUD/master/zh_pud-ud-test.conllu",
    "gsd_zh.conllu": "UniversalDependencies/UD_Chinese-GSDSimp/master/zh_gsdsimp-ud-test.conllu",
}


def main(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        if (target / name).exists():
            continue
        with urllib.request.urlopen(RAW + path, timeout=120) as response:
            data = response.read()
        (target / name).write_bytes(gzip.decompress(data) if path.endswith(".gz") else data)
        print(name, (target / name).stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "external_data"))
