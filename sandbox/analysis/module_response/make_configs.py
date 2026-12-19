"""FT による変化から、移植するセルの設定ファイルを作る (ADR-0045)。

`measure.py` の記録を読み、グループ (固有名詞・接続詞・格助詞) ごと、合計の割合 (`--shares`)
ごとに、選んだセルの設定ファイルと、同じ数のヘッドと FFN を無作為に選んだ対照の設定ファイルを
`configs/<name>.yaml` に書く。対照の名前には `--seed` のシードを付け、シードごとに別の
ファイルにする。固有名詞は、人名・地名・固有名詞一般のペアを合わせて d を求める。

`--combine <name> <設定ファイル>...` を付けると、記録は読まず、設定ファイルのセルを合わせた
設定ファイルを 1 つ書く。

    PYTHONPATH=sandbox uv run python -m analysis.module_response.make_configs --seed 1
    PYTHONPATH=sandbox uv run python -m analysis.module_response.make_configs \\
        --combine proper-noun_p25+conjunction_p25 \\
        sandbox/analysis/module_response/configs/proper-noun_p25.yaml \\
        sandbox/analysis/module_response/configs/conjunction_p25.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from analysis.module_response.configs import (
    combine,
    pooled_change,
    random_like,
    random_name,
    select_by_share,
    write_config,
)
from analysis.module_response.measure import RESPONSES
from analysis.module_swap.cells import check_name

CONFIGS = Path(__file__).parent / "configs"
GROUPS = {
    "proper-noun": ("noun_person", "noun_place", "noun_proper"),
    "conjunction": ("conjunction",),
    "case-particle": ("case_particle",),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shares", type=int, nargs="+", default=[25, 50, 75])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--combine", nargs="+", metavar=("NAME", "CONFIG"))
    args = parser.parse_args()

    if args.combine:
        if len(args.combine) < 3:
            parser.error("--combine には、名前と 2 つ以上の設定ファイルを指定してください。")
        name, *paths = args.combine
        try:
            check_name(name)
        except ValueError as error:
            parser.error(str(error))
        cells = combine(
            *(yaml.safe_load(Path(p).read_text(encoding="utf-8"))["cells"] for p in paths)
        )
        write_config(CONFIGS / f"{name}.yaml", name, cells)
        print(f"{name}: {len(cells)} セル")
        return

    for share in args.shares:
        if not 0 < share <= 100:
            parser.error(f"--shares の {share} は使えません。1〜100 の整数を指定してください。")
    for group, names in GROUPS.items():
        records = [np.load(RESPONSES / f"{name}.npz") for name in names]
        change = pooled_change([r["raw"] for r in records], [r["dpr"] for r in records])
        layers, cells_per_layer = change.shape
        for share in args.shares:
            chosen = select_by_share(change, share / 100)
            control = random_like(chosen, layers=layers, heads=cells_per_layer - 1, seed=args.seed)
            for name, cells in (
                (f"{group}_p{share}", chosen),
                (random_name(group, share, args.seed), control),
            ):
                write_config(CONFIGS / f"{name}.yaml", name, cells)
            heads = sum(cell["module"] == "head" for cell in chosen)
            print(
                f"{group}_p{share}: {len(chosen)} セル (ヘッド {heads}、FFN {len(chosen) - heads})"
            )


if __name__ == "__main__":
    main()
