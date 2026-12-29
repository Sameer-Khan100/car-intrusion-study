"""Each fabrication recording next to the masquerade recording made from it."""

import pandas as pd

from car_intrusion.modules.dataset.schemas import MASQUERADE, Recording

_SUFFIX = "_masquerade"
_KEY = ["method", "budget", "attack", "pair"]


def check_pairs(recordings: list[Recording]) -> int:
    """Confirm in the metadata that both halves of a pair describe the same attack."""
    named = {r.name: r for r in recordings}
    pairs = [(r, named[r.name.removesuffix(_SUFFIX)]) for r in recordings if r.group == MASQUERADE]
    for masquerade, source in pairs:
        for field in ("seconds", "injection_id", "injection_data", "interval"):
            if getattr(masquerade, field) != getattr(source, field):
                raise ValueError(f"{masquerade.name} differs from its source in {field}")
    return len(pairs)


def pair_recordings(recordings: pd.DataFrame) -> pd.DataFrame:
    """One row per pair, method and budget: share of rotations caught, and delay."""
    table = recordings.assign(pair=recordings["recording"].str.removesuffix(_SUFFIX))
    columns = [*_KEY, "caught", "delay"]
    masquerade = table[table["group"] == "masquerade"][columns]
    fabrication = table[table["group"] == "injected"][columns]
    return fabrication.merge(
        masquerade, on=_KEY, suffixes=("_fabrication", _SUFFIX), validate="one_to_one"
    )


def count_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Recordings caught in at least half of the rotations, before and after the switch."""
    flags = pairs.assign(
        fabrication=pairs["caught_fabrication"] >= 0.5,
        masquerade=pairs["caught_masquerade"] >= 0.5,
    )
    flags["lost"] = flags["fabrication"] & ~flags["masquerade"]
    flags["gained"] = ~flags["fabrication"] & flags["masquerade"]
    grouped = flags.groupby(["method", "budget"], sort=False)
    table = grouped[["fabrication", "masquerade", "lost", "gained"]].sum()
    table["pairs"] = grouped.size()
    return table.reset_index()
