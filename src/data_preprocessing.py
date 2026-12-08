"""Load tracking data and separate receivers by their alignment at the snap."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd



PLAY_COLUMNS = ["gameId", "playId"]
TRACKING_COLUMNS = [
    *PLAY_COLUMNS,
    "nflId",
    "displayName",
    "frameId",
    "event",
    "position",
    "playDirection",
    "route",
    "x",
    "y",
    "a",
    "s",
    "o",
    "dir",
]
FIELD_LENGTH = 120.0
FIELD_WIDTH = 53.3
BACKFIELD_ROUTES = ("ANGLE", "SCREEN", "FLAT", "OUT", "WHEEL")
RECEIVER_POSITIONS = ("WR", "TE", "RB", "HB")


def load_weekly_data(
    data_dir: str | Path,
    weeks: Iterable[int] = range(1, 18),
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Concatenate week<N>.csv files in the requested order."""
    paths = [Path(data_dir) / f"week{week}.csv" for week in weeks]
    if not paths:
        raise ValueError("At least one week must be requested.")
    return pd.concat(
        (pd.read_csv(path, usecols=usecols) for path in paths), ignore_index=True
    )


def preprocess_tracking_data(df: pd.DataFrame) -> pd.DataFrame:
    """Orient plays to the right and determine backfield alignment at first snap.

    Prefer nflId for player identity, falling back to displayName for older data.
    Missing player or QB snap locations leave alignment unknown; these rows are
    excluded by backfield_split rather than assigned to the wideout model.
    """
    df = df.copy()
    left = df["playDirection"].eq("left")
    df.loc[left, "x"] = FIELD_LENGTH - df.loc[left, "x"]
    df.loc[left, "y"] = FIELD_WIDTH - df.loc[left, "y"]
    df.loc[left, ["o", "dir"]] = (df.loc[left, ["o", "dir"]] + 180) % 360

    player_column = "nflId" if "nflId" in df else "displayName"
    player_keys = [*PLAY_COLUMNS, player_column]
    snaps = df.loc[df["event"].eq("ball_snap")].sort_values("frameId")
    first_snap = snaps.groupby(PLAY_COLUMNS)["frameId"].transform("min")
    snaps = snaps.loc[snaps["frameId"].eq(first_snap)]
    qb_snap = (
        snaps.loc[snaps["position"].eq("QB")]
        .drop_duplicates(PLAY_COLUMNS)[PLAY_COLUMNS + ["x", "y"]]
        .rename(columns={"x": "qb_x", "y": "qb_y"})
    )
    snaps = snaps.merge(qb_snap, on=PLAY_COLUMNS, how="left", validate="many_to_one")
    snaps["backfield_flag"] = (
        snaps["x"].lt(snaps["qb_x"] + 0.5) & (snaps["y"] - snaps["qb_y"]).abs().lt(3)
    ).astype("boolean")
    missing_location = snaps[["x", "y", "qb_x", "qb_y"]].isna().any(axis=1)
    snaps.loc[missing_location, "backfield_flag"] = pd.NA
    flags = snaps.dropna(subset=[player_column]).drop_duplicates(player_keys)[
        player_keys + ["backfield_flag"]
    ]
    return df.merge(flags, on=player_keys, how="left", validate="many_to_one")


def backfield_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (wideout, backfield) tracking rows using the original route filters."""
    has_route = df["route"].notna() & ~df["route"].isin(["", "undefined"])
    backfield = df.loc[
        has_route
        & df["backfield_flag"].eq(True)
        & df["route"].isin(BACKFIELD_ROUTES)
        & df["position"].isin((*RECEIVER_POSITIONS, "FB"))
    ]
    wideout = df.loc[
        has_route
        & df["backfield_flag"].eq(False)
        & ~df["route"].isin(["WHEEL", "ANGLE"])
        & df["position"].isin(RECEIVER_POSITIONS)
    ]
    sort_columns = [*PLAY_COLUMNS, "frameId"]
    return (
        wideout.sort_values(sort_columns).reset_index(drop=True),
        backfield.sort_values(sort_columns).reset_index(drop=True),
    )
