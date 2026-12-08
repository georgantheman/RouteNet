"""Convert receiver tracking rows to ordered, fixed-length feature sequences."""

import numpy as np
import pandas as pd

from .utils import angle_to_cos_sin

FEATURE_NAMES = ("x", "y", "a", "s", "o_cos", "o_sin", "dir_cos", "dir_sin")
ACCELERATION_INDEX = FEATURE_NAMES.index("a")
SPEED_INDEX = FEATURE_NAMES.index("s")


def prepare_sequences(df: pd.DataFrame, max_steps: int, *, return_metadata=False):
    """Build one sample per player/play, from first snap through first throw.

    Plays without either event are skipped. Short routes repeat their last
    position and angles with zero acceleration/speed, preserving legacy inputs.
    Metadata optionally supplies game/play/player IDs and unpadded lengths, in
    sample order, for grouped splitting and fitting a scaler on real frames.
    """
    if not isinstance(max_steps, (int, np.integer)) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer.")

    player_column = "nflId" if "nflId" in df else "displayName"
    samples, labels, metadata = [], [], []
    for (game_id, play_id), play in df.groupby(["gameId", "playId"], sort=True):
        snap_frame = play.loc[play["event"].eq("ball_snap"), "frameId"].min()
        if pd.isna(snap_frame):
            continue
        stop_frame = play.loc[
            play["event"].eq("pass_forward") & play["frameId"].ge(snap_frame),
            "frameId",
        ].min()
        if pd.isna(stop_frame):
            continue
        frames = play.loc[play["frameId"].between(snap_frame, stop_frame)]

        for player_id, player in frames.groupby(player_column, sort=True):
            # Some weekly files repeat identical tracking records. Collapse those
            # copies, but do not choose arbitrarily between conflicting frames.
            player = player.drop_duplicates().sort_values("frameId")
            if player["frameId"].duplicated().any():
                raise ValueError(
                    f"Duplicate player frames in play {(game_id, play_id)}."
                )
            routes = player["route"].dropna().unique()
            if len(routes) != 1 or routes[0] in ("", "undefined"):
                raise ValueError(f"Expected one route label for player {player_id}.")

            player = player.iloc[:max_steps]
            orientation = angle_to_cos_sin(player["o"].to_numpy())
            direction = angle_to_cos_sin(player["dir"].to_numpy())
            sequence = np.column_stack(
                (player[["x", "y", "a", "s"]].to_numpy(), *orientation, *direction)
            )
            if not np.isfinite(sequence).all():
                raise ValueError(
                    f"Non-finite tracking features for player {player_id} "
                    f"in play {(game_id, play_id)}."
                )
            length = len(sequence)
            if length < max_steps:
                padding = np.repeat(sequence[-1:], max_steps - length, axis=0)
                padding[:, [ACCELERATION_INDEX, SPEED_INDEX]] = 0
                sequence = np.concatenate((sequence, padding))
            samples.append(sequence)
            labels.append(routes[0])
            metadata.append((game_id, play_id, player_id, length))

    X = np.asarray(samples, dtype=float).reshape(-1, max_steps, len(FEATURE_NAMES))
    Y = np.asarray(labels, dtype=object).reshape(-1, 1)
    if return_metadata:
        return (
            X,
            Y,
            pd.DataFrame(
                metadata, columns=["gameId", "playId", player_column, "length"]
            ),
        )
    return X, Y
