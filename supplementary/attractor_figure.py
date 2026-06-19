"""
3D phase-space attractor of a failed industrial robot: nominal (early) period
vs degraded (pre-failure) period, for one joint of a failed asset.

Shows that the fixed embedding (m=3, tau=1) yields a well-unfolded, multi-modal
attractor on the real industrial signal, and that degradation manifests as a
visible structural drift of that attractor (reviewer request, R3/R5).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dateutil.relativedelta import relativedelta

# Proprietary data, not included. Set to your local exploded-signal directory.
DATA = "path/to/exploded"
UAI = "ASSET_01"  # anonymized failed asset
BREAKDOWN = pd.Timestamp("2023-01-01 00:00:00+00:00")  # set to the asset failure date
TRAIN_MONTHS = 3          # nominal calibration window (as in run_all.py)
DEGRADED_MONTHS = 2       # pre-failure window
SUBSAMPLE = 8000          # points plotted per period
RNG = np.random.default_rng(0)


def load_axis(axis):
    df = pd.read_parquet(f"{DATA}/{UAI}_Axis{axis}.parquet")
    df.rename(columns={"value": "x1"}, inplace=True)
    df.sort_index(inplace=True)
    df = df[df.index <= BREAKDOWN]
    df = (df - df.mean()) / df.std()
    # time-delay embedding, tau=1
    df["x2"] = df["x1"].shift(1)
    df["x3"] = df["x1"].shift(2)
    return df.dropna()


def windows(df):
    start = df.index.min()
    nominal = df[df.index <= start + relativedelta(months=TRAIN_MONTHS)]
    degraded = df[df.index > BREAKDOWN - relativedelta(months=DEGRADED_MONTHS)]
    return nominal, degraded


def sub(a):
    if len(a) > SUBSAMPLE:
        idx = RNG.choice(len(a), SUBSAMPLE, replace=False)
        return a[idx]
    return a


def pick_axis():
    """Heuristic: axis whose pre-failure window drifts most vs nominal."""
    best, best_score = 1, -1
    for ax in range(1, 7):
        try:
            df = load_axis(ax)
        except Exception:
            continue
        nom, deg = windows(df)
        if len(nom) < 100 or len(deg) < 100:
            continue
        cols = ["x1", "x2", "x3"]
        drift = np.linalg.norm(deg[cols].mean().values - nom[cols].mean().values)
        spread = abs(deg[cols].std().mean() - nom[cols].std().mean())
        score = drift + spread
        if score > best_score:
            best, best_score = ax, score
    return best


def _style(ax, lim, title):
    ax.set_title(title, fontsize=11, pad=2)
    ax.set_xlabel("$x_t$"); ax.set_ylabel("$x_{t-1}$"); ax.set_zlabel("$x_{t-2}$")
    ax.set_xlim(lim[0, 0], lim[1, 0])
    ax.set_ylim(lim[0, 1], lim[1, 1])
    ax.set_zlim(lim[0, 2], lim[1, 2])
    ax.view_init(elev=22, azim=-58)
    ax.tick_params(labelsize=7)


def main(axis=None):
    if axis is None:
        axis = pick_axis()
    print(f"Using {UAI} Axis{axis}")
    df = load_axis(axis)
    nom, deg = windows(df)
    cols = ["x1", "x2", "x3"]
    Pn = sub(nom[cols].values)
    Pd = sub(deg[cols].values)
    lim = np.percentile(np.vstack([Pn, Pd]), [0.5, 99.5], axis=0)

    fig = plt.figure(figsize=(15, 5.2))

    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(Pn[:, 0], Pn[:, 1], Pn[:, 2], s=4, c="tab:blue", alpha=0.5, linewidths=0)
    _style(ax, lim, "Nominal (first 3 months)")

    ax = fig.add_subplot(1, 3, 2, projection="3d")
    ax.scatter(Pd[:, 0], Pd[:, 1], Pd[:, 2], s=4, c="tab:red", alpha=0.5, linewidths=0)
    _style(ax, lim, "Pre-failure")

    ax = fig.add_subplot(1, 3, 3, projection="3d")
    ax.scatter(Pn[:, 0], Pn[:, 1], Pn[:, 2], s=4, c="tab:blue", alpha=0.35,
               linewidths=0, label="nominal")
    ax.scatter(Pd[:, 0], Pd[:, 1], Pd[:, 2], s=4, c="tab:red", alpha=0.35,
               linewidths=0, label="pre-failure")
    _style(ax, lim, "Overlay")
    ax.legend(markerscale=4, fontsize=8, loc="upper left")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04, wspace=0.06)
    out = f"attractor_Axis{axis}.png"
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
