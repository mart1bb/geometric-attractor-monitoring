"""
Bootstrap confidence intervals for the population-level Health Indicator metrics
Prognosticability (Eq. 7) and Discriminability (Eq. 8).

Rationale (reviewer concern, N=5 failures): Prog. and Disc. are computed over the
small failed population. We resample the *robots* (failure events) with replacement
to quantify how much these fleet-level scores depend on which robots were observed.

Reads the already-computed HI series from the main Table-1 experiment dirs
(no model re-training needed). Per-series scalars are precomputed once, then the
bootstrap resamples robots over these cached scalars.
"""
import os
import numpy as np
import pandas as pd

# NOTE: the industrial dataset is proprietary and is NOT included in this
# repository. The paths and asset identifiers below are placeholders; set them
# to your locally computed Health-Indicator results to reproduce the bootstrap.
RESULTS_DIRS = [
    "path/to/results_high/data",
    "path/to/results_low/data",
]

# Anonymized identifiers of the 5 run-to-failure assets.
BROKEN = {"ASSET_01", "ASSET_02", "ASSET_03", "ASSET_04", "ASSET_05"}

METHOD_LABEL = {
    "voxel": "DSE", "gmm": "GMM", "isolation_forest": "IF", "ocsvm": "OCSVM",
    "centroid": "Centroid", "vae_rec": "VAE (Rec)", "lstm_ae": "LSTM-AE",
    "lstm_pred": "LSTM (Pred)", "mlp": "MLP", "autoencoder": "Autoencoder",
    "vae_kl": "VAE (latent)",
}

N_BOOT = 10000
RNG = np.random.default_rng(42)


def load_scalars(method):
    """For each robot, a list of per-series scalars.
    broken[robot] = list of (end_value, amplitude)
    healthy[robot] = list of (series_std,)
    """
    broken, healthy = {}, {}
    for d in RESULTS_DIRS:
        hdir = os.path.join(d, method, "hi")
        if not os.path.isdir(hdir):
            continue
        for f in os.listdir(hdir):
            if not f.endswith(".pq"):
                continue
            path = os.path.join(hdir, f)
            if os.path.getsize(path) == 0:
                continue
            try:
                s = pd.read_parquet(path).iloc[:, 0].dropna().values
            except Exception:
                continue
            if len(s) == 0:
                continue
            uai = f.split("_")[0]
            if uai in BROKEN:
                broken.setdefault(uai, []).append((s[-1], abs(s[0] - s[-1])))
            elif len(s) > 1:
                healthy.setdefault(uai, []).append(np.std(s))
    return broken, healthy


# ---- metrics from cached scalars (identical to Eq. 7-8 / src/metrics.py) ----
def prognosability(broken_scalars):
    ends = np.array([e for e, _ in broken_scalars])
    amps = np.array([a for _, a in broken_scalars])
    return float(np.exp(-np.std(ends) / np.mean(amps)))


def discriminability(healthy_stds, broken_scalars):
    avg_noise = np.mean(healthy_stds)
    avg_signal = np.mean([a for _, a in broken_scalars])
    return float(1.0 / (1.0 + avg_noise / avg_signal))


def flat(by_robot, robots):
    out = []
    for r in robots:
        out.extend(by_robot[r])
    return out


def main():
    method_dirs = set()
    for d in RESULTS_DIRS:
        if os.path.isdir(d):
            method_dirs.update(os.listdir(d))
    methods = [m for m in METHOD_LABEL if m in method_dirs]

    # load all methods once
    broken = {m: None for m in methods}
    healthy = {m: None for m in methods}
    for m in methods:
        broken[m], healthy[m] = load_scalars(m)
    b_robots = sorted(broken[methods[0]])
    h_robots = sorted(healthy[methods[0]])

    # point estimates
    prog_pt = {m: prognosability(flat(broken[m], b_robots)) for m in methods}
    disc_pt = {m: discriminability(flat(healthy[m], h_robots),
                                   flat(broken[m], b_robots)) for m in methods}

    # JOINT bootstrap: same robot resample shared across all methods per iteration
    prog_samples = {m: [] for m in methods}
    disc_samples = {m: [] for m in methods}
    dse_prog_rank1 = 0
    for _ in range(N_BOOT):
        rb = list(RNG.choice(b_robots, size=len(b_robots), replace=True))
        rh = list(RNG.choice(h_robots, size=len(h_robots), replace=True))
        progs_iter = {}
        for m in methods:
            bs = flat(broken[m], rb)
            p = prognosability(bs)
            progs_iter[m] = p
            prog_samples[m].append(p)
            disc_samples[m].append(discriminability(flat(healthy[m], rh), bs))
        if max(progs_iter, key=progs_iter.get) == "voxel":
            dse_prog_rank1 += 1

    def ci(a):
        return np.nanpercentile(a, [2.5, 50, 97.5])

    rows = [{
        "method": METHOD_LABEL[m],
        "prog_pt": prog_pt[m], "disc_pt": disc_pt[m],
        "prog_ci": ci(prog_samples[m]), "disc_ci": ci(disc_samples[m]),
    } for m in methods]
    rows.sort(key=lambda r: r["prog_pt"], reverse=True)

    print(f"\nJoint bootstrap over {len(b_robots)} broken / {len(h_robots)} "
          f"healthy robots, B={N_BOOT}\n")
    print(f"{'Method':<14}{'Prog(pt)':<10}{'Prog 95% CI':<22}"
          f"{'Disc(pt)':<10}{'Disc 95% CI':<22}")
    for r in rows:
        pc, dc = r["prog_ci"], r["disc_ci"]
        print(f"{r['method']:<14}{r['prog_pt']:<10.3f}"
              f"[{pc[0]:.3f}, {pc[2]:.3f}]{'':<7}"
              f"{r['disc_pt']:<10.3f}[{dc[0]:.3f}, {dc[2]:.3f}]")

    print(f"\n>> DSE is rank-1 on Prognosticability in "
          f"{100*dse_prog_rank1/N_BOOT:.1f}% of resamples")

    print("\n% --- LaTeX (supplementary) ---")
    for r in rows:
        pc, dc = r["prog_ci"], r["disc_ci"]
        print(f"{r['method']} & {r['prog_pt']:.3f} & [{pc[0]:.3f}, {pc[2]:.3f}] & "
              f"{r['disc_pt']:.3f} & [{dc[0]:.3f}, {dc[2]:.3f}] \\\\")


if __name__ == "__main__":
    main()
