"""Build the NYC green-taxi daily graph population (Boro Zones) for the real-data generation track.

    python scripts/real_taxi_build.py [--years 2015 2016 2017 2018 2019] [--top 100] [--k 1]

Nodes: the `top` TLC zones of service zone "Boro Zone" (where green taxis may pick up street hails; excluding Yellow
Zone and airports removes a bipartite drop-off-only component, see NOTES.md) with most green-taxi trips over all the
years, fixed across graphs. One undirected graph per day: edge {i, j} if at least k trips between i and j that day
(either direction). Split by calendar week (ISO week of the year and the year): a random 20% of weeks (seed 0) are
held out as `test`, so no week contributes to both sides.
Writes data_real/taxi_green_boro_top<top>_k<k>.npz (A, split, day, year) and prints per-year density.
"""
import argparse
import datetime
import os
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data_real", "raw", "nyc_taxi")


def edges(year):
    z = zipfile.ZipFile(os.path.join(RAW, f"green_{year}.csv.zip"))
    E = np.loadtxt(z.open("edges.csv"), delimiter=",", comments="#", usecols=(0, 1, 2, 3), dtype=np.int64)
    nodes = [l.split(",") for l in z.read("nodes.csv").decode().splitlines() if not l.startswith("#")]
    return E[E[:, 0] != E[:, 1]], nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018, 2019])
    ap.add_argument("--top", type=int, default=100); ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--skip", type=int, default=0, help="exclude the `skip` busiest Boro zones (hubs) first")
    a = ap.parse_args()
    data = {y: edges(y) for y in a.years}
    nodes = data[a.years[0]][1]
    boro = np.array([r[4].strip() == "Boro Zone" for r in nodes])
    act = np.zeros(len(nodes))
    for y, (E, _) in data.items():
        act += np.bincount(E[:, 0], weights=E[:, 3], minlength=len(nodes)) + np.bincount(E[:, 1], weights=E[:, 3], minlength=len(nodes))
    act[~boro] = -1
    zones = np.argsort(-act)[a.skip: a.skip + a.top]
    idx = -np.ones(len(nodes), np.int64); idx[zones] = np.arange(a.top)
    As, days, years = [], [], []
    for y, (E, _) in data.items():
        E = E[(idx[E[:, 0]] >= 0) & (idx[E[:, 1]] >= 0)]
        # keep only days of this calendar year (a few trips are logged with timestamps outside it)
        dts = np.array([datetime.datetime.utcfromtimestamp(int(t)).year for t in np.unique(E[:, 2])])
        valid = set(np.unique(E[:, 2])[dts == y])
        E = E[np.isin(E[:, 2], list(valid))]
        ud, di = np.unique(E[:, 2], return_inverse=True)
        C = np.zeros((len(ud), a.top, a.top), np.int32)
        np.add.at(C, (di, idx[E[:, 0]], idx[E[:, 1]]), E[:, 3].astype(np.int32))
        C = C + C.transpose(0, 2, 1)
        A = (C >= a.k).astype(np.uint8)
        for i in range(len(A)):
            np.fill_diagonal(A[i], 0)
        As.append(A); days += list(ud); years += [y] * len(ud)
        dens = A.reshape(len(A), -1).sum(1) / (a.top * (a.top - 1))
        print(f"{y}: {len(A)} days, density median {np.median(dens):.3f} [{np.percentile(dens, 10):.3f}, {np.percentile(dens, 90):.3f}]")
    A = np.concatenate(As); days = np.array(days); years = np.array(years)
    week = np.array([f"{datetime.datetime.utcfromtimestamp(int(t)).isocalendar()[0]}-{datetime.datetime.utcfromtimestamp(int(t)).isocalendar()[1]:02d}" for t in days])
    uw = np.unique(week); rng = np.random.default_rng(0)
    test_w = set(rng.choice(uw, int(round(0.2 * len(uw))), replace=False))
    split = np.array(["test" if w in test_w else "train" for w in week])
    tag = f"skip{a.skip}_" if a.skip else ""
    path = os.path.join(ROOT, "data_real", f"taxi_green_boro_{tag}top{a.top}_k{a.k}.npz")
    np.savez_compressed(path, A=A, split=split, day=days, year=years, zones=zones)
    print(f"wrote {path}: {len(A)} graphs (train {np.sum(split == 'train')}, test {np.sum(split == 'test')}), n = {a.top}")


if __name__ == "__main__":
    main()
