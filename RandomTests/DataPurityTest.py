import pandas as pd
import numpy as np

CSV_PATH = r"RawData/20231103.csv"  
CHUNK_SIZE = 500_000
LADDER_MODE = 72000006
CUTOFFS_SEC = [240, 360, 600, np.inf] 

USECOLS = [0, 1, 2, 3, 4, 13, 14, 15]
NAMES = ["datetime", "gamemode", "p1_tag", "p1_trophies", "p1_crowns", "p2_tag", "p2_trophies", "p2_crowns"]
DTYPES = {
    "datetime": "str",
    "gamemode": "int32",
    "p1_tag": "str",
    "p1_trophies": "float64",
    "p1_crowns": "int8",
    "p2_tag": "str",
    "p2_trophies": "float64",
    "p2_crowns": "int8",
}

ladder_last = {}

stats = {c: np.zeros(8, dtype=np.int64) for c in CUTOFFS_SEC}
gaps_all = []  
for chunk in pd.read_csv(
    CSV_PATH, header=None, usecols=USECOLS, names=NAMES, dtype=DTYPES, chunksize=CHUNK_SIZE
):
    chunk = chunk[chunk["gamemode"] == LADDER_MODE].dropna(subset=["p1_trophies", "p2_trophies"])
    if chunk.empty:
        continue

    ts_arr = (
        pd.to_datetime(chunk["datetime"], format="%Y%m%dT%H%M%S.%fZ")
        .astype("datetime64[s]")
        .astype("int64")
        .to_numpy()
    )
    t1_tags = chunk["p1_tag"].to_numpy()
    t2_tags = chunk["p2_tag"].to_numpy()
    t1_tr = chunk["p1_trophies"].to_numpy()
    t2_tr = chunk["p2_trophies"].to_numpy()
    c1 = chunk["p1_crowns"].to_numpy()
    c2 = chunk["p2_crowns"].to_numpy()

    for i in range(len(chunk)):
        if c1[i] == c2[i]:  
            continue
        ts = ts_arr[i]
        for tag, tr, won in ((t1_tags[i], t1_tr[i], c1[i] > c2[i]), (t2_tags[i], t2_tr[i], c2[i] > c1[i])):
            prev = ladder_last.get(tag)
            if prev is not None:
                prev_ts, prev_tr, prev_won = prev
                gap = ts - prev_ts
                delta = tr - prev_tr
                if gap > 0 and delta != 0 and abs(delta) <= 45:
                    gaps_all.append(gap)
                    for cutoff in CUTOFFS_SEC:
                        if gap <= cutoff:
                            s = stats[cutoff]
                            if prev_won:
                                s[1] += 1
                                if delta > 0: s[0] += 1
                            else:
                                s[3] += 1
                                if delta < 0: s[2] += 1
                            if won:
                                s[5] += 1
                                if delta > 0: s[4] += 1
                            else:
                                s[7] += 1
                                if delta < 0: s[6] += 1
            ladder_last[tag] = (ts, tr, won)

gaps_arr = np.array(gaps_all, dtype=np.int64)
print(f"Total qualifying pairs (0 < |delta| <= 45): {len(gaps_arr):,}")
print(
    f"Time gap distribution (min): "
    f"p25={np.percentile(gaps_arr, 25)/60:.2f}, "
    f"median={np.median(gaps_arr)/60:.2f}, "
    f"p75={np.percentile(gaps_arr, 75)/60:.2f}, "
    f"p90={np.percentile(gaps_arr, 90)/60:.2f}\n"
)

header = (
    f"{'Cutoff':>10s} | {'Pairs':>9s} | {'Med Gap':>8s} | "
    f"{'P(+|win_t)':>10s} {'P(-|loss_t)':>11s} | "
    f"{'P(+|win_t+1)':>12s} {'P(-|loss_t+1)':>13s}"
)
print(header)
print("-" * len(header))

for cutoff in CUTOFFS_SEC:
    s = stats[cutoff]
    n_pairs = s[1] + s[3]
    label = f"<= {int(cutoff // 60)} min" if np.isfinite(cutoff) else "All gaps"
    med_min = np.median(gaps_arr[gaps_arr <= cutoff]) / 60.0 if n_pairs > 0 else np.nan
    print(
        f"{label:>10s} | {n_pairs:9,d} | {med_min:6.2f} m | "
        f"{s[0]/s[1]:10.2%} {s[2]/s[3]:11.2%} | "
        f"{s[4]/s[5]:12.2%} {s[6]/s[7]:13.2%}"
    )