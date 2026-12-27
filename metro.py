"""One-station, 15-minute metro inflow forecast and missing-data stress test."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import pickle
from pathlib import Path
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

SOURCE = "https://raw.githubusercontent.com/HCPLab-SYSU/PVCGN/master/data/data.tar.gz"
SHA256 = "c8ef0116ef08c76a5d327f6284ce65960f2bc5deb3c2a927f79675e0c70f131d"
RATES = (0.0, 0.1, 0.2, 0.4)


@dataclass
class Split:
    x: np.ndarray  # four past counts
    y: np.ndarray  # next actual count
    times: np.ndarray  # corresponding past-interval endpoints
    target: np.ndarray  # next-interval endpoint


class ArrayReader(pickle.Unpickler):
    """Read only the NumPy objects needed by the fixed, checksum-verified archive."""
    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"), ("numpy", "dtype"),
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported class: {module}.{name}")
        return super().find_class(module, name)


def verify_archive(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError("Dataset checksum mismatch. Do not load the file; obtain the pinned source again.")


def obtain_archive(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        print(f"Downloading HZMetro/SHMetro archive from {SOURCE}")
        try:
            urllib.request.urlretrieve(SOURCE, temporary)
            verify_archive(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    verify_archive(path)
    return path


def validate(split):
    if not (split.x.shape == split.times.shape == (len(split.y), 4)):
        raise ValueError("Expected four historical bins for every target")
    if split.target.shape != split.y.shape or len(split.y) == 0:
        raise ValueError("Invalid target sequence")
    if not (np.diff(split.times, axis=1) == np.timedelta64(15, "m")).all():
        raise ValueError("Historical intervals must be consecutive 15-minute bins")
    if not ((split.target - split.times[:, -1]) == np.timedelta64(15, "m")).all():
        raise ValueError("Target must follow final history bin by 15 minutes")
    if not (np.diff(split.target) > np.timedelta64(0, "m")).all():
        raise ValueError("Chronological order required")
    if not np.isfinite(split.x).all() or not np.isfinite(split.y).all():
        raise ValueError("The source benchmark should contain complete observations")
    if (split.x < 0).any() or (split.y < 0).any():
        raise ValueError("Passenger counts cannot be negative")


def verify_splits(train, validation, test):
    for split in (train, validation, test):
        validate(split)
    if not train.target[-1] < validation.target[0] <= validation.target[-1] < test.target[0]:
        raise ValueError("Train, validation and test must be in chronological order")


def load_splits(archive, station):
    """Never pass untrusted pickle data. Verify the exact pinned archive first."""
    if not 0 <= station < 80:
        raise ValueError("HZMetro station index must be 0–79")
    verify_archive(archive)
    splits = []
    with tarfile.open(archive) as tar:
        for name in ("train", "val", "test"):
            with tar.extractfile(f"hangzhou/{name}.pkl") as handle:
                raw = ArrayReader(handle).load()
            if raw["x"].shape[1:] != (4, 80, 2) or raw["y"].shape != raw["x"].shape:
                raise ValueError("Unexpected archive schema")
            splits.append(Split(
                raw["x"][:, :, station, 0].astype(float),
                raw["y"][:, 0, station, 0].astype(float),
                raw["xtime"].astype("datetime64[m]"),
                raw["ytime"][:, 0].astype("datetime64[m]"),
            ))
    verify_splits(*splits)
    return tuple(splits)


def synthetic_splits():
    """Deterministic artificial counts for checking the pipeline offline, not evidence."""
    demo_rng = np.random.default_rng(55)
    samples = []
    for day in range(12):
        t = np.datetime64("2019-01-01T05:15") + np.timedelta64(day, "D") + np.arange(70)*np.timedelta64(15, "m")
        # Two rush-hour peaks + noise, then clip to nonnegative integer counts.
        k = np.arange(70)
        vals = np.maximum(1, 45 + 180*np.exp(-((k-10)/6)**2) + 150*np.exp(-((k-49)/8)**2)
                          + demo_rng.normal(0, 15, len(k))).round()
        samples.extend((vals[i:i+4], vals[i+4], t[i:i+4], t[i+4]) for i in range(66))
    chunks = []
    for rows in (samples[:8*66], samples[8*66:10*66], samples[10*66:]):
        x, y, times, target = zip(*rows)
        chunks.append(Split(np.array(x), np.array(y), np.array(times), np.array(target)))
    verify_splits(*chunks)
    return tuple(chunks)


def features(counts, targets):
    """Known calendar variables plus the four past observations."""
    dt = pd.DatetimeIndex(targets)
    X = pd.DataFrame(counts, columns=["lag_4", "lag_3", "lag_2", "lag_1"])
    X["slot"] = dt.hour*4 + dt.minute//15
    X["weekday"] = dt.dayofweek
    return X


def fit_model(train):
    X = features(train.x, train.target)
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1))
    model.fit(X, train.y)
    median_by_slot = pd.DataFrame({"slot": X["slot"], "y": train.y}).groupby("slot")["y"].median()
    return model, median_by_slot, float(np.median(train.y))


def persistence(counts, targets, median_by_slot, global_median):
    """Use most recent available count, falling back to training history if none."""
    result = features(counts, targets)["slot"].map(median_by_slot).fillna(global_median).to_numpy(dtype=float)
    for col in range(4):
        valid = np.isfinite(counts[:, col])
        result[valid] = counts[valid, col]
    return result


def mask_timestamps(counts, timestamps, fraction, seed):
    """Hide entire measurement timestamps consistently across overlapping windows."""
    if not 0 <= fraction <= 1:
        raise ValueError("Missing fraction must be in [0,1]")
    times = np.unique(timestamps)
    chosen = np.random.default_rng(seed).permutation(times)[:round(fraction*len(times))]
    mask = np.isin(timestamps, chosen)
    return np.where(mask, np.nan, counts), float(mask.mean())


def evaluate(train, test):
    model, medians, fallback = fit_model(train)
    records, predictions = [], {}
    for rate in RATES:
        seeds = [42] if rate == 0 else range(42, 52)
        rows = []
        for seed in seeds:
            masked, mask_fraction = mask_timestamps(test.x, test.times, rate, seed)
            predicted = model.predict(features(masked, test.target))
            base = persistence(masked, test.target, medians, fallback)
            rows.append([100*mask_fraction, mean_absolute_error(test.y, base),
                         mean_absolute_error(test.y, predicted)])
            if seed == 42:
                predictions[rate] = predicted
        masked_pct, persistence_mae, rf_mae = np.mean(rows, axis=0)
        records.append([100*rate, masked_pct, persistence_mae, rf_mae])
    return model, pd.DataFrame(records, columns=["Simulated timestamp loss (%)", "Masked input cells (%)",
                                                 "Persistence MAE", "Random Forest MAE"]), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".cache/data.tar.gz"),
                        help="Location for the pinned original data archive (downloaded if absent)")
    parser.add_argument("--station", type=int, default=0)
    parser.add_argument("--demo", action="store_true",
                        help="Offline synthetic data, smoke test only; NOT real HZMetro observations")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--predict", nargs=4, type=float, metavar="COUNT",
                        help="Also forecast four provided counts, oldest first; NaN denotes missing")
    parser.add_argument("--at", default="2019-01-21T08:00", help="Timestamp of next interval for --predict")
    args = parser.parse_args()
    if args.demo:
        print("SYNTHETIC OFFLINE DEMO: metrics below are not real-data evidence.")
        train, validation, test = synthetic_splits()
        label = "Synthetic smoke test"
    else:
        try:
            train, validation, test = load_splits(obtain_archive(args.archive), args.station)
        except (OSError, ValueError, pickle.UnpicklingError, tarfile.TarError) as exc:
            parser.exit(2, f"Could not read pinned dataset: {exc}\n"
                        "Check connection/archive or run --demo for a labelled offline smoke test.\n")
        label = f"HZMetro station index {args.station}"
    print(label)
    for name, split in zip(("Train", "Validation (reserved)", "Test"), (train, validation, test)):
        print(f"{name}: {len(split.y)} windows ({split.target[0]} to {split.target[-1]})")
    model, table, forecasts = evaluate(train, test)
    print("\nMean Absolute Error (MAE) = average absolute difference in passengers, lower is better.")
    print(table.round(2).to_string(index=False))
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output/"mae.csv", index=False)
    if args.predict:
        counts = np.array(args.predict).reshape(1, 4)
        if np.isinf(counts).any() or (counts[np.isfinite(counts)] < 0).any():
            parser.error("Provide finite nonnegative counts or NaN")
        time = np.array([np.datetime64(args.at, "m")])
        print(f"Example forecast: {model.predict(features(counts, time))[0]:.1f} passengers "
              f"for interval ending {time[0]}")
    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        count = min(66, len(test.y))
        fig, ax = plt.subplots(figsize=(10, 4.5))
        times = pd.to_datetime(test.target[:count])
        ax.plot(times, test.y[:count], label="Actual", lw=2, color="#17324d")
        ax.plot(times, forecasts[0][:count], label="RF: complete", color="#198f80")
        ax.plot(times, forecasts[0.4][:count], label="RF: 40% simulated loss (seed 42)", color="#d78036")
        ax.set(title=label, xlabel="End of 15-minute interval", ylabel="Passengers")
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(args.output/"forecast.png", dpi=170)
        plt.close(fig)
    print(f"Output saved to {args.output}.")


if __name__ == "__main__":
    main()
