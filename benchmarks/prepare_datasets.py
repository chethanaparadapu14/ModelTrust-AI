"""Reproducible preparation of the three UCI benchmarks."""

import zipfile

from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


if not __debug__:
    raise RuntimeError(
        "Benchmark preparation requires assertions enabled."
    )


HAR_HASHES = {
    "train/X_train.txt":
        "9c1246099c8d5463779eec5a3845cc3898df9d8c715441ab2a1232d4421fc42f",
    "train/y_train.txt":
        "415b3357e2e2d5e70a45c781947c6bdd80e0410a579d862eedcd6bbce3c694ef",
    "train/subject_train.txt":
        "66e1e2fbe9b396fa5155f531dc3348c803f503be663e2318772d49947db9153a",
    "test/X_test.txt":
        "99035209add50d17650e847d8a4658d784a5707466ebb7c2deb97c28e5250a78",
    "test/y_test.txt":
        "2a94cb53ca46b956c1b2aebd4a09a72badd8a8e9ea9cdfe9f31b3306a08666bb",
    "test/subject_test.txt":
        "63b8c577f4a85431c06bd87f6384608c90a9f72f05c7956dd21255dc63515c07",
}

PARKINSONS_HASH = (
    "9495d1100beaa24005ea951d4b6588186091de4c21cc45009b027f38f699b8ab"
)

EXPECTED_HASH = (
    "e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee"
)

KNOWN_MISSING_FILE = (
    "EMG_data_for_gestures-master/34/"
    "1_raw_data_10-51_07.04.16.txt"
)

WINDOW_SIZE = 200
MAX_TIMESTAMP_GAP = 10

CHANNELS = [
    f"channel{i}"
    for i in range(1, 9)
]

STATISTICS = (
    "mean",
    "std",
    "rms",
    "mav",
    "mean_abs_diff",
)

FEATURES = [
    f"{channel}_{statistic}"
    for channel in CHANNELS
    for statistic in STATISTICS
]


def checksum(path):
    digest = sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_source(path, expected):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    if checksum(path) != expected:
        raise ValueError(
            f"Benchmark source checksum mismatch: {path.name}"
        )


def load_har(directory):

    directory = Path(directory)

    for name, digest in HAR_HASHES.items():
        verify_source(directory / name, digest)

    X = np.vstack([
        np.loadtxt(directory / "train/X_train.txt"),
        np.loadtxt(directory / "test/X_test.txt"),
    ])

    y = np.concatenate([
        np.loadtxt(
            directory / "train/y_train.txt",
            dtype=int,
        ),
        np.loadtxt(
            directory / "test/y_test.txt",
            dtype=int,
        ),
    ])

    groups = np.concatenate([
        np.loadtxt(
            directory / "train/subject_train.txt",
            dtype=int,
        ),
        np.loadtxt(
            directory / "test/subject_test.txt",
            dtype=int,
        ),
    ])

    frame = pd.DataFrame(
        X,
        columns=[
            f"feature_{i:03d}"
            for i in range(X.shape[1])
        ],
    )

    frame["target"] = y
    frame["group_id"] = groups

    assert frame.shape == (10299, 563)
    assert frame["group_id"].nunique() == 30
    assert frame["target"].nunique() == 6

    assert np.isfinite(
        frame.to_numpy(dtype=float)
    ).all()

    for name, digest in HAR_HASHES.items():
        verify_source(directory / name, digest)

    return frame


def load_parkinsons(path):

    path = Path(path)

    verify_source(path, PARKINSONS_HASH)

    frame = None

    for header in (0, 1):

        candidate = pd.read_csv(path, header=header)

        candidate.columns = [
            str(column).strip()
            for column in candidate.columns
        ]

        if (
            candidate.shape == (756, 755)
            and "id" in candidate.columns
            and "class" in candidate.columns
        ):
            frame = candidate
            break

    if frame is None:
        raise ValueError(
            "Unexpected Parkinson's benchmark schema."
        )

    for column in frame.columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

    assert frame["id"].nunique() == 252
    assert frame["class"].nunique() == 2

    assert np.isfinite(
        frame.to_numpy(dtype=float)
    ).all()

    verify_source(path, PARKINSONS_HASH)

    return frame


def extract_features(window):

    window = np.asarray(
        window,
        dtype=np.float64,
    )

    assert window.shape == (WINDOW_SIZE, 8)

    values = np.column_stack([
        window.mean(axis=0),
        window.std(axis=0, ddof=0),
        np.sqrt(
            np.mean(window ** 2, axis=0)
        ),
        np.mean(
            np.abs(window),
            axis=0,
        ),
        np.mean(
            np.abs(np.diff(window, axis=0)),
            axis=0,
        ),
    ])

    features = values.reshape(-1)

    assert features.shape == (40,)
    assert np.isfinite(features).all()

    return features

def _prepare_emg(archive_path):

    rows = []
    provenance = []

    class_rows = Counter()
    class_windows = Counter()
    class_leftovers = Counter()

    recording_counts = Counter()

    raw_rows = 0
    missing_targets = 0
    unmarked_rows = 0
    class7_rows = 0
    eligible_rows = 0
    consumed_rows = 0
    leftover_rows = 0

    with zipfile.ZipFile(archive_path) as archive:

        for item in sorted(
            archive.infolist(),
            key=lambda entry: entry.filename,
        ):

            if item.is_dir():
                continue

            path = PurePosixPath(item.filename)

            if not (
                path.parent.name.isdigit()
                and path.suffix.lower() == ".txt"
            ):
                continue

            participant = int(path.parent.name)

            recording_counts[participant] += 1

            with archive.open(item) as stream:

                frame = pd.read_csv(
                    stream,
                    sep=r"\s+",
                )

            frame.columns = [
                str(column).strip().lower()
                for column in frame.columns
            ]

            assert list(frame.columns) == [
                "time",
                *CHANNELS,
                "class",
            ]

            assert isinstance(frame.index, pd.RangeIndex)

            raw_rows += len(frame)

            missing = frame["class"].isna()

            if missing.any():

                assert item.filename == KNOWN_MISSING_FILE

                assert frame.index[
                    missing
                ].tolist() == [79764]

                assert len(frame) - 1 == 79764

                missing_targets += int(missing.sum())

                frame = frame.loc[~missing].copy()

            assert not frame.isna().any().any()

            assert np.isfinite(
                frame.to_numpy(dtype=float)
            ).all()

            raw_labels = frame["class"].to_numpy(
                dtype=float
            )

            assert np.equal(
                raw_labels,
                np.floor(raw_labels),
            ).all()

            labels = raw_labels.astype(int)

            assert set(labels).issubset(
                set(range(8))
            )

            raw_times = frame["time"].to_numpy(
                dtype=float
            )

            assert np.equal(
                raw_times,
                np.floor(raw_times),
            ).all()

            times = raw_times.astype(np.int64)

            signal = frame[
                CHANNELS
            ].to_numpy(dtype=np.float64)

            dt = np.diff(times)

            unmarked_rows += int(
                np.sum(labels == 0)
            )

            class7_rows += int(
                np.sum(labels == 7)
            )

            eligible = np.isin(
                labels,
                [1, 2, 3, 4, 5, 6],
            )

            eligible_rows += int(
                eligible.sum()
            )

            boundaries = np.flatnonzero(
                (labels[1:] != labels[:-1])
                | (dt <= 0)
                | (dt > MAX_TIMESTAMP_GAP)
            ) + 1

            starts = np.r_[0, boundaries]
            ends = np.r_[boundaries, len(labels)]

            previous_stop = 0

            for start, end in zip(starts, ends):

                start = int(start)
                end = int(end)

                target = int(labels[start])

                if target not in range(1, 7):
                    continue

                run_length = end - start

                class_rows[target] += run_length

                count, remainder = divmod(
                    run_length,
                    WINDOW_SIZE,
                )

                leftover_rows += remainder
                class_leftovers[target] += remainder

                for index in range(count):

                    first = (
                        start
                        + index * WINDOW_SIZE
                    )

                    stop = first + WINDOW_SIZE

                    assert stop <= end
                    assert first >= previous_stop

                    assert np.all(
                        labels[first:stop] == target
                    )

                    window_times = times[first:stop]

                    increments = np.diff(
                        window_times
                    )

                    assert np.all(
                        increments > 0
                    )

                    assert np.all(
                        increments <= MAX_TIMESTAMP_GAP
                    )

                    features = extract_features(
                        signal[first:stop]
                    )

                    row = dict(
                        zip(FEATURES, features)
                    )

                    row["target"] = target
                    row["group_id"] = participant

                    rows.append(row)

                    provenance.append({
                        "window_id": len(rows) - 1,
                        "recording": item.filename,
                        "group_id": participant,
                        "target": target,
                        "source_start": first,
                        "source_stop": stop,
                        "start_time_ms": int(
                            window_times[0]
                        ),
                        "end_time_ms": int(
                            window_times[-1]
                        ),
                    })

                    consumed_rows += WINDOW_SIZE

                    class_windows[target] += 1

                    previous_stop = stop

    frame = pd.DataFrame(
        rows,
        columns=[
            *FEATURES,
            "target",
            "group_id",
        ],
    )

    audit = pd.DataFrame(provenance)

    assert raw_rows == 4237908
    assert missing_targets == 1
    assert unmarked_rows == 2725157
    assert class7_rows == 13696
    assert eligible_rows == 1499054

    assert (
        raw_rows
        == missing_targets
        + unmarked_rows
        + class7_rows
        + eligible_rows
    )

    assert (
        eligible_rows
        == consumed_rows + leftover_rows
    )

    assert len(recording_counts) == 36

    assert sum(recording_counts.values()) == 72

    assert all(
        count == 2
        for count in recording_counts.values()
    )

    assert consumed_rows == len(frame) * WINDOW_SIZE

    assert len(frame) == len(audit)
    assert frame.shape[1] == 42

    assert set(frame["target"]) == set(range(1, 7))

    assert set(frame["group_id"]) == set(range(1, 37))

    assert np.isfinite(
        frame.to_numpy(dtype=float)
    ).all()

    assert (
        audit["source_stop"]
        - audit["source_start"]
    ).eq(WINDOW_SIZE).all()

    assert frame.groupby(
        "target"
    )["group_id"].nunique().eq(36).all()

    for target in range(1, 7):

        assert (
            class_rows[target]
            == class_windows[target] * WINDOW_SIZE
            + class_leftovers[target]
        )

    summary = {
        "raw_rows": raw_rows,
        "missing_targets": missing_targets,
        "unmarked_rows": unmarked_rows,
        "excluded_class7_rows": class7_rows,
        "eligible_rows": eligible_rows,
        "consumed_rows": consumed_rows,
        "incomplete_window_rows": leftover_rows,
        "windows": len(frame),
        "features": len(FEATURES),
        "participants": len(recording_counts),
        "recordings": sum(recording_counts.values()),
        "window_size": WINDOW_SIZE,
        "max_timestamp_gap_ms": MAX_TIMESTAMP_GAP,
        "class_windows": dict(
            sorted(class_windows.items())
        ),
        "class_eligible_rows": dict(
            sorted(class_rows.items())
        ),
        "class_leftovers": dict(
            sorted(class_leftovers.items())
        ),
        "archive_sha256": EXPECTED_HASH,
    }

    return frame, audit, summary

def load_emg(archive_path):

    archive_path = Path(archive_path)

    verify_source(archive_path, EXPECTED_HASH)

    frame, audit, summary = _prepare_emg(archive_path)

    assert frame.shape == (7049, 42)
    assert len(audit) == 7049

    assert summary["consumed_rows"] == 1409800
    assert summary["incomplete_window_rows"] == 89254

    verify_source(archive_path, EXPECTED_HASH)

    # Individual window provenance is retained only
    # temporarily for preparation verification.
    # Do not export it as public benchmark evidence.

    return frame, summary
