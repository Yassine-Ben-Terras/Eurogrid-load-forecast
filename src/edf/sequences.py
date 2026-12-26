"""Read development cohort metadata and gather contiguous sequence batches lazily."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import torch

from .features import CALENDAR_FEATURES, SPLIT_BOUNDARY, TEST_BOUNDARY

GRID_COLUMNS = (
    "target_time_utc", "issue_utc", "row_index", "zone", "zone_regime", "target_mw",
    "target_scaled", "history_end_index", "history_available_hours", "release_delay_hours",
    "load_weekly_anchor", *CALENDAR_FEATURES,
)


class SequenceCohort:
    splits = ("train", "validation")
    evaluation_split = "validation"

    def __init__(self, root):
        self.manifest = json.loads((root / "manifest.json").read_bytes())
        history = self.manifest["availability_and_history"]["history"]
        self.context = history["context_hours"]
        self.history_offsets = np.arange(1 - self.context, 1)
        self.zones = sorted(self.manifest["training_median_mw"])
        self.scales = np.array([self.manifest["training_median_mw"][zone] for zone in self.zones])
        self.delay_scale = max(1, self.manifest["availability_and_history"]["availability"]["unknown_revision_hours"])
        index = {(row["zone"], row["split"]): row for row in self.manifest["files"]}
        chunks = {name: [] for name in (
            "load", "calendar", "static", "history_end", "history_span", "zone_code", "zone_start",
        )}
        positions = {split: [] for split in self.splits}
        evaluation = []
        offset = 0
        for code, zone in enumerate(self.zones):
            frames = [self._read(root, index[zone, split], split) for split in positions]
            frame = pd.concat(frames, ignore_index=True)
            start, stop = frame["target_time_utc"].iat[0], frame["target_time_utc"].iat[-1]
            if not frame["target_time_utc"].equals(pd.Series(pd.date_range(start, stop, freq="h"))):
                raise ValueError(f"Sequence grid is discontinuous for {zone}")
            row_index = frame["row_index"].to_numpy()
            history_end = frame["history_end_index"].to_numpy()
            history_span = frame["history_available_hours"].to_numpy()
            regime = frame["zone_regime"].to_numpy()
            has_history = history_end >= 0
            if not (np.array_equal(row_index, np.arange(len(frame)))
                    and (history_end[has_history] < row_index[has_history]).all()
                    and (history_span[has_history] >= 1).all()
                    and (history_span[~has_history] == 0).all()
                    and (history_span <= self.context).all()):
                raise ValueError(f"Sequence pointers do not match the development grid for {zone}")
            lower = history_end[has_history] - history_span[has_history] + 1
            if (lower < 0).any() or not (
                (regime[lower] == regime[has_history]) & (regime[history_end[has_history]] == regime[has_history])
            ).all():
                raise ValueError(f"History range crosses a boundary for {zone}")
            issue = frame["issue_utc"].array
            availability = (frame["target_time_utc"].array[history_end[has_history]]
                            + pd.to_timedelta(1 + frame["release_delay_hours"].to_numpy()[has_history], unit="h"))
            if not (availability <= issue[has_history]).all():
                raise ValueError("Sequence history contains observations beyond issuance")

            load = frame["target_scaled"].to_numpy(dtype=np.float32)
            calendar = frame[list(CALENDAR_FEATURES)].to_numpy(dtype=np.float32)
            anchor = frame["load_weekly_anchor"].to_numpy(dtype=np.float32)
            static = np.column_stack((
                calendar, np.nan_to_num(anchor, nan=0), np.isfinite(anchor), regime,
                frame["release_delay_hours"].to_numpy() / self.delay_scale,
            )).astype("float32")
            arrays = {
                "load": load, "calendar": calendar, "static": static,
                "history_end": np.where(has_history, history_end + offset, offset),
                "history_span": history_span,
                "zone_code": np.full(len(frame), code, dtype=np.int16),
                "zone_start": np.full(len(frame), offset, dtype=np.int32),
            }
            for name, array in arrays.items():
                chunks[name].append(array)
            split_start = 0
            for split, part in zip(positions, frames):
                eligible = part["target_scaled"].notna().to_numpy()
                positions[split].append(np.flatnonzero(eligible) + offset + split_start)
                if split == self.evaluation_split:
                    evaluation.append(part.loc[eligible, ["zone", "target_time_utc", "issue_utc", "target_mw"]])
                split_start += len(part)
            offset += len(frame)

        for name, values in chunks.items():
            setattr(self, name, np.concatenate(values, axis=0))
        self.positions = {split: np.concatenate(values) for split, values in positions.items()}
        self.evaluation = pd.concat(evaluation, ignore_index=True).rename(columns={"target_mw": "actual_mw"})
        if self.evaluation_split == "validation":
            self.validation = self.evaluation
        for split, values in self.positions.items():
            if len(values) != self.manifest["target_counts"][split] or not np.isfinite(self.load[values]).all():
                raise ValueError(f"Invalid neural sample cohort in {split}")
        if self.evaluation.duplicated(["zone", "target_time_utc"]).any():
            raise ValueError("Duplicate evaluation forecast keys")

    def _read(self, root, row, split):
        path = (root / row["file"]).resolve()
        if split not in self.splits or row["split"] != split or path.parent != (root / split).resolve():
            raise ValueError("Sequence cohort found an unexpected split path")
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Sequence feature checksum mismatch")
        frame = pd.read_parquet(path, columns=list(GRID_COLUMNS))
        if len(frame) != row["grid_rows"] or not frame["zone"].eq(row["zone"]).all():
            raise ValueError("Sequence data disagree with the manifest")
        times = frame["target_time_utc"]
        if split == "train":
            correct = times < SPLIT_BOUNDARY
        elif split == "validation":
            correct = times.between(SPLIT_BOUNDARY, TEST_BOUNDARY, inclusive="left")
        else:
            correct = times.between(TEST_BOUNDARY, pd.Timestamp(self.manifest["test_end_exclusive_utc"]),
                                    inclusive="left")
        if not correct.all() or not (times - frame["issue_utc"]).eq(pd.Timedelta(hours=1)).all():
            raise ValueError("Invalid sequence grid timestamp")
        return frame

    def batch(self, positions, device):
        indices = self.history_end[positions, None] + self.history_offsets
        valid_grid = self.history_offsets >= 1 - self.history_span[positions, None]
        indices = np.where(valid_grid, indices, self.zone_start[positions, None])
        values = self.load[indices]
        present = valid_grid & np.isfinite(values)
        history = np.concatenate((
            np.where(present, values, 0)[..., None],
            present[..., None].astype(np.float32),
            self.calendar[indices] * valid_grid[..., None],
        ), axis=2)
        tensors = (
            torch.from_numpy(history).to(device),
            torch.from_numpy(valid_grid).to(device),
            torch.from_numpy(self.static[positions]).to(device),
            torch.from_numpy(self.zone_code[positions].astype(np.int64)).to(device),
            torch.from_numpy(self.load[positions]).to(device),
        )
        return tensors

    def batches(self, split, batch_size, rng=None):
        positions = self.positions[split]
        order = rng.permutation(positions) if rng is not None else positions
        for offset in range(0, len(order), batch_size):
            yield order[offset:offset + batch_size]
