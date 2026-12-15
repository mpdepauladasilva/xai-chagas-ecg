"""Data access: CODE-15% WFDB records (PhysioNet Challenge 2025 format) + Chagas labels.

The challenge conversion script copies the CODE-15% HDF5 tracings into WFDB
(12 leads, 400 Hz, 4096 samples, zero padding kept). The physical values read
back with ``wfdb.rdsamp`` are the native CODE values (quantised to 1e-3 of the
native unit by the 16-bit format), so no per-exam normalisation is applied.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import wfdb

N_LEADS = 12
N_SAMPLES = 4096
FS = 400
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def build_record_index(code15_root: str) -> pd.DataFrame:
    """Map exam_id -> WFDB record path (without extension), using the file name only."""
    rows = []
    for hea in glob.glob(os.path.join(code15_root, "exams_part*", "*.hea")):
        stem = os.path.basename(hea)[:-4]
        if stem.isdigit():
            rows.append((int(stem), hea[:-4]))
    return pd.DataFrame(rows, columns=["exam_id", "record"]).drop_duplicates("exam_id")


def load_labels(labels_csv: str, exams_csv: str | None = None) -> pd.DataFrame:
    """Chagas labels (PhysioNet 2025) joined by exam_id with CODE-15% exams.csv."""
    lab = pd.read_csv(labels_csv)
    lab["chagas"] = lab["chagas"].map({True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0})
    if exams_csv:
        ex = pd.read_csv(exams_csv, usecols=["exam_id", "patient_id", "age", "is_male"])
        lab = lab.merge(ex, on="exam_id", how="left", suffixes=("", "_exams"))
        if "patient_id_exams" in lab:
            mismatch = (lab.patient_id_exams.notna() & (lab.patient_id != lab.patient_id_exams)).sum()
            lab.attrs["patient_id_mismatch"] = int(mismatch)
            lab = lab.drop(columns="patient_id_exams")
    return lab


def read_signal(record: str, return_len: bool = False):
    """Return a float32 array of shape (12, 4096) in native CODE scale.

    The PhysioNet 2025 conversion script trims the all-lead zero rows at both ends.
    CODE-15% originally centred shorter tracings with zeros on both sides
    (e.g. 2800 -> 648 + 2800 + 648), so the 4096-sample model input is rebuilt by
    centred zero padding (left = (4096 - L) // 2). Records longer than 4096 samples,
    another sampling rate or another lead order stop the run.
    """
    sig, fields = wfdb.rdsamp(record)
    L = sig.shape[0]
    if sig.shape[1] != N_LEADS or L > N_SAMPLES or L == 0 or fields["fs"] != FS:
        raise ValueError(f"Incompatible record {record}: shape={sig.shape}, fs={fields['fs']}")
    names = [n.upper() for n in fields["sig_name"]]
    if names != LEADS:
        raise ValueError(f"Unexpected lead order in {record}: {names}")
    x = np.zeros((N_LEADS, N_SAMPLES), dtype=np.float32)
    left = (N_SAMPLES - L) // 2
    x[:, left:left + L] = sig.T.astype(np.float32)
    return (x, L) if return_len else x


def useful_region(x: np.ndarray) -> tuple[int, int]:
    """Heuristic: [start, end) outside the samples that are zero in *all* leads at the borders."""
    nz = np.any(x != 0, axis=0)
    idx = np.flatnonzero(nz)
    if idx.size == 0:
        return 0, 0
    return int(idx[0]), int(idx[-1]) + 1


def is_valid(x: np.ndarray) -> tuple[bool, str]:
    if not np.all(np.isfinite(x)):
        return False, "non_finite"
    if not np.any(x != 0):
        return False, "all_zero"
    return True, ""
