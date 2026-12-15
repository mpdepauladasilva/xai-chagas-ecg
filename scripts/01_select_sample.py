"""Patient-level random selection (one exam per patient, seed fixed) before any explanation is computed."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xaichagas.data import build_record_index, is_valid, load_labels, read_signal, useful_region  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--code15_root", default=os.path.expanduser("~/mateus-de-paula/Dataset/Dataset-Chagas/code15_output"))
ap.add_argument("--labels", default=os.path.expanduser(
    "~/mateus-de-paula/Dataset/Dataset-Chagas-CSV/datasets_original_csv/code15_chagas_labels.csv"))
ap.add_argument("--exams", default=os.path.expanduser(
    "~/mateus-de-paula/Dataset/Dataset-Chagas-CSV/datasets_original_csv/code15_exams_raw.csv"))
ap.add_argument("--per_label", type=int, default=40)
ap.add_argument("--pilot_per_label", type=int, default=10)
ap.add_argument("--n_check", type=int, default=1000, help="patients per label for the AUROC sanity check")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="results/selection")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

lab = load_labels(a.labels, a.exams)
idx = build_record_index(a.code15_root)
df = lab.merge(idx, on="exam_id", how="left")
log = {"n_label_rows": int(len(lab)), "patient_id_mismatch_vs_exams_csv": lab.attrs.get("patient_id_mismatch")}
excl = []
for reason, col in [("no_record", "record"), ("no_label", "chagas"),
                    ("no_patient_id", "patient_id"), ("no_exam_id", "exam_id")]:
    m = df[col].isna()
    excl.append({"reason": reason, "n": int(m.sum())})
    df = df[~m]
df["chagas"] = df.chagas.astype(int)
log["n_exams_eligible"] = int(len(df))
log["n_patients_eligible"] = int(df.patient_id.nunique())
log["n_patients_by_label"] = df.groupby("chagas").patient_id.nunique().to_dict()
# a patient with both labels across exams is kept with the label of the drawn exam
rng = np.random.default_rng(a.seed)
df = df.sample(frac=1.0, random_state=a.seed).drop_duplicates("patient_id")  # random exam per patient
df = df.sample(frac=1.0, random_state=a.seed + 1).reset_index(drop=True)      # random patient order

rows, bad = [], []
for c in (1, 0):
    got = 0
    for _, r in df[df.chagas == c].iterrows():
        if got >= a.per_label:
            break
        x, L = read_signal(r.record, return_len=True)  # raises on incompatible dimensions
        ok, why = is_valid(x)
        if not ok:
            bad.append({"exam_id": int(r.exam_id), "reason": why})
            continue
        s, e = useful_region(x)
        rows.append(dict(exam_id=int(r.exam_id), patient_id=int(r.patient_id), chagas=c, record=r.record,
                         age=r.age, is_male=r.is_male, wfdb_len=L, start=s, end=e, rank_in_label=got,
                         pilot=got < a.pilot_per_label))
        got += 1
    if got < a.per_label:
        log[f"insufficient_label_{c}"] = got
sel = pd.DataFrame(rows)
sel.to_csv(os.path.join(a.out, "sample.csv"), index=False)

# independent sanity-check set (AUROC of the frozen ensemble), excluding XAI patients
rest = df[~df.patient_id.isin(sel.patient_id)]
chk = pd.concat([rest[rest.chagas == c].head(a.n_check) for c in (1, 0)])
chk[["exam_id", "patient_id", "chagas", "record"]].to_csv(os.path.join(a.out, "auroc_check.csv"), index=False)

log.update(exclusions=excl, invalid_signals=bad, n_selected=int(len(sel)),
           selected_by_label=sel.chagas.value_counts().to_dict(),
           pilot_by_label=sel[sel.pilot].chagas.value_counts().to_dict(),
           padding_fraction_mean=float(1 - ((sel.end - sel.start) / 4096).mean()))
with open(os.path.join(a.out, "selection_log.json"), "w") as f:
    json.dump(log, f, indent=2, default=str)
print(json.dumps(log, indent=2, default=str))
