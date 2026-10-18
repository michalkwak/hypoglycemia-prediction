"""Loading and cleaning the CITY trial tables.

CITY (Laffel et al., JAMA 2020;323(23):2388-2396): 153 adolescents and young adults with type 1 diabetes wearing
Dexcom G5 sensors, released publicly by the Jaeb Center. The tables are UTF-16 and pipe-delimited.

Cleaning:
- Calibration records are dropped.
- 61 participants have the same readings uploaded twice from devices whose clocks differ by seconds to minutes.
  A reading less than 4 min after the previously kept one is treated as such a copy and dropped.
- Dexcom codes "LOW" and "HIGH" as 39 and 401 mg/dL. These values are kept.
"""
import numpy as np
import pandas as pd

from .paths import CITY_TABLES, PROCESSED_DIR

DUPLICATE_WITHIN_MINUTES = 4.0   # closer readings are a second copy of the same reading
SMOKE_PARTICIPANTS = 24          # participants kept in smoke tests


def read_table(name, **kwargs):
    return pd.read_csv(CITY_TABLES / name, sep="|", encoding="utf-16", low_memory=False, **kwargs)


def to_minutes(times):
    return np.asarray(times).astype("datetime64[s]").astype(np.int64) / 60


def keep_first_copies(minutes):
    keep = np.zeros(len(minutes), dtype=bool)
    last_kept = -np.inf
    for i, minute in enumerate(minutes):
        if minute - last_kept >= DUPLICATE_WITHIN_MINUTES:
            keep[i] = True
            last_kept = minute
    return keep


def load_cgm(smoke=False):
    """Cleaned CGM readings (PtID, time, glucose) sorted by participant and time, and a summary of the cleaning.

    The result is cached in data/processed/city/. Smoke tests keep only the first SMOKE_PARTICIPANTS participants.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PROCESSED_DIR / "cgm_deduplicated.parquet"
    summary_path = PROCESSED_DIR / "cgm_cleaning_summary.csv"
    if cache_path.exists() and summary_path.exists():
        cleaned, summary = pd.read_parquet(cache_path), pd.read_csv(summary_path, index_col=0)["count"]
    else:
        raw = read_table("DeviceCGM.txt", usecols=["PtID", "DeviceDtTm", "RecordType", "Value"])
        cgm = raw.loc[raw["RecordType"] == "CGM"]
        cgm = pd.DataFrame({
            "PtID": cgm["PtID"].astype("int32"),
            "time": pd.to_datetime(cgm["DeviceDtTm"]),
            "glucose": pd.to_numeric(cgm["Value"]).astype("float32"),
        }).sort_values(["PtID", "time"])
        unique_times = cgm.drop_duplicates(["PtID", "time"])
        keep = np.concatenate([keep_first_copies(to_minutes(group["time"])) for _, group in unique_times.groupby("PtID", sort=True)])
        cleaned = unique_times.loc[keep].reset_index(drop=True)
        summary = pd.Series({
            "records in DeviceCGM.txt": len(raw),
            "calibration records dropped": len(raw) - len(cgm),
            "repeated timestamps dropped": len(cgm) - len(unique_times),
            "second copies dropped": len(unique_times) - len(cleaned),
            "CGM readings kept": len(cleaned),
        }, name="count")
        cleaned.to_parquet(cache_path)
        summary.to_csv(summary_path)
    if smoke:
        kept = np.sort(cleaned["PtID"].unique())[:SMOKE_PARTICIPANTS]
        cleaned = cleaned[cleaned["PtID"].isin(kept)].reset_index(drop=True)
    return cleaned, summary


def load_hba1c_tests():
    """Local HbA1c tests (PtID, time, value) sorted by participant and time."""
    tests = read_table("DiabLocalHbA1c.txt", usecols=["PtID", "HbA1cTestDt", "HbA1cTestRes"])
    return (
        tests.assign(time=pd.to_datetime(tests["HbA1cTestDt"]), value=pd.to_numeric(tests["HbA1cTestRes"], errors="coerce"))
        .dropna(subset=["time", "value"])
        .sort_values(["PtID", "time"])
    )


def load_participants(patient_ids, hba1c_tests):
    """Sex (female = 1), age at enrolment and first local HbA1c for the given participants, in the given order."""
    participants = (
        pd.DataFrame({"PtID": patient_ids})
        .merge(read_table("DiabScreening.txt", usecols=["PtID", "Sex"]), on="PtID", how="left")
        .merge(read_table("PtRoster.txt", usecols=["PtID", "AgeAsOfEnrollDt"]), on="PtID", how="left")
        .merge(hba1c_tests.groupby("PtID")["value"].first().rename("baseline_hba1c"), on="PtID", how="left")
    )
    participants["female"] = (participants["Sex"] == "F").astype(np.float32)
    participants["age"] = participants["AgeAsOfEnrollDt"].astype(np.float32)
    assert participants[["Sex", "age", "baseline_hba1c"]].notna().all().all()
    return participants


def hba1c_at(sample_patient, sample_minutes, tests):
    """Most recent HbA1c at each sample's time, or the participant's first test for samples before it.

    Samples must be grouped by participant.
    """
    tests_by_patient = {pid: (to_minutes(rows["time"]), rows["value"].to_numpy()) for pid, rows in tests.groupby("PtID")}
    values = np.empty(len(sample_patient), dtype=np.float32)
    bounds = np.flatnonzero(np.r_[True, sample_patient[1:] != sample_patient[:-1], True])
    for start, stop in zip(bounds[:-1], bounds[1:]):
        test_minutes, test_values = tests_by_patient[sample_patient[start]]
        latest = np.searchsorted(test_minutes, sample_minutes[start:stop], side="right") - 1
        values[start:stop] = test_values[np.maximum(latest, 0)]
    return values
