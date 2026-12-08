"""Loading and cleaning the REPLACE-BG trial tables, the external validation cohort.

REPLACE-BG (Aleppo et al., Diabetes Care 2017;40(4):538-545): 226 adults with type 1 diabetes on insulin pumps
wearing Dexcom G4 sensors for about 6 months, released publicly by the Jaeb Center. The tables are ASCII and
pipe-delimited. The functions return the same shapes as their counterparts in cgmhypo.city, so the comparison
pipeline can use either cohort.

Times: the release has no calendar dates, only days from enrolment and a clock time. `time` is therefore
TIME_ORIGIN plus those days and the clock time. Hour of day is real; day of week is not known, and the weekday that
`time` shows is arbitrary (it only keeps each participant's weekly cycle).

Cleaning:
- Calibration records are dropped.
- Only readings uploaded from Dexcom receivers are kept. Some participants also uploaded their own Medtronic
  pump-integrated sensors (mostly at screening), and one upload has no device record; both are dropped, so the
  cohort has one sensor type.
- Readings less than 4 min after the previously kept one are treated as copies and dropped, as in CITY.
- Dexcom codes "LOW" and "HIGH" as 39 and 401 mg/dL. These values are kept, as in CITY.
- Readings before enrolment and during the blinded run-in are kept, as all CITY readings were kept: they come from
  the same sensor, and the comparison evaluates prediction, not the trial's intervention.
"""
import numpy as np
import pandas as pd

from .city import keep_first_copies, to_minutes
from .paths import REPLACE_BG_PROCESSED_DIR, REPLACE_BG_TABLES

TIME_ORIGIN = pd.Timestamp("2000-01-01")   # day 0 = enrolment; the weekday this gives is arbitrary
SMOKE_PARTICIPANTS = 24
CGM_MANUFACTURER = "Dexcom"


def read_table(name, **kwargs):
    return pd.read_csv(REPLACE_BG_TABLES / name, sep="|", low_memory=False, **kwargs)


def days_and_clock_to_time(days, clock):
    """TIME_ORIGIN + days from enrolment + clock time ("HH:MM:SS")."""
    return TIME_ORIGIN + pd.to_timedelta(np.asarray(days), unit="D") + pd.to_timedelta(np.asarray(clock))


def select_cgm(cgm, uploads):
    """CGM records (not calibrations) from uploads of the given manufacturer's devices, and counts of what was dropped.

    `cgm` has the HDeviceCGM columns, `uploads` the HDeviceUploads columns.
    """
    readings = cgm.loc[cgm["RecordType"] == "CGM"]
    manufacturer = readings["ParentHDeviceUploadsID"].map(uploads.set_index("RecID")["DeviceManufact"])
    from_cgm_maker = manufacturer.eq(CGM_MANUFACTURER).to_numpy()
    dropped = {
        "calibration records dropped": int((cgm["RecordType"] != "CGM").sum()),
        "readings from other manufacturers' devices dropped": int((manufacturer.notna() & ~from_cgm_maker).sum()),
        "readings from uploads without a device record dropped": int(manufacturer.isna().sum()),
    }
    return readings.loc[from_cgm_maker], dropped


def load_cgm(smoke=False):
    """Cleaned CGM readings (PtID, time, glucose) sorted by participant and time, and a summary of the cleaning.

    The result is cached in data/processed/replace_bg/. Smoke tests keep only the first SMOKE_PARTICIPANTS
    participants.
    """
    REPLACE_BG_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = REPLACE_BG_PROCESSED_DIR / "cgm_deduplicated.parquet"
    summary_path = REPLACE_BG_PROCESSED_DIR / "cgm_cleaning_summary.csv"
    if cache_path.exists() and summary_path.exists():
        cleaned, summary = pd.read_parquet(cache_path), pd.read_csv(summary_path, index_col=0)["count"]
    else:
        raw = read_table("HDeviceCGM.txt", usecols=["ParentHDeviceUploadsID", "PtID", "DeviceDtTmDaysFromEnroll", "DeviceTm",
                                                    "RecordType", "GlucoseValue"])
        uploads = read_table("HDeviceUploads.txt", usecols=["RecID", "DeviceManufact"])
        selected, dropped = select_cgm(raw, uploads)
        cgm = pd.DataFrame({
            "PtID": selected["PtID"].astype("int32").to_numpy(),
            "time": days_and_clock_to_time(selected["DeviceDtTmDaysFromEnroll"], selected["DeviceTm"]),
            "glucose": pd.to_numeric(selected["GlucoseValue"]).astype("float32").to_numpy(),
        }).sort_values(["PtID", "time"], kind="stable")
        unique_times = cgm.drop_duplicates(["PtID", "time"])
        keep = np.concatenate([keep_first_copies(to_minutes(group["time"])) for _, group in unique_times.groupby("PtID", sort=True)])
        cleaned = unique_times.loc[keep].reset_index(drop=True)
        summary = pd.Series({
            "records in HDeviceCGM.txt": len(raw),
            **dropped,
            "repeated timestamps dropped": len(cgm) - len(unique_times),
            "second copies dropped": len(unique_times) - len(cleaned),
            "CGM readings kept": len(cleaned),
            "participants": cleaned["PtID"].nunique(),
        }, name="count")
        cleaned.to_parquet(cache_path)
        summary.to_csv(summary_path)
    if smoke:
        kept = np.sort(cleaned["PtID"].unique())[:SMOKE_PARTICIPANTS]
        cleaned = cleaned[cleaned["PtID"].isin(kept)].reset_index(drop=True)
    return cleaned, summary


def load_hba1c_tests():
    """Local HbA1c tests (PtID, time, value) sorted by participant and time, on the same time axis as load_cgm."""
    tests = read_table("HLocalHbA1c.txt", usecols=["PtID", "HbA1cTestDtDaysAfterEnroll", "HbA1cTestRes"])
    tests = tests.assign(value=pd.to_numeric(tests["HbA1cTestRes"], errors="coerce")).dropna(subset=["HbA1cTestDtDaysAfterEnroll", "value"])
    tests["time"] = TIME_ORIGIN + pd.to_timedelta(tests["HbA1cTestDtDaysAfterEnroll"], unit="D")
    return tests[["PtID", "time", "value"]].sort_values(["PtID", "time"], kind="stable").reset_index(drop=True)


def load_participants(patient_ids, hba1c_tests):
    """Sex (female = 1), age at enrolment and first local HbA1c for the given participants, in the given order."""
    participants = (
        pd.DataFrame({"PtID": patient_ids})
        .merge(read_table("HScreening.txt", usecols=["PtID", "Gender"]), on="PtID", how="left")
        .merge(read_table("HPtRoster.txt", usecols=["PtID", "AgeAsOfEnrollDt"]), on="PtID", how="left")
        .merge(hba1c_tests.groupby("PtID")["value"].first().rename("baseline_hba1c"), on="PtID", how="left")
    )
    participants["female"] = (participants["Gender"] == "F").astype(np.float32)
    participants["age"] = participants["AgeAsOfEnrollDt"].astype(np.float32)
    assert participants[["Gender", "age", "baseline_hba1c"]].notna().all().all()
    return participants
