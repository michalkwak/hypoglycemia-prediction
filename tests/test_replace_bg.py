"""REPLACE-BG cleaning helpers, on small synthetic tables. No test reads the REPLACE-BG tables."""
import numpy as np
import pandas as pd

from cgmhypo.city import hba1c_at, to_minutes
from cgmhypo.replace_bg import TIME_ORIGIN, days_and_clock_to_time, select_cgm


def test_days_and_clock_give_minutes_from_enrolment():
    times = days_and_clock_to_time([-1, 0, 2], ["23:55:00", "00:00:00", "12:30:30"])
    minutes = to_minutes(times) - to_minutes([TIME_ORIGIN])[0]
    np.testing.assert_allclose(minutes, [-5, 0, 2 * 1440 + 750.5])
    np.testing.assert_array_equal(pd.DatetimeIndex(times).hour, [23, 0, 12])


def test_select_cgm_keeps_dexcom_readings_only():
    cgm = pd.DataFrame({
        "ParentHDeviceUploadsID": [1, 1, 1, 2, 3],
        "RecordType": ["CGM", "Calibration", "CGM", "CGM", "CGM"],
        "GlucoseValue": [100.0, 98.0, 102.0, 150.0, 80.0],
    })
    uploads = pd.DataFrame({"RecID": [1, 2], "DeviceManufact": ["Dexcom", "Medtronic"]})   # upload 3 has no record
    selected, dropped = select_cgm(cgm, uploads)
    np.testing.assert_array_equal(selected["GlucoseValue"], [100.0, 102.0])
    assert dropped == {
        "calibration records dropped": 1,
        "readings from other manufacturers' devices dropped": 1,
        "readings from uploads without a device record dropped": 1,
    }


def test_hba1c_tests_on_the_enrolment_axis_are_used_without_look_ahead():
    tests = pd.DataFrame({"PtID": [7, 7], "time": TIME_ORIGIN + pd.to_timedelta([-3, 81], unit="D"), "value": [7.0, 6.5]})
    sample_times = days_and_clock_to_time([-30, 10, 81, 100], ["08:00:00"] * 4)
    values = hba1c_at(np.full(4, 7), to_minutes(sample_times), tests)
    np.testing.assert_array_equal(values, [7.0, 7.0, 6.5, 6.5])
