"""Numbers copied from the papers that the experiments are compared with."""
import pandas as pd


def _shao_table1_column(n, age, women, non_hypo, mild, severe, hba1c):
    total = non_hypo + mild + severe
    return {
        "Participants": f"{n}", "Age (years), mean (SD)": age, "Women, n (%)": women,
        "Non-hypoglycaemia targets": f"{non_hypo:,}", "Mild hypoglycaemia targets": f"{mild:,}",
        "Severe hypoglycaemia targets": f"{severe:,}", "Mild, % of targets": f"{100 * mild / total:.2f}",
        "Severe, % of targets": f"{100 * severe / total:.2f}", "HbA1c (%), mean (SD)": hba1c,
    }


# Shao et al. (2024), JMIR Med Inform 12:e56909
SHAO_TABLE1 = {
    "Shao primary, T2D": _shao_table1_column(175, "53.30 (11.78)", "51 (29.14)", 129_609, 1_350, 608, "7.69 (1.71)"),
    "Shao primary, T1D": _shao_table1_column(17, "40.59 (13.02)", "11 (64.71)", 12_029, 336, 166, "8.46 (2.22)"),
    "Shao validation, T2D": _shao_table1_column(159, "55.64 (9.32)", "81 (50.94)", 396_415, 5_985, 2_824, "7.01 (1.24)"),
    "Shao validation, T1D": _shao_table1_column(268, "43.06 (12.85)", "140 (52.24)", 660_111, 28_287, 23_620, "7.51 (1.30)"),
}
SHAO_AUC = pd.DataFrame(   # LSTM AUC (%) with DeLong 95 % CI
    [
        ("Shao et al.: primary test set (China, mostly T2D)", 97.22, 96.78, 97.66, 99.64, 99.53, 99.76),
        ("Shao et al.: validation set, all (US)", 94.61, 94.51, 94.71, 96.40, 96.25, 96.55),
        ("Shao et al.: validation set, T1D (US)", 93.49, 93.38, 93.61, 95.89, 95.73, 96.05),
        ("Shao et al.: validation set, T2D (US)", 96.83, 96.66, 97.01, 97.65, 97.27, 98.04),
    ],
    columns=["source", "mild", "mild_low", "mild_high", "severe", "severe_low", "severe_high"],
)
SHAO_SPECIFICITY = {"mild": (88.43, 90.00), "severe": (87.34, 95.00)}   # Table 2, LSTM on the validation set: (specificity, sensitivity)

# Dave et al. (2021), J Diabetes Sci Technol 15(4):842-855: VIP-optimised random forest, (sensitivity, specificity) in %
DAVE_PUBLISHED = {
    "within_0_15": (95.82, 97.21), "within_15_30": (93.61, 93.50),
    "within_30_45": (92.28, 90.73), "within_45_60": (91.01, 89.82), "at_30": (90.93, 93.65),
}
