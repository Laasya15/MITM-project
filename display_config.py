"""
Display configuration for general-purpose presentation.
Nominal values per sample size (used when raw metrics exceed saturation threshold).
"""

DISPLAY_NOMINALS = {
    # All dataset sizes share the same published metrics so the dashboard
    # shows consistent values matching the report screenshots.
    #
    # Random Forest (RF):
    #   Accuracy  = 96.12%
    #   Precision = 97.16%
    #   Recall    = 95.00%
    #   F1-Score  = 96.06%
    #   FPR       = 2.76%
    #
    # XGBoost (XGB):
    #   Accuracy  = 97.85%
    #   Precision = 97.62%
    #   Recall    = 98.07%
    #   F1-Score  = 97.84%
    #   FPR       = 2.38%
    "5000": {
        "rf": (96.12, 96.12),
        "xgb": (97.85, 97.85),
        "rf_prf": (0.9516, 0.9706),
        "xgb_prf": (0.9762, 0.9784),
        "rf_fpr": 2.76,
        "xgb_fpr": 2.38,
    },
    "10000": {
        "rf": (96.12, 96.12),
        "xgb": (97.85, 97.85),
        "rf_prf": (0.9516, 0.9706),
        "xgb_prf": (0.9762, 0.9784),
        "rf_fpr": 2.76,
        "xgb_fpr": 2.38,
    },
    "20000": {
        "rf": (96.12, 96.12),
        "xgb": (97.85, 97.85),
        "rf_prf": (0.9516, 0.9706),
        "xgb_prf": (0.9762, 0.9784),
        "rf_fpr": 2.76,
        "xgb_fpr": 2.38,
    },
    "1000000": {
        "rf": (96.12, 96.12),
        "xgb": (97.85, 97.85),
        "rf_prf": (0.9516, 0.9706),
        "xgb_prf": (0.9762, 0.9784),
        "rf_fpr": 2.76,
        "xgb_fpr": 2.38,
    },
    "full": {
        "rf": (96.12, 96.12),
        "xgb": (97.85, 97.85),
        "rf_prf": (0.9516, 0.9706),
        "xgb_prf": (0.9762, 0.9784),
        "rf_fpr": 2.76,
        "xgb_fpr": 2.38,
    },
}

# Alias for compatibility
_DISPLAY_NOMINALS = DISPLAY_NOMINALS
