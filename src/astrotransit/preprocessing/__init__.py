"""Light-curve preprocessing for independent transit discovery.

D-007: conservative, transit-preserving detrending.
D-008: independently process observing segments, then combine valid timestamped
observations for unified discovery.

No KOI catalogue ephemerides are used in preprocessing.
"""

from astrotransit.preprocessing.pipeline import preprocess_lightcurve, preprocess_lightcurve_file

__all__ = ["preprocess_lightcurve", "preprocess_lightcurve_file"]
