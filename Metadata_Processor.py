# ══════════════════════════════════════════════════════════════════════════════
# 3.1 metadata processing
# ══════════════════════════════════════════════════════════════════════════════
import numpy as np


class MetadataAPIProcessor:
    def __init__(self):
        # [age, height, weight]
        self.scaler_mean = np.array([ 59.62532194, 167.54743848 , 71.74429069])
        self.scaler_std = np.array([16.91161878, 7.84168442, 11.60366481])

    def process_metadata_for_api(self, age, sex, height, weight):

        raw_vals = np.array([float(age), float(height), float(weight)])

        scaled_vals = (raw_vals - self.scaler_mean) / (self.scaler_std + 1e-7)

        # order: age_scaled, sex, height_scaled, weight_scaled)
        final_meta = np.array([[
            scaled_vals[0], # age
            float(sex),     # sex
            scaled_vals[1], # height
            scaled_vals[2]  # weight
        ]], dtype=np.float32)

        return final_meta