import math

GRAVITY = 9.80665

class GLoadEstimator:
    def __init__(self, filter_alpha: float = 0.15):
        
        self.alpha_lpf = filter_alpha
        self.current_g_filtered = 1.0

    def filter(self, ax, ay, az):

        g_raw = math.sqrt(
            ax*ax +
            ay*ay +
            az*az
        ) / GRAVITY

        self.current_g_filtered = (
            self.alpha_lpf * g_raw
            + (1.0 - self.alpha_lpf) * self.current_g_filtered
        )

        return self.current_g_filtered
