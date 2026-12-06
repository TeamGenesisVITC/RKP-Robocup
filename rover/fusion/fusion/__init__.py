"""RKP fusion core: D435 identity/metric target + L2 360 obstacle/anti-occlusion.

The camera is the identity and metric sensor.  The L2 supplies front clearance
and a LiDAR cluster that keeps the fused track alive for a short occlusion.
Bearings in the fused output are degrees, positive to the RIGHT of the camera
axis (the same sign as the policy's normalised ``ex``).
"""

__version__ = "1.0.0"
