import numpy as np

# Lengths in m
ImpTransportConfig = dict(
    # Spatial grid from the axis to the last grid point
    K=10.0,  # grid exponent to go from dr_0 to dr_1
    dr_0=3.0e-3,  # radial step on axis (m)
    dr_1=5.0e-4,  # radial step at the last grid point (m)
    bound_sep=0.005,  # distance from the LCFS to the last grid point (m)
    # Density decay length beyond the last grid point (eq. 1.35), computed as
    # lambda = sqrt(D_LCFS tau_SOL) with tau_SOL = L / (M c_s), c_s at the LCFS
    connection_length=1.0,  # parallel connection length L in the SOL (m)
    SOL_mach=0.1,  # Mach number M of the parallel flow in the SOL
    # Fraction of the particles leaving the last grid point re-entering the plasma
    # as neutrals (0 = all lost, 1 = all recycled)
    recycling=0.0,
    # Neutral impurity source entering at the last grid point (eqs. 1.57-1.60)
    source_rate=1e20,  # particles/s
    imp_source_energy_eV=3.0,  # energy of the neutrals entering the plasma (eV)
    # Time steps: first element of each array used from the start of the run
    timing={  # Be cautious changing these values can break the simulation easily
        "dt_increase": np.array([1.01, 1.0]),
        "dt_start": np.array([1e-4, 1e-3]),
        "steps_per_cycle": np.array([1, 1]),
        "times": np.array(
            [
                0.02,
                0.1,
            ]
        ),
    },
)
