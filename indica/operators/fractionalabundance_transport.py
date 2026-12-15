"""
Impurity transport solver following the STRAHL numerical scheme.

R. Dux, "STRAHL User Manual", IPP Report 10/30 (2006), sections 1.3-1.5.

For each ion stage z = 1..Z the 1D radial transport equation (eq. 1.38)

    dn_z/dt = 1/r d/dr [ r (D_z dn_z/dr - v_z n_z) ] + R_z + Q_z

is solved on a radial grid equidistant in rho = rho(r) (eqs. 1.36-1.37), extending
bound_sep beyond the LCFS, with r the volume-equivalent minor radius
r = sqrt(V / (2 pi^2 R_axis)) (eq. 1.8). The spatial discretisation is
Crank-Nicolson (eqs. 1.40-1.44) and the atomic reactions use the Lackner
alternating implicit/explicit scheme (eqs. 1.31-1.32, 1.45-1.48), with each time
step split in two half steps solved in ascending and descending order of z.

In the SOL, between the LCFS and the last grid point, D and v are held at their
LCFS values, so that density, gradient and flux are continuous across the LCFS.
At the last grid point the density decays with the decay length (eq. 1.35)

    lambda = sqrt(D_LCFS tau_SOL),  tau_SOL = L / (M c_s),  c_s = sqrt(2 Te_LCFS / m_i)

i.e. the SOL width set by the cross-field diffusion D_LCFS during the parallel
residence time tau_SOL, with L the connection length and M the SOL Mach number.
This boundary condition is identical for all ion stages. A fraction R (recycling)
of the particles leaving the last grid point re-enters the plasma as neutrals,
while the rest is lost. Neutral impurities (external source & recycled particles) enter
at the last grid point and act as source of the singly ionised stage (section 1.5).
Beyond the last grid point the density of all ion stages is reconstructed as
n_edge exp(-(r - r_edge) / lambda), for output only.

All lengths, time steps and edge parameters are taken from the config dictionary
(default ImpTransportConfig, SI units).
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.constants import e as ELEMENTARY_CHARGE
from scipy.constants import physical_constants
from scipy.integrate import cumulative_trapezoid
from scipy.integrate import trapezoid
from scipy.linalg import solve_banded
import xarray as xr
from xarray import DataArray

from indica import Equilibrium
from indica.configs.operators import ImpTransportConfig
from indica.readers.adas import DEFAULT_PATH
from indica.utilities import format_dataarray
from indica.utilities import get_element_info
from .abstract_fractionalabundance import FractionalAbundance

AMU = physical_constants["atomic mass constant"][0]


class FractionalAbundanceTransport(FractionalAbundance):
    """
    Time-dependent impurity transport with the STRAHL numerical scheme.

    Parameters
    ----------
    element
        Impurity element symbol (e.g. "c").
    scd_year, acd_year, ccd_year
        ADAS adf11 years for ionisation, recombination and charge exchange.
    main_ion
        Main ion element symbol.
    config
        Configuration dictionary with the ImpTransportConfig format (SI units).
    equilibrium
        Indica Equilibrium used to compute the radial coordinate r(rhop).
    adas_path
        Path to the ADAS data.
    """

    def __init__(
        self,
        element: str,
        scd_year: str = None,
        acd_year: str = None,
        ccd_year: str = None,
        main_ion: str = "d",
        config: dict = ImpTransportConfig,
        equilibrium: Equilibrium = None,
        adas_path: str = DEFAULT_PATH,
    ):
        super().__init__(
            element,
            scd_year,
            acd_year,
            ccd_year,
            adas_path=adas_path,
            main_ion=main_ion,
            config=deepcopy(config),
            equilibrium=equilibrium,
        )
        self.nq = self.element_info["Z"] + 1
        self.ion_charge = np.arange(self.nq)
        self.impurity_mass = self.element_info["A"] * AMU
        self.main_ion_mass = get_element_info(main_ion)[1] * AMU

    def __call__(
        self,
        Te: DataArray,
        Ne: DataArray,
        Nn: DataArray = None,
        D_z: DataArray = None,
        V_z: DataArray = None,
    ) -> DataArray:
        """
        Te, Ne, Nn
            Electron temperature (eV), electron and thermal neutral densities (m^-3)
            with dims (rhop) or (t, rhop)
        D_z, V_z
            Diffusion (m^2/s) and convection (m/s, positive outward) coefficients
            with dims (rhop) or (t, rhop)

        Returns
        -------
        Fractional abundance with dims (t, rhop, ion_charge)
        """
        return super().__call__(Te, Ne, Nn, D_z=D_z, V_z=V_z)

    def prepare(self, D_z: DataArray = None, V_z: DataArray = None):
        if self.equilibrium is None:
            raise ValueError("An equilibrium is required to compute r(rhop).")
        if D_z is None or V_z is None:
            raise ValueError("D_z and V_z must be given.")
        if not 0 <= self.config["recycling"] <= 1:
            raise ValueError("recycling must be between 0 and 1.")

        self.D_z = D_z
        self.V_z = V_z
        self.times = np.atleast_1d(self.Te.t.values)

    def run(self):
        cfg = self.config
        Nq = []
        n_ions = None
        grid_prev = None
        self._balance = []
        for t_idx, time in enumerate(self.times):
            t_start = cfg["timing"]["times"][0] if t_idx == 0 else self.times[t_idx - 1]
            grid = self._build_grid(time)
            remap = 0.0
            if n_ions is None:
                n_ions = np.zeros((self.nq - 1, grid["r"].size))
            else:
                N_before = float(n_ions.sum(0) @ self._volume_weights(grid_prev))
                n_ions = self._remap_to_grid(n_ions, grid_prev, grid)
                remap = float(n_ions.sum(0) @ self._volume_weights(grid)) - N_before
            coeffs = self._build_coefficients(time, grid)
            n_ions, influx = self._evolve(
                n_ions, t_start, time, grid, coeffs, remap=remap
            )
            grid_prev = grid

            n_all = np.vstack([coeffs["n_neutral_unit"] * influx, n_ions])
            Nq.append(
                self._to_output_grid(
                    n_all, grid, self.Te.rhop.values, coeffs["decay_length"]
                )
            )

        Nq = xr.concat(Nq, pd.Index(self.times, name="t"))
        self.Nq = Nq.transpose("t", "rhop", "ion_charge")
        self.F_z_t = self.Nq / self.Nq.sum("ion_charge")
        self.spatial_coord = self.Te.rhop
        self.t = self.times
        self.particle_balance = self._build_particle_balance()
        return self.F_z_t

    def _to_output_grid(
        self,
        n_all: np.ndarray,
        grid: dict,
        rhop_out: np.ndarray,
        decay_length: float,
    ) -> DataArray:
        """
        Densities of all stages on the output rhop. Beyond the last grid point they
        decay from their values at the last grid point with the decay length
        (identical for all stages).
        """
        rhop = grid["rhop"]
        inside = rhop_out <= rhop[-1]
        out = np.zeros((n_all.shape[0], rhop_out.size))
        for iz, n in enumerate(n_all):
            out[iz, inside] = np.interp(rhop_out[inside], rhop, n)
        if np.any(~inside):
            # r beyond the last grid point extrapolated linearly in rhop
            slope = (grid["r"][-1] - grid["r"][-2]) / (rhop[-1] - rhop[-2])
            distance = (rhop_out[~inside] - rhop[-1]) * slope
            decay = np.exp(-distance / decay_length)
            out[:, ~inside] = n_all[:, -1:] * decay
        return xr.DataArray(
            out,
            coords={"ion_charge": self.ion_charge, "rhop": rhop_out},
            dims=["ion_charge", "rhop"],
        )

    def refactor_output(self):
        coords = {dim: coord.data for dim, coord in self.F_z_t.coords.items()}
        self.F_z_t = format_dataarray(self.F_z_t, "fractional_abundance", coords)
        return self.F_z_t

    # ------------------------------------------------------------------ geometry
    def _r_of_rhop(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Volume-equivalent minor radius r = sqrt(V / (2 pi^2 R_axis)) (eq. 1.8)."""
        eq = self.equilibrium
        _time = np.clip(time, eq.t.min().values, eq.t.max().values)
        vjac = eq.dvol_dpsi_n.interp(t=_time)
        R_mag = float(eq.R_mag.interp(t=_time))
        rhop = vjac.rhop.values
        volume = cumulative_trapezoid(vjac.values, rhop**2, initial=0)
        r = np.sqrt(np.clip(volume, 0, None) / (2 * np.pi**2 * R_mag))
        return rhop, r

    def _build_grid(self, time: float) -> dict:
        """
        Radial grid equidistant in rho(r) (eqs. 1.36-1.37), extending bound_sep
        beyond the LCFS. In the SOL rhop is extrapolated linearly in r.
        """
        cfg = self.config
        rhop_eq, r_eq = self._r_of_rhop(time)
        r_lcfs = r_eq[-1]
        r_edge = r_lcfs + cfg["bound_sep"]
        k = cfg["K"]
        dr_centre = cfg["dr_0"]
        dr_edge = cfg["dr_1"]

        def rho_of_r(r):
            return r / dr_centre + r_edge / (k + 1) * (1 / dr_edge - 1 / dr_centre) * (
                r / r_edge
            ) ** (k + 1)

        rho_edge = rho_of_r(r_edge)
        n_intervals = int(np.ceil(rho_edge))
        drho = rho_edge / n_intervals
        r_fine = np.linspace(0, r_edge, 20 * n_intervals + 1)
        r = np.interp(np.arange(n_intervals + 1) * drho, rho_of_r(r_fine), r_fine)
        r[-1] = r_edge

        rho_p = 1 / dr_centre + (1 / dr_edge - 1 / dr_centre) * (r / r_edge) ** k
        rho_pp = k * (1 / dr_edge - 1 / dr_centre) * r ** (k - 1) / r_edge**k

        slope = (r_eq[-1] - r_eq[-2]) / (rhop_eq[-1] - rhop_eq[-2])
        rhop = np.where(
            r <= r_lcfs,
            np.interp(r, r_eq, rhop_eq),
            rhop_eq[-1] + (r - r_lcfs) / slope,
        )
        return dict(
            r=r,
            rhop=rhop,
            # Mapping coordinate between equilibria: rhop inside the LCFS and
            # normalised distance from the LCFS in the SOL
            x=np.where(r <= r_lcfs, rhop, 1 + (r - r_lcfs) / (r_edge - r_lcfs)),
            r_lcfs=r_lcfs,
            r_edge=r_edge,
            p=rho_p / (2 * drho),
            q=rho_pp / (2 * drho),
            rmag=float(
                self.equilibrium.R_mag.interp(
                    t=np.clip(
                        time,
                        self.equilibrium.t.min().values,
                        self.equilibrium.t.max().values,
                    )
                )
            ),
        )

    # --------------------------------------------------------------- profiles
    @staticmethod
    def _remap_to_grid(
        n_ions: np.ndarray, grid_old: dict, grid_new: dict
    ) -> np.ndarray:
        """
        Carry the ion densities over to the grid of a new equilibrium conserving
        the number of particles of each ion stage. Particles are mapped with the
        coordinate x = rhop inside the LCFS (they stay on their flux surface) and
        x = 1 + (r - r_LCFS) / bound_sep in the SOL (fixed distance from the LCFS),
        so that n_new(x) = n_old(x) * (dV_old/dx) / (dV_new/dx), with
        V = 2 pi^2 R_axis r^2.
        """
        x_old, x_new = grid_old["x"], grid_new["x"]
        volume_old = 2 * np.pi**2 * grid_old["rmag"] * grid_old["r"] ** 2
        volume_new = 2 * np.pi**2 * grid_new["rmag"] * grid_new["r"] ** 2
        dV_dx_old = np.interp(x_new, x_old, np.gradient(volume_old, x_old))
        dV_dx_new = np.gradient(volume_new, x_new)

        weights_old = FractionalAbundanceTransport._volume_weights(grid_old)
        weights_new = FractionalAbundanceTransport._volume_weights(grid_new)
        n_new = np.array([np.interp(x_new, x_old, n) for n in n_ions])
        n_new *= dV_dx_old / dV_dx_new
        # Correct the residual discretisation error so that each stage is conserved
        N_old = n_ions @ weights_old
        N_new = n_new @ weights_new
        scale = np.divide(N_old, N_new, out=np.ones_like(N_old), where=N_new > 0)
        return n_new * scale[:, None]

    @staticmethod
    def _at_time(data: DataArray, time: float) -> DataArray:
        """Linear interpolation in time, constant outside the time range."""
        if "t" not in data.dims:
            return data
        if data.t.size == 1:
            return data.isel(t=0)
        return data.interp(t=np.clip(time, data.t.min().values, data.t.max().values))

    def _profile_on_grid(
        self, profile: DataArray, time: float, grid: dict
    ) -> np.ndarray:
        """Interpolate a (t, rhop) or (rhop) profile at the given time onto the grid."""
        profile = self._at_time(profile, time)
        return np.interp(grid["rhop"], profile.rhop.values, profile.values)

    def _transport_on_grid(self, coeff: DataArray, time: float, grid: dict):
        """D_z or V_z on the grid, held constant beyond the input rhop range."""
        coeff = self._at_time(coeff, time)
        return np.interp(grid["rhop"], coeff.rhop.values, coeff.values)

    def _rates_on_grid(self, Te: np.ndarray, Ne: np.ndarray) -> dict:
        """ADAS rate coefficients (m^3/s), log-log interpolated and clipped to range."""
        rates = {}
        for key in ["scd", "acd", "ccd"]:
            data = getattr(self, key)
            if data is None:
                rates[key] = np.zeros((self.nq - 1, Te.size))
                continue
            te_coord = data.electron_temperature.values
            ne_coord = data.electron_density.values
            _Te = np.clip(Te, te_coord.min(), te_coord.max())
            _Ne = np.clip(Ne, ne_coord.min(), ne_coord.max())
            log_data = np.log10(np.clip(data, 1.0e-99, None)).assign_coords(
                electron_temperature=np.log10(te_coord),
                electron_density=np.log10(ne_coord),
            )
            log_rate = log_data.interp(
                electron_temperature=xr.DataArray(np.log10(_Te), dims="x"),
                electron_density=xr.DataArray(np.log10(_Ne), dims="x"),
            )
            rates[key] = 10 ** log_rate.transpose("ion_charge", "x").values
        return rates

    def _build_coefficients(self, time: float, grid: dict) -> dict:
        Te = self._profile_on_grid(self.Te, time, grid)
        Ne = self._profile_on_grid(self.Ne, time, grid)
        Nn = self._profile_on_grid(self.Nn, time, grid)
        # SOL: D and v held at their LCFS values (continuous flux and gradient)
        sol = grid["r"] > grid["r_lcfs"]
        D = self._transport_on_grid(self.D_z, time, grid)
        D[sol] = np.interp(grid["r_lcfs"], grid["r"], D)
        v = self._transport_on_grid(self.V_z, time, grid)
        v[sol] = np.interp(grid["r_lcfs"], grid["r"], v)
        decay_length = self._decay_length(D, Te, grid)

        rates = self._rates_on_grid(Te, Ne)
        # S[z]: ionisation z -> z+1, alpha[z]: recombination z+1 -> z  (1/s)
        S = Ne * rates["scd"]
        alpha = Ne * rates["acd"]
        if "ccd" in rates:
            alpha = alpha + Nn * rates["ccd"]

        source_unit, n_neutral_unit = self._neutral_source(grid, S[0])
        return dict(
            D=D,
            v=v,
            S=S,
            alpha=alpha,
            decay_length=decay_length,
            source_unit=source_unit,
            n_neutral_unit=n_neutral_unit,
        )

    def _decay_length(self, D: np.ndarray, Te: np.ndarray, grid: dict) -> float:
        """
        Decay length of the density beyond the last grid point (m):
        lambda = sqrt(D_LCFS tau_SOL), with tau_SOL = L / (M c_s) the parallel
        residence time in the SOL and c_s = sqrt(2 Te_LCFS / m_i) (Ti = Te).
        """
        cfg = self.config
        D_lcfs = np.interp(grid["r_lcfs"], grid["r"], D)
        Te_lcfs = np.interp(grid["r_lcfs"], grid["r"], Te)
        c_s = np.sqrt(2 * Te_lcfs * ELEMENTARY_CHARGE / self.main_ion_mass)
        tau_sol = cfg["connection_length"] / (cfg["SOL_mach"] * c_s)
        return float(np.sqrt(D_lcfs * tau_sol))

    def _neutral_source(self, grid: dict, S0: np.ndarray):
        """
        Neutral impurity density and ionisation source of the first stage for
        neutrals entering at the last grid point (eqs. 1.57-1.60), normalised to
        an influx of one particle per second.
        """
        r = grid["r"]
        r_source = grid["r_edge"]
        v0 = np.sqrt(
            2
            * self.config["imp_source_energy_eV"]
            * ELEMENTARY_CHARGE
            / self.impurity_mass
        )

        ionisation_rate = S0 / v0
        integral = cumulative_trapezoid(ionisation_rate[::-1], -r[::-1], initial=0)[
            ::-1
        ]
        _r = np.clip(r, r[1], None)
        shape = (r_source / _r) * np.exp(-integral)
        Q = shape * S0

        volume_factor = 4 * np.pi**2 * grid["rmag"]
        total = trapezoid(Q * r, r) * volume_factor
        norm = 1.0 / total if total > 0 else 0.0
        return Q * norm, shape * norm

    # ------------------------------------------------------------ time stepping
    def _time_steps(self, t_start: float, t_end: float) -> np.ndarray:
        """Time steps from the STRAHL/Aurora cycle definition of the first interval."""
        timing = self.config["timing"]
        dt = float(timing["dt_start"][0])
        increase = float(timing["dt_increase"][0])
        steps_per_cycle = int(timing["steps_per_cycle"][0])
        steps = []
        t = t_start
        while t < t_end - 1e-12:
            for _ in range(steps_per_cycle):
                _dt = min(dt, t_end - t)
                if _dt <= 1e-12:
                    break
                steps.append(_dt)
                t += _dt
            dt *= increase
        return np.array(steps)

    def _evolve(
        self,
        n_ions: np.ndarray,
        t_start: float,
        t_end: float,
        grid: dict,
        coeffs: dict,
        remap: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """
        Lackner scheme with split half steps (ascending, then descending z).
        The neutral influx of each step is the external source plus the fraction
        R (recycling) of the particles leaving through the last grid point in the
        same step. These are the change of the particle content not due to the
        neutral influx and to the recombination of the first ion stage, so that
        R = 1 recycles exactly the particles that left the plasma.
        Returns the ion densities and the neutral influx of the last step.
        """
        source_rate = self.config["source_rate"]
        recycling = self.config["recycling"]
        weights = self._volume_weights(grid)
        influx = source_rate
        t = t_start
        for dt in self._time_steps(t_start, t_end):
            n_old = n_ions
            N_old = float(n_old.sum(0) @ weights)
            for _ in range(50):
                source = coeffs["source_unit"] * influx
                n_half = self._half_step(n_old, dt / 2, grid, coeffs, source, True)
                n_ions = self._half_step(n_half, dt / 2, grid, coeffs, source, False)
                # Recombination of the first ion stage is explicit in (I) and
                # implicit in (II): densities at the start and end of the step
                recombination = float(
                    (coeffs["alpha"][0] * 0.5 * (n_old[0] + n_ions[0])) @ weights
                )
                N_new = float(n_ions.sum(0) @ weights)
                wall_loss = (N_old - N_new) / dt + influx - recombination
                new_influx = source_rate + recycling * wall_loss
                converged = abs(new_influx - influx) <= 1e-12 * abs(new_influx)
                influx = new_influx
                if recycling == 0 or converged:
                    break
            t += dt
            n_mean = 0.25 * (n_old + 2 * n_half + n_ions)
            self._balance.append(
                dict(
                    t=t,
                    dt=dt,
                    N_ions=N_new,
                    N_neutrals=float(coeffs["n_neutral_unit"] @ weights) * influx,
                    N_SOL=self._sol_content(n_ions, grid),
                    decay_length=coeffs["decay_length"],
                    equilibrium_change=remap,
                    source=source_rate * dt,
                    recycled_source=recycling * wall_loss * dt,
                    wall_loss=wall_loss * dt,
                    wall_loss_analytic=self._wall_flux(n_mean, grid, coeffs) * dt,
                    recombination_loss=recombination * dt,
                )
            )
            remap = 0.0
        return n_ions, influx

    @staticmethod
    def _volume_weights(grid: dict) -> np.ndarray:
        """Trapezoidal volume elements dV = 4 pi^2 R_axis r dr on the grid (m^3)."""
        r = grid["r"]
        dr = np.diff(r)
        w = np.zeros_like(r)
        w[:-1] += dr / 2 * r[:-1]
        w[1:] += dr / 2 * r[1:]
        return 4 * np.pi**2 * grid["rmag"] * w

    def _wall_flux(self, n_ions: np.ndarray, grid: dict, coeffs: dict) -> float:
        """
        Analytic particle flux through the last grid point (particles/s), with the
        density decaying beyond it with the decay length lambda (eq. 1.35):
        (D / lambda + v) n_edge A_edge.
        """
        lam = coeffs["decay_length"]
        D_edge, v_edge = coeffs["D"][-1], coeffs["v"][-1]
        area_edge = 4 * np.pi**2 * grid["rmag"] * grid["r"][-1]
        return float((D_edge / lam + v_edge) * n_ions[:, -1].sum() * area_edge)

    def _sol_content(self, n_ions: np.ndarray, grid: dict) -> float:
        """Impurity ions between the LCFS and the last grid point (diagnostic)."""
        weights = self._volume_weights(grid)
        sol = grid["r"] > grid["r_lcfs"]
        return float((n_ions.sum(0) * weights)[sol].sum())

    def _build_particle_balance(self) -> xr.Dataset:
        """
        Time history of the impurity ion particle balance (particles, particles/s).
        N_expected = time-integrated [external source + recycled source - wall loss
        - recombination of the first ion stage] + change of particle content when
        the ions are carried over to the equilibrium of the next output time.
        balance_error = N_ions - N_expected. The wall loss is the number of
        particles leaving through the last grid point in the discretised scheme,
        while wall_loss_analytic = (D / lambda + v) n_edge A_edge; their difference
        is the discretisation error of the boundary flux. N_SOL is the number of
        ions between the LCFS and the last grid point (included in N_ions).
        """
        df = pd.DataFrame(self._balance).set_index("t")
        balance = xr.Dataset.from_dataframe(df).rename(t="time")
        terms = [
            "source",
            "recycled_source",
            "wall_loss",
            "wall_loss_analytic",
            "recombination_loss",
        ]
        for key in terms:
            balance[f"{key}_integral"] = balance[key].cumsum("time")
            balance[f"{key}_rate"] = balance[key] / balance["dt"]
        balance["equilibrium_change_integral"] = balance["equilibrium_change"].cumsum(
            "time"
        )
        balance["N_expected"] = (
            balance["source_integral"]
            + balance["recycled_source_integral"]
            - balance["wall_loss_integral"]
            - balance["recombination_loss_integral"]
            + balance["equilibrium_change_integral"]
        )
        balance["balance_error"] = balance["N_ions"] - balance["N_expected"]
        # Normalised to all particles injected (external + recycled)
        balance["relative_balance_error"] = balance["balance_error"] / (
            balance["source_integral"] + balance["recycled_source_integral"]
        )
        return balance.drop_vars(terms + ["equilibrium_change"])

    def _transport_matrix(self, dt: float, grid: dict, coeffs: dict):
        """
        Tridiagonal Crank-Nicolson coefficients a, b, c (eqs. 1.47, 1.51, 1.55),
        common to all ion stages when D and v do not depend on z.
        """
        r, p, q = grid["r"], grid["p"], grid["q"]
        D, v = coeffs["D"], coeffs["v"]
        n = r.size
        a = np.zeros(n)
        b = np.zeros(n)
        c = np.zeros(n)

        i = slice(1, n - 1)
        dD = D[2:] - D[:-2]
        dv = v[2:] - v[:-2]
        K = (q[i] + p[i] / r[i]) * D[i] + p[i] ** 2 * dD - p[i] * v[i]
        L = v[i] / r[i] + p[i] * dv
        a[i] = -2 * p[i] ** 2 * D[i] * dt + dt / 2 * K
        b[i] = 1 + 4 * p[i] ** 2 * D[i] * dt + dt / 2 * L
        c[i] = -4 * p[i] ** 2 * D[i] * dt - a[i]

        # Axis (eqs. 1.49-1.51)
        dr = r[1] - r[0]
        b[0] = 1 + 2 * dt * D[0] / dr**2 + dt * (v[1] - v[0]) / dr
        c[0] = -2 * dt * D[0] / dr**2

        # Last grid point with decay length lambda beyond it (eqs. 1.35, 1.52-1.55)
        k = n - 1
        lam = coeffs["decay_length"]
        pk, qk = p[k], q[k]
        a[k] = -4 * pk**2 * D[k] * dt
        b[k] = (
            1
            + 4 * pk**2 * D[k] * dt * (1 + 1 / (2 * pk * lam))
            + dt / (2 * pk * lam) * ((qk + pk / r[k]) * D[k] - pk * v[k])
            + dt / 2 * v[k] / r[k]
        )
        return a, b, c

    def _half_step(
        self,
        n_old: np.ndarray,
        dt: float,
        grid: dict,
        coeffs: dict,
        Q: np.ndarray,
        ascending: bool,
    ) -> np.ndarray:
        """
        One Lackner step (eqs. 1.45-1.48). Ascending: implicit ionisation /
        explicit recombination (I). Descending: explicit ionisation / implicit
        recombination (II). n_old[j] is the density of ion stage z = j + 1.
        """
        a, b, c = self._transport_matrix(dt, grid, coeffs)
        S, alpha = coeffs["S"], coeffs["alpha"]
        n_stages = n_old.shape[0]
        n_new = n_old.copy()

        def old_rhs(n):
            d = (2 - b) * n
            d[1:] -= a[1:] * n[:-1]
            d[:-1] -= c[:-1] * n[1:]
            return d

        order = range(n_stages) if ascending else range(n_stages - 1, -1, -1)
        for j in order:
            z = j + 1
            S_z = S[z] if z < self.nq - 1 else 0.0
            alpha_zm1 = alpha[z - 1]
            alpha_z = alpha[z] if z < self.nq - 1 else 0.0
            d = old_rhs(n_old[j])

            if z == 1:
                gain_ion = Q
                gain_ion_new = Q
            else:
                gain_ion = S[z - 1] * n_old[j - 1]
                gain_ion_new = S[z - 1] * n_new[j - 1]
            n_up_old = n_old[j + 1] if j + 1 < n_stages else 0.0
            n_up_new = n_new[j + 1] if j + 1 < n_stages else 0.0

            if ascending:
                bR = dt * S_z
                dR = dt * (gain_ion_new + alpha_z * n_up_old - alpha_zm1 * n_old[j])
            else:
                bR = dt * alpha_zm1
                dR = dt * (gain_ion + alpha_z * n_up_new - S_z * n_old[j])

            ab = np.zeros((3, b.size))
            ab[0, 1:] = c[:-1]
            ab[1] = b + bR
            ab[2, :-1] = a[1:]
            n_new[j] = solve_banded((1, 1), ab, d + dR)

        return np.clip(n_new, 0, None)
