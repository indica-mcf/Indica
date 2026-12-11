from copy import deepcopy
from getpass import getuser
from pathlib import Path
from typing import Dict
from typing import Optional
from typing import Tuple

from freeqdsk.geqdsk import GeqdskDataDict
from freeqdsk.geqdsk import write
import numpy as np
import xarray as xr
from xarray import apply_ufunc
from xarray import DataArray

from indica.utilities import assign_datatype
from indica.utilities import check_time_present
from .numpy_typing import FloatOrDataArray
from .numpy_typing import LabeledArray
from .numpy_typing import OnlyArray

_FLUX_TYPES = ["poloidal", "toroidal"]
GEQDSK_DIR = f"/home/{getuser()}/.indica/geqdsks/"


class Equilibrium:
    """Class to hold and map equilibrium data.

    equilibrium_data
        Collection of equilibrium data
    R_shift
        Radial shift to test diagnostic mapping (positive for diagnostics)
        Either a float for all time slices or a DataArray with coord 't'
    z_shift
        Vertical z shift to test diagnostic mapping (positive for diagnostics)
        Either a float for all time slices or a DataArray with coord 't'

    TODO: should this class go in a sub-folder??
    """

    def __init__(
        self,
        equilibrium_data: Dict[str, DataArray],
        R_shift: FloatOrDataArray = 0.0,
        z_shift: FloatOrDataArray = 0.0,
    ):
        self.f: DataArray
        self.psi: DataArray
        self.psi_norm: DataArray
        self.psi_boundary: DataArray
        self.psi_axis: DataArray
        self.phi: DataArray
        self.R_boundary: DataArray
        self.z_boundary: DataArray
        self.R_mag: DataArray
        self.z_mag: DataArray
        self.R_geo: DataArray
        self.z_geo: DataArray

        self._data = equilibrium_data
        # Assign all equilibrium data as class attributes
        for k, v in equilibrium_data.items():
            setattr(self, k, v)

        # Substitute coordinates "psin" with "rhop"
        self.rhop = np.sqrt(self.psi_norm)
        for k, v in equilibrium_data.items():
            if "psi_norm" in v.dims:
                setattr(
                    self,
                    k,
                    v.assign_coords(rhop=("psi_norm", self.rhop.data))
                    .swap_dims({"psi_norm": "rhop"})
                    .drop_vars("psi_norm"),
                )

        # Calculate volume and area if darea_dpsi_n and dvol_dpsi_n are given
        if not hasattr(self, "volume") and hasattr(self, "dvol_dpsi_n"):
            dpsin = self.psi_norm[1] - self.psi_norm[0]
            self.volume = (self.dvol_dpsi_n * dpsin).cumsum("rhop")
        if not hasattr(self, "area") and hasattr(self, "darea_dpsi_n"):
            dpsin = self.psi_norm[1] - self.psi_norm[0]
            self.area = (self.darea_dpsi_n * dpsin).cumsum("rhop")

        # Calculate upper and lower boundaries
        self.zx_up = self.z_boundary.min("index")
        self.zx_low = self.z_boundary.max("index")

        # Calculate rho-toroidal and 2D rho matrix
        self.rhot = np.sqrt(
            (self.phi - self.phi.sel(rhop=0.0))
            / (self.phi.sel(rhop=1.0) - self.phi.sel(rhop=0.0))
        )
        self.rhop = np.sqrt(
            (self.psi - self.psi_axis) / (self.psi_boundary - self.psi_axis)
        )

        # TODO: shift of equilibrium is a bad idea, but useful...
        #   - psi (R, z) is restricted to new limits to avoid NaNs
        #   - volume is not changed so is inconsistent!
        if isinstance(R_shift, float):
            R_offset = xr.full_like(self.t, R_shift)
        else:
            R_offset = R_shift.interp(t=self.t, kwargs={"fill_value": 0})
        if isinstance(z_shift, float):
            z_offset = xr.full_like(self.t, z_shift)
        else:
            z_offset = z_shift.interp(t=self.t, kwargs={"fill_value": 0})

        self.R_offset = xr.where(np.isfinite(R_offset), R_offset, 0)
        self.z_offset = xr.where(np.isfinite(z_offset), z_offset, 0)
        if np.any(np.abs(R_offset) > 0) or np.any(np.abs(z_offset) > 0):
            R_new = self.psi.R + self.R_offset
            z_new = self.psi.z + self.z_offset
            R_range = slice(np.min(R_new), np.max(R_new))
            z_range = slice(np.min(z_new), np.max(z_new))
            self.psi = self.psi.interp(R=R_new, z=z_new).sel(R=R_range, z=z_range)
            self.rhop = self.rhop.interp(R=R_new, z=z_new).sel(R=R_range, z=z_range)
            self.R_mag -= self.R_offset
            self.z_mag -= self.z_offset
            self.R_geo -= self.R_offset
            self.z_geo -= self.z_offset
            self.R_boundary -= self.R_offset
            self.z_boundary -= self.z_offset
            self.zx_low -= self.z_offset
            if hasattr(self, "R_inboard"):
                self.R_inboard -= self.R_offset
            if hasattr(self, "R_outboard"):
                self.R_outboard -= self.R_offset

        if np.any(np.isnan(self.rhop)):
            self.rhop = xr.where(self.rhop > 0, self.rhop, 0.0)
        self.t = self.rhop.t
        self.Rmin = min(self.rhop.coords["R"])
        self.Rmax = max(self.rhop.coords["R"])
        self.zmin = min(self.rhop.coords["z"])
        self.zmax = max(self.rhop.coords["z"])
        self.corner_angles = [
            np.arctan2(self.zmin - self.z_mag, self.Rmax - self.R_mag) % (2 * np.pi),
            np.arctan2(self.zmax - self.z_mag, self.Rmax - self.R_mag) % (2 * np.pi),
            np.arctan2(self.zmax - self.z_mag, self.Rmin - self.R_mag) % (2 * np.pi),
            np.arctan2(self.zmin - self.z_mag, self.Rmin - self.R_mag) % (2 * np.pi),
        ]

    def Bfield(
        self,
        R: LabeledArray,
        z: LabeledArray,
        t: Optional[LabeledArray] = None,
        full_Rz: bool = False,
    ) -> Tuple[LabeledArray, LabeledArray, LabeledArray, LabeledArray]:
        """
        Magnetic field components at the desired time and location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).

        full_Rz - set to True if you want a 2D map on input R and z
        """

        if t is not None:
            check_time_present(t, self.t)
        else:
            t = self.rhop.coords["t"]

        _psi = self.psi.interp(t=t, method="nearest", assume_sorted=True)
        _f = self.f.interp(t=t, method="nearest", assume_sorted=True)
        _R_mag = self.R_mag.interp(t=t, method="nearest", assume_sorted=True)
        _rhop, _, _ = self.flux_coords(R, z, t)

        _R = deepcopy(R)
        _z = deepcopy(z)
        if full_Rz:
            # To return Bfield on a 2D (R, z) grid
            _R = DataArray(np.array(_R), coords={"R": np.array(R)})
            _z = DataArray(np.array(_z), coords={"z": np.array(z)})

        dpsi_dR = _psi.differentiate("R").interp(R=_R, z=_z)
        dpsi_dz = _psi.differentiate("z").interp(
            R=_R,
            z=_z,
        )

        b_R = -(np.float64(1.0) / _R) * dpsi_dz  # type: ignore
        b_R = b_R.T
        assign_datatype(b_R, "radial_magnetic_field")

        b_z = (np.float64(1.0) / _R) * dpsi_dR  # type: ignore
        b_z = b_z.T
        assign_datatype(b_z, "vertical_magnetic_field")

        _rhop = xr.where(_rhop > np.float64(0.0), _rhop, np.float64(-1.0) * _rhop)

        # Calculate Bt on magnetic axis,
        # then over R and expand to (R, z) grid,
        # and finally interpolate on desired R and z
        f = _f.interp(rhop=0).drop_vars("rhop")
        f.name = self.f.name
        b_T_R_mag = f / _R_mag
        _b_T = b_T_R_mag * _R_mag / self.rhop.R
        b_T = _b_T.expand_dims(dim={"z": self.rhop.z}).interp(R=_R, z=_z)
        assign_datatype(b_T, "toroidal_magnetic_field")

        return b_R, b_z, b_T, t

    def Btot(
        self,
        R: LabeledArray,
        z: LabeledArray,
        t: Optional[LabeledArray] = None,
        full_Rz: bool = False,
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        Total magnetic field at the desired time and location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).
        """
        b_R, b_z, b_T, t = self.Bfield(R, z, t, full_Rz=full_Rz)
        b_Tot = np.sqrt(
            b_R ** np.float64(2.0) + b_z ** np.float64(2.0) + b_T ** np.float64(2.0)
        )
        b_Tot.name = "Total Magnetic Field (T)"

        return b_Tot, t

    def Br(
        self, R: LabeledArray, z: LabeledArray, t: Optional[LabeledArray] = None
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        Radial magnetic field at the desired time and location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).
        """
        b_R, b_z, b_T, t = self.Bfield(R, z, t)

        return b_R, t

    def Bz(
        self, R: LabeledArray, z: LabeledArray, t: Optional[LabeledArray] = None
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        Vertical magnetic field at the desired time and location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).
        """
        b_R, b_z, b_T, t = self.Bfield(R, z, t)

        return b_z, t

    def Bt(
        self, R: LabeledArray, z: LabeledArray, t: Optional[LabeledArray] = None
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        Toroidal magnetic field at the desired time and location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).
        """
        b_R, b_z, b_T, t = self.Bfield(R, z, t)
        return b_T, t

    def Bp(
        self, R: LabeledArray, z: LabeledArray, t: Optional[LabeledArray] = None
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        Poloidal magnetic field at the desired time and location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).
        """
        b_R, b_z, b_T, t = self.Bfield(R, z, t)
        b_Pol = np.sqrt(b_R ** np.float64(2.0) + b_z ** np.float64(2.0))
        b_Pol.name = "Poloidal Magnetic Field (T)"
        return b_Pol, t

    def R_lfs(
        self,
        rho: LabeledArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        LFS major radius position of the given flux surface

        rho - Normalized flux coordinate values.
        t - Times (s).
        kind - Type of flux coordinate: "toroidal", "poloidal"
        """
        if t is None:
            R_outboard = self.R_outboard
            t = self.R_outboard.coords["t"]
        else:
            check_time_present(t, self.t)
            R_outboard = self.R_outboard.interp(t=t, method="nearest")
        rhop, _ = self.convert_flux_coords(rho, t, from_kind=kind, to_kind="poloidal")
        R = R_outboard.indica.interp2d(rhop=rhop, method="cubic")

        return R, t

    def R_hfs(
        self,
        rho: LabeledArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        HFS major radius position of the given flux surface

        rho - Normalized flux coordinate values.
        t - Times (s).
        kind - Type of flux coordinate: "toroidal", "poloidal"
        """
        if t is None:
            R_inboard = self.R_inboard
            t = self.R_inboard.coords["t"]
        else:
            check_time_present(t, self.t)
            R_inboard = self.R_inboard.interp(t=t, method="nearest")
        rhop, _ = self.convert_flux_coords(rho, t, from_kind=kind, to_kind="poloidal")
        R = R_inboard.indica.interp2d(rhop=rhop, method="cubic")

        return R, t

    def minor_radius(
        self,
        rho: LabeledArray,
        theta: LabeledArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[DataArray, LabeledArray]:
        """
        Minor radius of the given flux surface at a desired poloidal angle

        rho - Normalized flux coordinate values.
        theta - Poloidal angle.
        t - Times (s).
        kind - Type of flux coordinate: "toroidal", "poloidal"
        """
        ngrid = 100
        rhop, _ = self.convert_flux_coords(rho, t, from_kind=kind, to_kind="poloidal")
        theta = theta % (2 * np.pi)
        if t is not None:
            check_time_present(t, self.t)
            corner_angles = [
                angle.interp(t=t, method="nearest") for angle in self.corner_angles
            ]
            R0 = self.R_mag.interp(t=t, method="nearest")
            z0 = self.z_mag.interp(t=t, method="nearest")
            reference_rhos = self.rhop.interp(t=t, method="nearest")
            reference_rhos.name = self.rhop.name
        else:
            corner_angles = self.corner_angles
            R0 = self.R_mag
            z0 = self.z_mag
            reference_rhos = self.rhop
            t = self.rhop.coords["t"]
        minor_rad_max = apply_ufunc(
            lambda angle, corner1, corner2, corner3, corner4, R0, z0: (
                (self.Rmax - R0) / np.cos(angle)
                if angle > corner1 or angle <= corner2
                else (
                    (self.zmax - z0) / np.sin(angle)
                    if corner2 < angle <= corner3
                    else (
                        (self.Rmin - R0) / np.cos(angle)
                        if corner3 < angle <= corner4
                        else (self.zmin - z0) / np.sin(angle)
                    )
                )
            ),
            theta,
            corner_angles[0],
            corner_angles[1],
            corner_angles[2],
            corner_angles[3],
            R0,
            z0,
            vectorize=True,
        )
        minor_rads = DataArray(
            np.linspace(0.0, minor_rad_max, ngrid),
            dims=("r",) + minor_rad_max.dims,
            coords=minor_rad_max.coords,
        )
        R_grid = R0 + minor_rads * np.cos(theta)
        z_grid = z0 + minor_rads * np.sin(theta)
        fluxes_samples = reference_rhos.indica.interp2d(
            R=R_grid,
            z=z_grid,
            zero_coords={"R": R0, "z": z0},
            method="cubic",
            assume_sorted=True,
        ).rename("rhop")
        fluxes_samples.loc[{"r": 0}] = 0.0

        indices = fluxes_samples.indica.invert_root(rhop, "r", 0.0, method="cubic")
        return (
            minor_rads.indica.interp2d(r=indices, method="cubic", assume_sorted=True),
            t,
        )

    def flux_coords(
        self,
        R: OnlyArray,
        z: OnlyArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[DataArray, DataArray, LabeledArray]:
        """
        Normalised flux coordinate and angle at a given location in space.

        R - Major radius position (m).
        z - The vertical position (m).
        t - Times (s).
        kind - Type of flux coordinate: "toroidal", "poloidal"
        """

        if t is None:
            rhop = self.rhop
            R_ax = self.R_mag
            z_ax = self.z_mag
            t = self.rhop.coords["t"]
            z_x_point_low = self.zx_low
            z_x_point_up = self.zx_up
        else:
            check_time_present(t, self.t)
            rhop = self.rhop.interp(t=t, method="nearest")
            R_ax = self.R_mag.interp(t=t, method="nearest")
            z_ax = self.z_mag.interp(t=t, method="nearest")
            z_x_point_low = self.zx_low.interp(t=t, method="nearest")
            z_x_point_up = self.zx_up.interp(t=t, method="nearest")

        # TODO: rho and theta dimensions not in the same order...
        rhop = rhop.interp(R=R, z=z)
        theta = np.arctan2(
            z - z_ax,
            R - R_ax,
        )

        # Correct for any interpolation errors resulting in negative fluxes
        rhop = xr.where((rhop < 0.0) * (rhop > -1e-12), 0.0, rhop)

        if kind != "poloidal":
            rhop, t = self.convert_flux_coords(rhop, t, "poloidal", kind)

        # Set rho to be negative in the private flux region
        rhop = xr.where(
            (rhop < 1.0) * (z < z_x_point_low) * (z < z_x_point_up), -rhop, rhop
        )

        # Convert to desired normalised flux coordinate
        rho, _ = self.convert_flux_coords(rhop, t, from_kind="poloidal", to_kind=kind)

        return rho, theta, t

    def spatial_coords(
        self,
        rho: LabeledArray,
        theta: LabeledArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[LabeledArray, LabeledArray, LabeledArray]:
        """
        (R, z) coordinates of a flux surface given its (rho, theta).

        rho - Normalized flux coordinate values.
        theta - Poloidal angle.
        t - Times (s).
        kind - Type of flux coordinate: "toroidal", "poloidal"
        """
        rhop, _ = self.convert_flux_coords(rho, t, from_kind=kind, to_kind="poloidal")
        minor_rad, t = self.minor_radius(rhop, theta, t, kind)
        R0 = self.R_mag.interp(t=t, method="nearest")
        z0 = self.z_mag.interp(t=t, method="nearest")
        R = R0 + minor_rad * np.cos(theta)
        z = z0 + minor_rad * np.sin(theta)
        return R, z, t

    def convert_flux_coords(
        self,
        rho: LabeledArray,
        t: Optional[LabeledArray] = None,
        from_kind: Optional[str] = "poloidal",
        to_kind: Optional[str] = "toroidal",
    ) -> Tuple[LabeledArray, LabeledArray]:
        """
        Convert between normalized flux coordinates coordinate systems.

        rho - Normalized flux coordinate values.
        t - Times (s).
        from_kind - Input flux coordinate: "toroidal", "poloidal"
        to_kind - Output flux coordinate: "poloidal", "toroidal"
        """
        if from_kind == to_kind:
            return rho, t

        supported = ["poloidal", "toroidal"]
        if from_kind not in supported or to_kind not in supported:
            raise ValueError("kind must be either poloidal or toroidal")

        if t is not None:
            check_time_present(t, self.t)
            conversion = self.rhot.interp(t=t, method="nearest")
        else:
            conversion = self.rhot
            t = self.rhot.t

        if to_kind == "toroidal":
            _rho = conversion.indica.interp2d(
                rhop=np.abs(rho), method="cubic", assume_sorted=True
            )
        elif to_kind == "poloidal":
            _rho = conversion.indica.invert_interp(np.abs(rho), "rhop", method="cubic")

        return _rho, t

    def cross_sectional_area(
        self,
        rho: LabeledArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[DataArray, LabeledArray]:
        """
        Cross-sectional area of desired flux surface

        rho - Normalized flux coordinate values.
        t - Times (s).
        kind - Normalised flux coordinate type: "toroidal", "poloidal"
        """
        rhop, _ = self.convert_flux_coords(rho, t, from_kind=kind, to_kind="poloidal")
        if t is None:
            t = self.rhop.coords["t"]
        else:
            check_time_present(t, self.t)
        area = self.area.interp(rhop=rhop).interp(t=t)
        return area, t

    def enclosed_volume(
        self,
        rho: LabeledArray,
        t: Optional[LabeledArray] = None,
        kind: str = "poloidal",
    ) -> Tuple[DataArray, LabeledArray]:
        """
        Volume of desired flux surface

        rho - Normalized flux coordinate values.
        t - Times (s).
        kind - Normalised flux coordinate type: "toroidal", "poloidal"
        """
        rhop, _ = self.convert_flux_coords(rho, t, from_kind=kind, to_kind="poloidal")
        if t is None:
            t = self.rhop.coords["t"]
        else:
            check_time_present(t, self.t)
        volume = self.area.interp(rhop=rhop).interp(t=t)
        return volume, t

    def write_to_geqdsk(
        self,
        t_point: float,
        filename: str = None,
    ) -> str:

        t_idx = np.argmin(np.abs(self.t.values - t_point))

        # geqdsk requires the 1D profiles to have as many points as the R grid:
        # resample psi on an R grid with the same length as psi_N
        nx = self.f.rhop.size
        R_geqdsk = np.linspace(self.psi.R.min().values, self.psi.R.max().values, nx)
        psi = self.psi[t_idx].interp(R=R_geqdsk)

        # Boundary arrays are NaN-padded to a common length: resample the valid
        # points of the selected time on the full boundary index length
        R_bnd = self.R_boundary[t_idx].values
        z_bnd = self.z_boundary[t_idx].values
        valid = np.isfinite(R_bnd) & np.isfinite(z_bnd)
        n_bnd = R_bnd.size
        index_valid = np.linspace(0, 1, int(valid.sum()))
        index_geqdsk = np.linspace(0, 1, n_bnd)
        R_bnd = np.interp(index_geqdsk, index_valid, R_bnd[valid])
        z_bnd = np.interp(index_geqdsk, index_valid, z_bnd[valid])

        geqdsk_inputs = dict(
            comment="equilibrium default",
            shot=-1,
            bcentr=0,  # Dummy values
            pres=self.f[
                t_idx,
            ].values
            * 0,  # Dummy values
            qpsi=self.f[
                t_idx,
            ].values
            * 0,  # Dummy values
            fpol=self.f[
                t_idx,
            ].values,
            rdim=self.Rmax.values - self.Rmin.values,
            rleft=self.Rmin.values,
            rcentr=self.Rmin.values + (self.Rmax.values - self.Rmin.values) / 2,
            zdim=self.zmax.values - self.zmin.values,
            zmid=self.zmin.values + (self.zmax.values - self.zmin.values) / 2,
            zmin=self.zmin.values,
            rmagx=self.R_mag[t_idx].values,
            zmagx=self.z_mag[t_idx].values,
            simagx=self.psi_axis[t_idx].values,
            sibdry=self.psi_boundary[t_idx].values,
            cpasma=self.Ip[t_idx].values,
            nx=nx,
            ny=psi.z.shape[0],
            psi=psi.transpose("R", "z").values,  # Must be shape (nr, nz) for freeqdsk
            rbdry=R_bnd,
            zbdry=z_bnd,
        )
        geqdsk_data_dict = GeqdskDataDict(geqdsk_inputs)

        if filename is None:
            filename = f"default_equilibrium_{int(t_point*1000)}ms.txt"
        filepath = f"{GEQDSK_DIR}{filename}"
        Path(GEQDSK_DIR).mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as handle:
            write(geqdsk_data_dict, handle)

        return filepath
