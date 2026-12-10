from typing import Tuple

import matplotlib.pylab as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
import xarray as xr
from xarray import DataArray

from indica.converters import LineOfSightTransform
from indica.numpy_typing import ArrayLike
from indica.numpy_typing import LabeledArray
from indica.operators.centrifugal_asymmetry import centrifugal_asymmetry_2d_map

DataArrayCoords = Tuple[DataArray, DataArray]


class InvertPoloidalAsymmetry:
    def __init__(
        self,
        knots: LabeledArray = [0, 0.2, 0.5, 0.9, 1.0],
        xspl: ArrayLike = np.linspace(0, 1.05, 51),
        fit_asymmetry: bool = True,
        bounds_profile: tuple = (0, np.inf),
        bounds_asymmetry: tuple = (-np.inf, np.inf),
        bc_profile: str = "clamped",
        bc_asymmetry: str = "natural",
        default_perc_err: float = 0.05,
    ):

        # xknots must include 0, 1, and rho_max
        rho_max = np.max(xspl)
        _xknots = np.append(np.array(knots), [0.0, 1.0, rho_max])
        _xknots = np.unique(np.sort(_xknots))
        xknots = _xknots[np.where((_xknots >= -0) * (_xknots <= rho_max))[0]]

        # Profile knots to scan <= 1.
        mask_profile = (xknots >= 0) * (xknots <= 1.0)
        indx_profile = np.where(mask_profile)[0]
        nknots_profile = len(indx_profile)

        # Define optimisation bounds
        lbounds = np.array([bounds_profile[0]] * nknots_profile)
        ubounds = np.array([bounds_profile[1]] * nknots_profile)

        if fit_asymmetry:
            # Asymmetry knots to scan >0 and <1.
            mask_asymmetry = (xknots > 0) * (xknots < 1.0)
            indx_asymmetry = np.where(mask_asymmetry)[0] + indx_profile[-1]
            nknots_asymmetry = len(indx_asymmetry)

            lbounds = np.append(lbounds, [bounds_asymmetry[0]] * nknots_asymmetry)
            ubounds = np.append(ubounds, [bounds_asymmetry[1]] * nknots_asymmetry)
        else:
            mask_asymmetry = None
            indx_asymmetry = None

        self.fit_asymmetry = fit_asymmetry
        self.xspl = xspl
        self.xknots = xknots
        self.nknots = np.size(xknots)
        self.bounds = (lbounds, ubounds)
        self.mask_profile = mask_profile
        self.mask_asymmetry = mask_asymmetry
        self.indx_profile = indx_profile
        self.indx_asymmetry = indx_asymmetry
        self.bc_profile = bc_profile
        self.bc_asymmetry = bc_asymmetry
        self.default_perc_err = default_perc_err

    def __call__(
        self,
        los_integral: DataArray,
        los_transform: LineOfSightTransform,
        valid_channels: list = None,
        t: LabeledArray = None,
        debug: bool = False,
    ):
        """
        Estimates the poloidal distribution from line-of-sight integrals
        assuming the local quantity is poloidally asymmetric following
        Wesson's formula.

        Parameters
        ----------
        los_integral
            Measured LOS-integral from e.g. a pinhole camera.
        los_transform
            Line of sight transform for the forward model (must already have
            assigned equilibrium)
        valid_channels
            Boolean list telling the code which channels should be used (1)
            for the inference and which should be discarded (0)
        knots
            The spline knots to use when fitting the emissivity data.
        """

        coords = [("rhop", self.xspl)]
        mask_profile, mask_asymmetry = self.mask_profile, self.mask_asymmetry
        indx_profile, indx_asymmetry = self.indx_profile, self.indx_asymmetry
        xknots, xspl = self.xknots, self.xspl
        equilibrium = los_transform.equilibrium
        bc_profile, bc_asymmetry = self.bc_profile, self.bc_asymmetry

        if valid_channels is None:
            valid_channels = np.full_like(los_integral.channel.data, 1.0)
        else:
            assert len(valid_channels) == len(los_integral.channel)

        use_channels = np.where(valid_channels)[0]

        def evaluate(xknots, yconcat):
            """
            1. Separate profile and asymmetry knots + add boundaries
                asymmetry(rho>=1)
            2. Initialize and call splines.
            3. Map profile and asymmetry to 2D
            """
            yprofile = yconcat[indx_profile]
            yprofile = np.append(yprofile, 0.0)
            profile_spline = CubicSpline(
                xknots,
                yprofile,
                0,
                bc_profile,
            )
            profile_to_map = DataArray(profile_spline(xspl), coords=coords)
            profile_to_map = xr.where(profile_to_map >= 0, profile_to_map, 0.0)

            if self.fit_asymmetry:
                yasymmetry = yconcat[indx_asymmetry]
                yasymmetry = np.append(yasymmetry[0], yasymmetry)
                yasymmetry = np.append(yasymmetry, [yasymmetry[-1], yasymmetry[-1]])
                asymmetry_spline = CubicSpline(
                    xknots,
                    yasymmetry,
                    0,
                    bc_asymmetry,
                )
                asymmetry_parameter = DataArray(asymmetry_spline(xspl), coords=coords)
            else:
                asymmetry_parameter = xr.full_like(profile_to_map, 0.0)

            profile_2d = centrifugal_asymmetry_2d_map(
                profile_to_map,
                asymmetry_parameter,
                equilibrium=equilibrium,
                t=t,
            )

            return profile_2d, profile_to_map, asymmetry_parameter

        def residuals(yknots_concat):
            """
            Calculate the residuals to minimize
            """
            profile_2d, _, _ = evaluate(xknots, yknots_concat)
            _bckc = los_transform.integrate_on_los(profile_2d, t=t)
            return (_data[use_channels] - _bckc[use_channels]) / _error[use_channels]

        if t is None:
            t = los_integral.t.values
        else:
            t = los_integral.t.interp(t=t).values

        if hasattr(los_integral, "error"):
            error = los_integral.error
        else:
            error = los_integral * self.default_perc_err

        # Make sure error is > 0 to avoid residuals -> inf
        error = xr.where(error > 0, error, np.nan)
        error = xr.where(np.isfinite(error), error, error.min())

        self.t = np.array(t, ndmin=1)
        self.los_transform = los_transform
        self.data = los_integral
        self.error = error

        # Normalise to have similar ranges for profile and asymmetry
        norm_factor = los_integral.max().values
        data = los_integral / norm_factor
        error = error / norm_factor

        profile = []
        asymmetry = []
        profile_2d = []
        bckc = []
        for t in self.t:
            _data = data.sel(t=t).values
            _error = error.sel(t=t).values
            _x = np.arange(len(_data))

            if debug:
                plt.ioff()
                plt.figure()
                plt.errorbar(_x, _data, _error, marker="o")

            # Initial guesses
            _guess_profile = data.sel(t=self.t[0]).mean().values
            guess_profile = np.full_like(xknots, _guess_profile)
            yconcat = guess_profile[mask_profile]

            if self.fit_asymmetry:
                _guess_asymmetry = 0.0
                guess_asymmetry = np.full_like(xknots, _guess_asymmetry)
                yconcat = np.append(yconcat, guess_asymmetry[mask_asymmetry])

            fit = least_squares(
                residuals,
                yconcat,
                bounds=self.bounds,
                verbose=debug,
            )
            yconcat = fit.x

            _profile_2d, _profile_to_map, _asymmetry_parameter = evaluate(
                xknots, yconcat
            )
            _bckc = los_transform.integrate_on_los(_profile_2d, t=t)
            if debug:
                plt.plot(_x, _bckc, linewidth=2)
                plt.show()

            profile.append(_profile_to_map)
            asymmetry.append(_asymmetry_parameter)
            profile_2d.append(_profile_2d)
            bckc.append(_bckc)

        profile = xr.concat(profile, "t") * norm_factor
        profile_2d = xr.concat(profile_2d, "t") * norm_factor
        bckc = xr.concat(bckc, "t") * norm_factor
        if self.fit_asymmetry:
            asymmetry = xr.concat(asymmetry, "t")
        else:
            asymmetry = xr.full_like(profile, 0.0)

        return profile_2d, bckc, profile, asymmetry
