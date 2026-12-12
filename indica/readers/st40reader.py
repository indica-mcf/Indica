"""Refactoring of data read from the database to build DataArrays"""

from typing import Any
from typing import Dict
from typing import Tuple

import numpy as np

from indica.configs.readers import ST40Conf
from indica.converters import CoordinateTransform
from indica.converters import LineOfSightTransform
from indica.converters import TransectCoordinates
from indica.converters import TrivialTransform
from indica.numpy_typing import RevisionLike
from indica.readers.datareader import DataReader
from indica.readers.mdsutils import MDSUtils


class ST40Reader(DataReader):
    """Class to read ST40 MDS+ data using MDSplus."""

    def __init__(
        self,
        pulse: int,
        tstart: float,
        tend: float,
        machine_conf=ST40Conf,
        reader_utils=MDSUtils,
        server: str = "smaug",
        tree: str = "ST40",
        verbose: bool = False,
        default_error: float = 0.05,
        **kwargs: Any,
    ):

        if tstart < 0:
            tstart = 0

        super().__init__(
            pulse,
            tstart,
            tend,
            machine_conf=machine_conf,
            reader_utils=reader_utils,
            default_error=default_error,
            server=server,
            verbose=verbose,
            **kwargs,
        )
        self.reader_utils = self.reader_utils(pulse, server, tree)

    def get_error(
        self,
        data: np.ndarray,
        uid: str,
        instrument: str,
        quantity: str,
        revision: RevisionLike,
        debug: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray], str, str]:
        try:
            return self.reader_utils.get_data(
                uid=uid,
                instrument=instrument,
                quantity=quantity + "_err",
                revision=revision,
            )
        except Exception as e:
            if debug:
                print(f"get_error error: {quantity + '_err'} ({e})")
            return np.full_like(data, self.default_error[0]), [], "", f"{e}"

    def _thomson_scattering(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        R = database_results["R"]
        database_results["channel"] = np.arange(len(R))
        database_results["z"] = R * 0.0
        database_results["x"] = R
        database_results["y"] = R * 0.0
        transform = assign_transect_transform(database_results)
        return database_results, transform

    def _profile_fits(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # TODO: R_data and zpos issues need to be fixed in the database
        if "zpos" not in database_results:
            database_results["z"] = np.full_like(database_results["R"], 0)
        if "R_data" in database_results:
            R_data = database_results["R_data"]
            if len(np.shape(R_data)) > 1:
                database_results["R_data"] = R_data[0, :]
            database_results["channel"] = np.arange(len(database_results["R_data"]))

        transform = assign_trivial_transform()
        return database_results, transform

    def _charge_exchange(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        database_results["channel"] = np.arange(len(database_results["x"]))
        database_results["element"] = ""
        if "wavelength" in database_results.keys():
            if len(np.shape(database_results["wavelength"])) > 1:
                database_results["wavelength"] = database_results["wavelength"][0, :]
            database_results["pixel"] = np.arange(len(database_results["wavelength"]))

        transform = assign_transect_transform(database_results)
        return database_results, transform

    def _spectrometer(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # Selecting used channels only

        _spectra = np.nansum(database_results["spectra"], axis=2)
        _spectra = np.nansum(_spectra, axis=0)
        _channel = np.arange(_spectra.size)
        has_data = np.where(
            np.isfinite(_spectra) * (_spectra > 0) * (_channel > 19) * (_channel < 27)
        )[0]

        database_results["channel_label"] = has_data
        database_results["channel"] = np.arange(has_data.size)
        database_results["spectra"] = database_results["spectra"][:, has_data, :]
        database_results["spectra_error"] = database_results["spectra_error"][
            :, has_data, :
        ]
        database_results["spectra_raw"] = database_results["spectra_raw"][
            :, has_data, :
        ]
        database_results["spectra_raw_error"] = database_results["spectra_raw_error"][
            :, has_data, :
        ]
        database_results["location"] = database_results["location"][has_data, :]
        database_results["direction"] = database_results["direction"][has_data, :]
        if len(np.shape(database_results["wavelength"])) > 1:
            database_results["wavelength"] = database_results["wavelength"][0, :]

        transform = assign_lineofsight_transform(database_results)
        return database_results, transform

    def _equilibrium(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # Add boundary index
        if "R_boundary" in database_results:
            database_results["index"] = np.arange(
                np.size(database_results["R_boundary"][0, :])
            )

        # Re-shape psi matrix
        if "psi" in database_results:
            database_results["psi"] = database_results["psi"].reshape(
                (
                    len(database_results["t"]),
                    len(database_results["z"]),
                    len(database_results["R"]),
                )
            )
        transform = assign_trivial_transform()
        return database_results, transform

    def _radiation(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        database_results["channel"] = np.arange(database_results["location"][:, 0].size)
        transform = assign_lineofsight_transform(database_results)
        return database_results, transform

    def _radiation_inversion(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        transform = assign_trivial_transform()
        return database_results, transform

    def _helike_spectroscopy(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        database_results["channel"] = np.arange(database_results["location"][:, 0].size)
        transform = assign_lineofsight_transform(database_results)
        return database_results, transform

    def _diode_filters(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        database_results["channel"] = np.arange(database_results["location"][:, 0].size)
        _labels = database_results["label"]
        if type(_labels[0]) == np.bytes_:
            database_results["label"] = np.array(
                [label.decode("UTF-8") for label in _labels]
            )
        else:
            database_results["label"] = _labels
        transform = assign_lineofsight_transform(database_results)
        return database_results, transform

    def _interferometry(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # TODO: info on number of passes must be saved to database
        # if database_results["instrument"] == "smmh":
        #     location = (location + location_r) / 2.0
        #     direction = (direction + direction_r) / 2.0
        database_results["passes"] = 2
        database_results["channel"] = np.arange(database_results["location"][:, 0].size)
        transform = assign_lineofsight_transform(database_results)
        return database_results, transform

    def _zeff(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        transform = assign_trivial_transform()
        return database_results, transform

    def _nbi(
        self,
        database_results: dict,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:

        database_results["beam_energy_components"] = [1, 2, 3]

        database_results["current_fraction"] = np.array(
            [
                database_results["current_fraction1"],
                database_results["current_fraction2"],
                database_results["current_fraction3"],
            ]
        ).T

        database_results["power_fraction"] = np.array(
            [
                database_results["power_fraction1"],
                database_results["power_fraction2"],
                database_results["power_fraction3"],
            ]
        ).T

        # TODO: Temporary fix, but must be sorted
        database_results["focal_length"] = np.mean(
            [database_results["focus_width"], database_results["focus_height"]]
        )
        transform = assign_lineofsight_transform(database_results)

        return database_results, transform

    def _astra(
        self,
        database_results: dict,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # TODO: Merge TRANSP/ASTRA/METIS readers once database structure sorted
        transform: CoordinateTransform = None

        if "R_boundary" in database_results:
            database_results["index"] = np.arange(
                np.size(database_results["R_boundary"][0, :])
            )

        if "psi" in database_results:
            database_results["psi"] = database_results["psi"].reshape(
                (
                    len(database_results["t"]),
                    len(database_results["z"]),
                    len(database_results["R"]),
                )
            )

        if "psin" in database_results:
            database_results["rhop"] = np.sqrt(database_results["psin"])

        if "omegator" in database_results and "vtor" not in database_results:
            database_results["vtor"] = (
                database_results["omegator"] * database_results["rmag"]
            )

        rescale = {"ne": 1.0e19, "te": 1.0e3, "ti": 1.0e3}
        for k, mult in rescale.items():
            if k in database_results:
                database_results[k] *= mult

        return database_results, transform

    def _transp(
        self,
        database_results: dict,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # TODO: Merge TRANSP/ASTRA/METIS readers once database structure sorted
        transform: CoordinateTransform = None

        database_results["rhot"] = database_results["rhot"][0, :]

        if "R_boundary" in database_results:
            database_results["index"] = np.arange(
                np.size(database_results["R_boundary"][0, :])
            )

        if "psi" in database_results:
            database_results["psi"] = database_results["psi"].reshape(
                (
                    len(database_results["t"]),
                    len(database_results["z"]),
                    len(database_results["R"]),
                )
            )

        if "omegator" in database_results and "vtor" not in database_results:
            database_results["vtor"] = (
                database_results["omegator"] * database_results["rmag"]
            )

        rescale = {"te": 1.0e3, "ti": 1.0e3}
        for k, mult in rescale.items():
            if k in database_results:
                database_results[k] *= mult

        return database_results, transform

    def _metis(
        self,
        database_results: dict,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Any], CoordinateTransform]:
        # TODO: Merge TRANSP/ASTRA/METIS readers once database structure sorted
        transform: CoordinateTransform = None

        database_results["rhot"] = database_results["rhot"][0, :]

        if "R_boundary" in database_results:
            database_results["index"] = np.arange(
                np.size(database_results["R_boundary"][0, :])
            )

        if "psi" in database_results:
            database_results["psi"] = database_results["psi"].reshape(
                (
                    len(database_results["t"]),
                    len(database_results["z"]),
                    len(database_results["R"]),
                )
            )

        if "psin" in database_results:
            # TODO: what's to be done here?
            #  THis is not correct, but will make the equilibrium work...
            _psin = np.where(
                database_results["psin"] >= 0, database_results["psin"], 0.0
            )
            database_results["rhop"] = np.sqrt(_psin)

        if "omegator" in database_results and "vtor" not in database_results:
            _rmag = np.stack(
                (database_results["rmag"],) * np.size(database_results["rhot"]), axis=1
            )
            database_results["vtor"] = database_results["omegator"] * _rmag

        return database_results, transform


def assign_lineofsight_transform(database_results: Dict):
    if len(np.shape(database_results["location"])) == 1:
        database_results["location"] = np.array([database_results["location"]])
        database_results["direction"] = np.array([database_results["direction"]])

    kwargs = {
        "machine_dimensions": database_results["machine_dims"],
        "dl": database_results["dl"],
        "passes": database_results["passes"],
    }
    _to_add = [
        "spot_width",
        "spot_height",
        "spot_shape",
        "div_h",
        "div_v",
        "focal_length",
    ]
    for k in _to_add:
        if k in database_results:
            kwargs[k] = database_results[k]

    transform = LineOfSightTransform(
        database_results["location"][:, 0],
        database_results["location"][:, 1],
        database_results["location"][:, 2],
        database_results["direction"][:, 0],
        database_results["direction"][:, 1],
        database_results["direction"][:, 2],
        **kwargs,
    )
    return transform


def assign_transect_transform(database_results: Dict):
    transform = TransectCoordinates(
        database_results["x"],
        database_results["y"],
        database_results["z"],
        machine_dimensions=database_results["machine_dims"],
    )

    return transform


def assign_trivial_transform():
    transform = TrivialTransform()
    return transform
