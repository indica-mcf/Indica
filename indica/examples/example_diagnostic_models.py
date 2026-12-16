from typing import Callable

import matplotlib.pylab as plt
import numpy as np

from indica import Equilibrium
from indica.converters import LineOfSightTransform
from indica.defaults.generate_defaults import default_atomic_data
from indica.defaults.load_defaults import load_default_objects
from indica.models import BremsstrahlungDiode
from indica.models import ChargeExchangeSpectrometer
from indica.models import EquilibriumReconstruction
from indica.models import HelikeSpectrometer
from indica.models import Interferometer
from indica.models import PinholeCamera
from indica.models import ThomsonScattering
from indica.models.passive_spectrometer import format_pecs
from indica.models.passive_spectrometer import PassiveSpectrometer
from indica.models.passive_spectrometer import read_adf15s
from indica.readers import SOLPSReader
from indica.readers import ST40Reader


def run_example_diagnostic_model(
    machine: str, instrument: str, model: Callable, plot: bool = False, **kwargs
):
    transforms = load_default_objects(machine, "geometry")
    equilibrium = load_default_objects(machine, "equilibrium")
    plasma = load_default_objects(machine, "plasma")

    plasma.set_equilibrium(equilibrium)
    transform = transforms[instrument]
    transform.set_equilibrium(equilibrium)

    model = model(instrument, **kwargs)
    model.set_transform(transform)
    model.set_plasma(plasma)

    bckc = model(
        sum_beamlets=False,
    )

    if plot and hasattr(model, "plot"):
        plt.ioff()
        model.plot()
        plt.show()

    return plasma, model, bckc


def example_thomson_scattering(
    plot=False,
):
    machine = "st40"
    instrument = "ts"
    _model = ThomsonScattering
    return run_example_diagnostic_model(machine, instrument, _model, plot=plot)


def example_bolometer(
    plot=False,
):
    machine = "st40"
    instrument = "blom_xy1"
    _model = PinholeCamera
    _, power_loss = default_atomic_data(["h", "ar", "c", "he"])

    return run_example_diagnostic_model(
        machine, instrument, _model, plot=plot, power_loss=power_loss
    )


def example_charge_exchange(
    plot=False,
):
    machine = "st40"
    instrument = "cxff_pi"
    _model = ChargeExchangeSpectrometer
    return run_example_diagnostic_model(machine, instrument, _model, plot=plot)


def example_helike_spectroscopy(
    plot=False,
):
    machine = "st40"
    instrument = "xrcs"
    _model = HelikeSpectrometer
    return run_example_diagnostic_model(machine, instrument, _model, plot=plot)


def example_passive_spectroscopy(
    plot=False,
):
    machine = "st40"
    instrument = "sxrc_xy1"  # placeholder
    _model = PassiveSpectrometer
    wlower, wupper = (400, 550)

    pecs = read_adf15s(
        [
            "he",
            "c",
            "ar",
        ],
    )
    pec_database = format_pecs(pecs, wavelength_bounds=slice(wlower, wupper))

    window = np.linspace(wlower, wupper, 1000)
    return run_example_diagnostic_model(
        machine,
        instrument,
        _model,
        plot=plot,
        pecs=pec_database,
        window=window,
    )


def example_interferometer(
    plot=False,
):
    machine = "st40"
    instrument = "smmh"
    _model = Interferometer
    return run_example_diagnostic_model(machine, instrument, _model, plot=plot)


def example_diode_filter(
    plot=False,
):
    machine = "st40"
    instrument = "sxrc_xy1"
    _model = BremsstrahlungDiode
    return run_example_diagnostic_model(machine, instrument, _model, plot=plot)


def example_equilibrium(
    plot=False,
):
    machine = "st40"
    instrument = "gsfit"
    _model = EquilibriumReconstruction
    return run_example_diagnostic_model(machine, instrument, _model, plot=plot)


def example_pinhole_camera_2d(
    pulse: int = 13565,
    time: float = 0.16,
    machine: str = "st40",
    instrument: str = "blom_dv1",
):

    # pulse = 11419  # 11890
    # time = 0.120  # 0.105

    solps = SOLPSReader(pulse, time)
    data = solps.get()

    st40 = ST40Reader(pulse, 0, 10)
    equilibrium_data = st40.get("", "gsfit", 0)
    equilibrium = Equilibrium(equilibrium_data)

    transforms = load_default_objects(machine, "geometry")
    default_transform = transforms[instrument]

    # Spot and beamlets are set at construction: same LOS as the default
    # geometry, with a finite rectangular spot
    transform = LineOfSightTransform(
        default_transform.origin_x,
        default_transform.origin_y,
        default_transform.origin_z,
        default_transform.direction_x,
        default_transform.direction_y,
        default_transform.direction_z,
        name=default_transform.instrument_name,
        machine_dimensions=default_transform._machine_dims,
        dl=default_transform.dl,
        passes=default_transform.passes,
        beamlets_method="adaptive",
        n_beamlets=10,
        spot_width=0.008,  # meter
        spot_height=0.005,  # meter
        spot_shape="rectangular",
        focal_length=0.03,
    )
    transform.set_equilibrium(equilibrium)

    _, power_loss = default_atomic_data(data["nion"].element.values)

    model = PinholeCamera(name=instrument, power_loss=power_loss)
    model.set_transform(transform)
    model.plasma = None

    _ = model(
        Te=data["te"],
        Ne=data["ne"],
        Nh=data["ne"] * 0,
        Nion=data["nion"],
        fz=data["fz"],
        t=data["te"].t,
        sum_beamlets=False,
    )

    model.plot(orientation=None)

    return model, data


def example_lyman_alpha_2d(
    pulse: int = 11890,
    time: float = 0.105,
    machine: str = "st40",
    instrument: str = "blom_dv1",
):

    solps = SOLPSReader(pulse, time)
    data = solps.get()

    st40 = ST40Reader(pulse, 0, 10)
    equilibrium_data = st40.get("", "gsfit", 0)
    equilibrium = Equilibrium(equilibrium_data)

    transforms = load_default_objects(machine, "geometry")
    transform = transforms[instrument]
    transform.set_equilibrium(equilibrium)

    window = np.linspace(120, 140, 500)
    adf15 = read_adf15s(
        elements=["h", "c"],
    )
    pecs = format_pecs(adf15, wavelength_bounds=slice(window.min(), window.max()))

    model = PassiveSpectrometer(name=instrument, pecs=pecs, window=window)
    model.set_transform(transform)

    _ = model(
        Te=data["te"],
        Ne=data["ne"],
        Nimp=data["nion"],
        Nh=data["nion"].sel(element="h") * data["fz"]["h"].sel(ion_charge=0),
        Fz=data["fz"],
        Ti=10,
        t=data["te"].t,
    )

    model.plot(orientation="Rz")

    return model, data


if __name__ == "__main__":
    example_passive_spectroscopy(plot=True)
