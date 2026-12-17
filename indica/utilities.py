"""Various miscellanious helper functions."""

from copy import deepcopy
from getpass import getuser
import hashlib
import inspect
import os
import string
from typing import Any
from typing import Callable
from typing import Dict
from typing import Hashable
from typing import List
from typing import Optional
from typing import Tuple

from matplotlib import cm
from matplotlib import rcParams
import matplotlib.pylab as plt
import numpy as np
import periodictable
from scipy.interpolate import CubicSpline
import xarray as xr
from xarray import apply_ufunc
from xarray import DataArray

from indica.datatypes import DATATYPES
from indica.datatypes import UNITS
from .numpy_typing import ArrayLike
from .numpy_typing import LabeledArray
from .numpy_typing import OnlyArray

DATA_PATH = f"/home/{getuser()}/data/Indica/"
FIG_PATH = f"/home/{getuser()}/figures/Indica/"
CACHE_DIR = ".indica"


def get_element_info(element: str) -> Tuple[int, float, str, str]:
    """
    Return periodic table information of specified element

    Parameters
    ----------
    element
        Element name (e.g. molybdenum) or symbol (Mo)

    Returns
    -------
    atomic number, atomic weight, element name
    """
    number: int
    mass: float
    name: str
    symbol: str
    if len(element) <= 2:
        _element = element.capitalize()
    else:
        _element = element.lower()

    if hasattr(periodictable, _element):
        elem_info = getattr(periodictable, _element)
        number, mass, name, symbol = (
            elem_info.number,
            elem_info.mass,
            elem_info.name,
            elem_info.symbol,
        )
    else:
        number, mass, name, symbol = 0, 0.0, "", ""

    return number, mass, name, symbol


def positional_parameters(func: Callable[..., Any]) -> Tuple[List[str], Optional[str]]:
    """Returns an ordered list of the names of arguments which can be
    passed to a function positionally.

    Parameters
    ----------
    func
        A function/callable for which to get information on the positional
        arguments.

    Returns
    -------
    param_names : List[str]
        Ordered list of names of function parameters which can be passed to
        positionally.
    var_positional : str or None
        Name of variable positional parameter, if present (e.g., ``*args``).

    """
    param_names = []
    var_positional = None
    for param in inspect.signature(func).parameters.values():
        if (
            param.kind == inspect.Parameter.POSITIONAL_ONLY
            or param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        ):
            param_names.append(param.name)
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            var_positional = param.name
        else:
            break
    return param_names, var_positional


def sum_squares(x: OnlyArray, axis: int, **kwargs: Any) -> OnlyArray:
    """Perform a reduction on the provided data by taking the sum of squares.

    Parameters
    ----------
    x
        The arrayto be reduced.
    axis
        The axis along which to perform the reduction.
    **kwargs
        Additiona keyword arguments (unused)

    """
    return np.sum(x**2, axis=axis)


def get_slice_limits(low: float, high: float, data: OnlyArray) -> Tuple[int, int]:
    """Returns the start and end points needed to slice ``data`` so that
    all values fall between ``high`` and ``low`` (inclusive).

    An error will be raised if ``data`` does not contain values above and below
    these limits.

    Parameters
    ----------
    low
        The lower limit for the data.
    high
        The upper limit for the data.
    data
        An ordered 1-D array of values.

    Returns
    -------
    start
        The index above which all values of ``data`` are greater or equal to
        ``low``.
    end
        The index below which all values of ``data`` are less than or equal to
        ``high"

    """
    start = np.argmax(data > low) - 1
    if start < 0:
        raise ValueError("Low value {} not in range of provided data.".format(low))
    end = np.argmax(data >= high)
    if end < 1:
        raise ValueError("High value {} not in range of provided data.".format(high))

    return (start, end)  # type: ignore


def to_filename(name: str) -> str:
    """Takes a string and returns a valid filename based on it."""
    valid_chars = "-_.(){}{}".format(string.ascii_letters, string.digits)
    filename = name.replace("/", "-").replace("\\", "-")
    filename = filename.replace(" ", "_")
    filename = "".join(c for c in filename if c in valid_chars)
    return filename


def coord_array(coord_vals: ArrayLike, coord_name: str):
    """Create a DataArray which can be used for a coordinate system.

    Parameters
    ----------
    coord_vals
        The position/value at each point on the coordinate grid.
    coord_name
        The name of the dimension.
    """
    datatype = (
        (
            "major_rad"
            if coord_name == "R"
            else (
                "time"
                if coord_name == "t"
                else (
                    "norm_flux_pol"
                    if coord_name == "rhop"
                    else "norm_flux_tor"
                    if coord_name == "rhot"
                    else coord_name
                )
            )
        ),
        "plasma",
    )
    return DataArray(
        coord_vals, coords=[(coord_name, coord_vals)], attrs={"datatype": datatype}
    )


def broadcast_spline(
    spline: CubicSpline,
    spline_dims: Tuple,
    spline_coords: Dict[Hashable, Any],
    interp_coord: DataArray,
):
    """Applies to a `:class:xarray.DataArray` input, broadcasting and/or
    interpolating appropriately.

    Note
    ----
    Currently the only dimension which are checked for presence in
    both the spline data and the input is "t".

    TODO: Implement these checks for other dimensions as well.

    """
    if "t" in interp_coord.coords and "t" in spline_dims:
        time_outer_product = apply_ufunc(
            spline,
            interp_coord,
            input_core_dims=[[]],
            output_core_dims=[tuple(d if d != "t" else "__old_t" for d in spline_dims)],
        ).assign_coords(__old_t=coord_array(spline_coords["t"].data, "__old_t"))
        result = time_outer_product.indica.interp2d(
            __old_t=interp_coord.coords["t"],
            method=(
                "cubic" if time_outer_product.coords["__old_t"].size > 3 else "linear"
            ),
        ).assign_coords({k: v for k, v in spline_coords.items() if k != "t"})
        del result.coords["__old_t"]
        return result
    else:
        return apply_ufunc(
            spline,
            interp_coord,
            input_core_dims=[[]],
            output_core_dims=[spline_dims],
        ).assign_coords({k: v for k, v in spline_coords.items()})


def build_dataarrays(
    data: Dict[str, LabeledArray],
    available_quantities: Dict[str, Tuple[str, list]],
    tstart: float = None,
    tend: float = None,
    transform=None,
    debug: bool = False,
) -> Dict[str, DataArray]:
    """Organizes data in DataArray format with coordinates, long_name & units"""
    data_arrays: dict = {}

    data["transform"] = transform

    for quantity in available_quantities.keys():
        if quantity not in data.keys():
            continue

        # Build coordinate dictionary
        datatype, dims = available_quantities[quantity]
        if debug:
            print(f"  {quantity} - {datatype}")

        coords: dict = {}
        if "channel" in data and "channel" in dims:
            if np.size(data["channel"]) == 1 and len(dims) > len(np.shape(data)):
                dims.remove("channel")

        for dim in dims:
            coords[dim] = data[dim]

        # Build DataArray
        try:
            _data = format_dataarray(data[quantity], datatype, coords)
        except Exception as e:
            if debug:
                print(f"\n Error formatting {quantity}:{e} \n")
            continue

        if "t" in _data.dims and tstart is not None and tend is not None:
            _data = _data.sel(t=slice(tstart, tend))
            _data = _data.sortby([dim for dim in dims if dim != "t"])

        # Build error DataArray, filter negative values, assign as coordinate
        _error = xr.zeros_like(_data)
        if len(dims) != 0 and f"{quantity}_error" in data:
            _error = format_dataarray(data[quantity + "_error"], datatype, coords)
            if "t" in _error.dims and tstart is not None and tend is not None:
                _error = _error.sel(t=slice(tstart, tend))
            _error = xr.where((_error >= 0) * (_error / _data < 1), _error, np.nan)
        _data = _data.assign_coords(error=(_data.dims, _error.data))

        # Check that times are unique
        if "t" in _data:
            t_unique, ind_unique = np.unique(_data["t"], return_index=True)
            if len(_data["t"]) != len(t_unique):
                _data = _data.isel(t=ind_unique)

        # Add attributes and assign to dictionary
        _attrs = ["transform", "uid", "instrument", "revision", "is_best"]

        for key in _attrs:
            _data.attrs[key] = ""
            if key in data:
                _data.attrs[key] = data[key]

        _data.attrs["path"] = ""
        if f"{quantity}_records" in data:
            _data.attrs["path"] = data[f"{quantity}_records"]

        data_arrays[quantity] = _data
    return data_arrays


def format_coord(data: LabeledArray, datatype: str):
    """
    Create coordinate dataarray using the variable name == dimension
    and the values as coordinates

    Parameters
    ----------
    data
        Input coordinate data to convert to DataArray
    var_name
        Name of the variable to be assigned as coordinate
    """
    return format_dataarray(data, datatype, {datatype: data})


def format_dataarray(
    data: LabeledArray,
    datatype: str,
    coords: Dict[str, Any] = {},
    make_copy: bool = False,
):
    """
    Generate DataArray with long_name & units (indica/datatypes.py) & coordinates

    Parameters
    ----------
    data
        Input data
    datatype
        Variable data type name (see DATATYPES)
    coords
        Coordinates sequence (see xr.DataArray documentation)

    Returns
    -------
    Formatted data array, including attribute assignement (also to coords)

    """

    if make_copy:
        _data = deepcopy(data)
    else:
        _data = data

    if len(coords) != 0:
        processed_coords = {
            name: coord.data if isinstance(coord, DataArray) else coord
            for name, coord in coords.items()
        }
        data_array = DataArray(_data, coords=processed_coords, name=datatype)
    else:
        data_array = DataArray(_data, name=datatype)

    assign_datatype(data_array, datatype)
    for dim in data_array.dims:
        assign_datatype(data_array.coords[dim], dim)

    return data_array


def assign_datatype(
    data_array: DataArray,
    datatype: str,
):
    try:
        long_name, units_key = DATATYPES[datatype]
        units = UNITS[units_key]
    except Exception:
        raise Exception(f"\n Check DATATYPE and UNITS for {datatype}. \n")

    data_array.attrs["long_name"] = long_name
    data_array.attrs["units"] = units


def print_like(string: str):
    print(f"\n {string}")


def get_function_name():
    return str(inspect.stack()[1][3])


def _rect_inter_inner(x1, x2):
    n1 = x1.shape[0] - 1
    n2 = x2.shape[0] - 1
    X1 = np.c_[x1[:-1], x1[1:]]
    X2 = np.c_[x2[:-1], x2[1:]]
    S1 = np.tile(X1.min(axis=1), (n2, 1)).T
    S2 = np.tile(X2.max(axis=1), (n1, 1))
    S3 = np.tile(X1.max(axis=1), (n2, 1)).T
    S4 = np.tile(X2.min(axis=1), (n1, 1))
    return S1, S2, S3, S4


def _rectangle_intersection_(x1, y1, x2, y2):
    S1, S2, S3, S4 = _rect_inter_inner(x1, x2)
    S5, S6, S7, S8 = _rect_inter_inner(y1, y2)

    C1 = np.less_equal(S1, S2)
    C2 = np.greater_equal(S3, S4)
    C3 = np.less_equal(S5, S6)
    C4 = np.greater_equal(S7, S8)

    ii, jj = np.nonzero(C1 & C2 & C3 & C4)
    return ii, jj


def intersection(x1, y1, x2, y2):
    """
    INTERSECTIONS Intersections of curves.
       Computes the (x,y) locations where two curves intersect.  The curves
       can be broken with NaNs or have vertical segments.
    usage:
    x,y=intersection(x1,y1,x2,y2)
        Example:
        a, b = 1, 2
        phi = np.linspace(3, 10, 100)
        x1 = a*phi - b*np.sin(phi)
        y1 = a - b*np.cos(phi)
        x2=phi
        y2=np.sin(phi)+2
        x,y, ix, iy=intersection(x1,y1,x2,y2)
        plt.plot(x1,y1,c='r')
        plt.plot(x2,y2,c='g')
        plt.plot(x,y,'*k')
        plt.show()
    """
    ii, jj = _rectangle_intersection_(x1, y1, x2, y2)
    n = len(ii)

    dxy1 = np.diff(np.c_[x1, y1], axis=0)
    dxy2 = np.diff(np.c_[x2, y2], axis=0)

    T = np.zeros((4, n))
    AA = np.zeros((4, 4, n))
    AA[0:2, 2, :] = -1
    AA[2:4, 3, :] = -1
    AA[0::2, 0, :] = dxy1[ii, :].T
    AA[1::2, 1, :] = dxy2[jj, :].T

    BB = np.zeros((4, n))
    BB[0, :] = -x1[ii].ravel()
    BB[1, :] = -x2[jj].ravel()
    BB[2, :] = -y1[ii].ravel()
    BB[3, :] = -y2[jj].ravel()

    for i in range(n):
        try:
            T[:, i] = np.linalg.solve(AA[:, :, i], BB[:, i])
        except np.linalg.LinAlgError:
            T[:, i] = np.NaN

    in_range = (T[0, :] >= 0) & (T[1, :] >= 0) & (T[0, :] <= 1) & (T[1, :] <= 1)

    xy0 = T[2:, in_range]
    xy0 = xy0.T

    indii = ii[in_range] + T[0, in_range]
    indjj = jj[in_range] + T[1, in_range]

    return xy0[:, 0], xy0[:, 1], indii, indjj


def check_time_present(t_desired: LabeledArray, t_array: LabeledArray):
    equil_ok = (np.min(t_desired) >= np.min(t_array)) * (
        np.max(t_desired) <= np.max(t_array)
    )
    if not equil_ok:
        raise ValueError(f"Desired time {t_desired} not available in array {t_array}")


def new_figure(new_fig: bool):
    fig = None
    if new_fig:
        fig = plt.figure()

    return fig


def save_figure(
    path_name: str = "",
    fig_name: str = "",
    orientation: str = "landscape",
    bbox_inches="tight",
    dpi: int = 300,
    quality: int = 95,
    ext: str = "png",
    save_fig: bool = True,
    create_path: bool = True,
):
    if save_fig:
        _fig_name = deepcopy(fig_name)
        _path_name = deepcopy(path_name)
        if _path_name[-1] != "/":
            _path_name = f"{_path_name}/"
        _file = f"{_path_name}{_fig_name}.{ext}"

        kwargs = {"orientation": orientation, "dpi": dpi, "bbox_inches": bbox_inches}
        if ext != "svg":
            kwargs["pil_kwargs"] = {"quality": quality}

        if create_path and not os.path.exists(_path_name):
            os.mkdir(_path_name)
            print(f"Creating directory {_path_name}")

        plt.savefig(
            _file,
            **kwargs,
        )
        print(f"Saving picture to {_file}")


def set_plot_colors(
    color_map: str = "gnuplot2",
):
    cmap = getattr(cm, color_map)
    colors = {
        "electron": cmap(0.1),
        "ion": cmap(0.75),
        "fast": cmap(0.4),
        "impurity": cmap(0.0),
        "raw": "black",
        "thermal": "red",
        "total": "black",
        "binned": cmap(0.2),
        "bckc": cmap(0.75),
    }

    return cmap, colors


def set_plot_rcparams(option: str = "profiles", rc_params: dict = None):
    if rc_params is None:
        plot_params: dict = {
            "profiles": {
                "font.size": 17,
                "legend.fontsize": 14,
                "lines.markersize": 6,
                "lines.linewidth": 2,
                "figure.figsize": (7.5, 5),
            },
            "multi": {
                "font.size": 12,
                "legend.fontsize": 13,
                "lines.markersize": 6,
                "lines.linewidth": 2,
                "figure.figsize": [6.4, 3.8],
                "figure.subplot.bottom": 0.15,
            },
            "time_evolution": {
                "font.size": 12,
                "legend.fontsize": 8,
                "lines.markersize": 6,
                "lines.linewidth": 2,
                "figure.figsize": (7.5, 5),
            },
        }

        if option not in plot_params.keys():
            return

        rc_params = plot_params[option]

    for key, value in rc_params.items():
        rcParams.update({key: value})


def set_axis_sci(plot_object=None, axis: str = "y"):
    if hasattr(plot_object, "colorbar"):
        plot_object.colorbar.formatter.set_powerlimits((0, 0))
    else:
        if plot_object is None:
            plot_object = plt
        plot_object.ticklabel_format(style="sci", axis=axis, scilimits=(0, 0))


def hash_vals(**kwargs: Any) -> str:
    """Produces an SHA256 hash from the key-value pairs passed as
    arguments.

    Parameters
    ---------
    kwargs
        The data to use for the hash.

    Returns
    -------
    str
        A hexadecimal representation of the hash.
    """
    # TODO: include date/time in hash
    hash_result = hashlib.sha256()
    for key, val in kwargs.items():
        hash_result.update(bytes(key, encoding="utf-8"))
        hash_result.update(b":")
        hash_result.update(bytes(str(val), encoding="utf-8"))
        hash_result.update(b",")
    return hash_result.hexdigest()


def scale_dataarray(
    dataarray: DataArray, scaling: float, new_unit: str, new_name: str = None
):
    _dataarray = deepcopy(dataarray)
    _dataarray.attrs["units"] = new_unit

    _dataarray.data = (dataarray * scaling).data
    if "error" in dataarray.coords:
        _error = dataarray.error * scaling
        _dataarray = _dataarray.drop_vars("error")
        _dataarray = _dataarray.assign_coords(error=(_dataarray.dims, _error.data))

    if "stdev" in dataarray.coords:
        _stdev = dataarray.stdev * scaling
        _dataarray = _dataarray.drop_vars("stdev")
        _dataarray = _dataarray.assign_coords(stdev=(_dataarray.dims, _stdev.data))

    if new_name is not None:
        _dataarray.attrs["long_name"] = new_name

    return _dataarray


def fill_nan_2d(field: np.ndarray) -> np.ndarray:
    """Fill NaNs in a 2D field using 1D interpolation passes and a final fallback.

    Note that this could also be done cols first->then rows!
    1) Interpolate along rows to recover horizontal gaps.
    2) Interpolate along columns to recover vertical gaps left after row pass.
    3) If isolated NaNs still remain, replace them with a representative finite value.
    """
    arr = np.array(field, dtype=float, copy=True)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")

    if not np.isnan(arr).any():
        # Fast path: return immediately when no cleaning is required.
        return arr

    # Pass 1 (row-wise): fill NaN runs using nearest valid samples in each row.
    # If a row has only one valid point, broadcast it across that row.
    x_row = np.arange(arr.shape[1], dtype=float)
    for i in range(arr.shape[0]):
        row = arr[i, :]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            arr[i, :] = np.interp(x_row, x_row[valid], row[valid])
        elif valid.sum() == 1:
            arr[i, :] = row[valid][0]

    # Pass 2 (column-wise): same idea, now along columns to catch values the
    # row-wise pass could not infer (e.g., large vertical missing regions).
    x_col = np.arange(arr.shape[0], dtype=float)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        valid = np.isfinite(col)
        if valid.sum() >= 2:
            arr[:, j] = np.interp(x_col, x_col[valid], col[valid])
        elif valid.sum() == 1:
            arr[:, j] = col[valid][0]

    # Final fallback: if disconnected NaN islands remain after interpolation,
    # fill with the mean of finite non-zero values; otherwise use mean(finite)
    # or 0.0 if everything is invalid.
    missing = np.isnan(arr)
    if missing.any():
        finite_nonzero = arr[np.isfinite(arr) & (arr != 0.0)]
        if finite_nonzero.size > 0:
            arr[missing] = float(np.mean(finite_nonzero))
        else:
            finite = arr[np.isfinite(arr)]
            arr[missing] = float(np.mean(finite)) if finite.size > 0 else 0.0

    return arr


def convert_to_list(resdict):
    """Recursively search nested dict for arrays and convert to list."""

    for key, value in resdict.items():
        if isinstance(value, dict):
            convert_to_list(value)
        elif isinstance(value, np.ndarray):
            resdict[key] = value.tolist()


def time_to_ms(time: float) -> int:
    return int(round(float(time) * 1.0e3))


def read_nested_dict(d: Dict[str, Any], address: List[str]) -> Any:
    """
    Get an item from a nested dictionary

    Parameters
    ----------
    d
        Nested dictionary
    address
        List of nested dictionary keys

    Returns
    -------
    Any
        Value read from the dictionary
    """

    # Sanitise list
    if not isinstance(address, list):
        address = [address]

    value: Any = d
    for key in address:
        value = value[key]
    return value
