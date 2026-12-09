from pathlib import Path
from typing import Any
from typing import Dict

from freeqdsk import geqdsk
import numpy as np
import xarray as xr
from xarray import DataArray


class EQDSKReader:
    def __init__(self):
        pass

    @staticmethod
    def read_geqdsk(
        filename: Path,
        cocos: int = 1,
        t: float = 0.0,
        *args,
        **kwargs,
    ) -> Dict[str, Any]:
        with open(filename, "r") as f:
            gf = geqdsk.read(f, cocos=cocos, *args, **kwargs)
        R = np.linspace(gf.rleft, gf.rleft + gf.rdim, gf.nr)
        z = np.linspace(gf.zmid - (gf.zdim / 2), gf.zmid + (gf.zdim / 2), gf.nz)
        psi_norm = np.linspace(0, 1, gf.nx)
        psirz = DataArray(data=gf.psirz, coords={"R": R, "z": z}, dims=("R", "z"))
        xpsin = (psirz - gf.psi_axis) / (gf.psi_boundary - gf.psi_axis)
        r_psin = DataArray(
            R, coords={"psi_norm": xpsin.interp(z=gf.zmagx).data}, dims=("psi_norm",)
        )
        r_outboard = (
            r_psin.where((r_psin >= gf.rmaxis), drop=True)
            .drop_duplicates("psi_norm", keep="first")
            .interp(psi_norm=psi_norm)
        )
        r_inboard = (
            r_psin.where((r_psin < gf.rmaxis), drop=True)
            .drop_duplicates("psi_norm", keep="last")
            .interp(psi_norm=psi_norm)
        )
        fpol = DataArray(gf.fpol, coords={"psi_norm": psi_norm}, dims=("psi_norm",))
        qpsi = gf.qpsi
        phi = xr.zeros_like(fpol)
        for i, df in enumerate(np.diff(fpol)):
            phi[i + 1] = phi[i] + (0.5 * (qpsi[i] + qpsi[i + 1]) * df)
        return {
            "R": psirz.R,
            "z": psirz.z,
            "t": DataArray([t]),
            "R_inboard": r_inboard.interp(psi_norm=psi_norm).expand_dims({"t": [t]}),
            "R_outboard": r_outboard.interp(psi_norm=psi_norm).expand_dims({"t": [t]}),
            "f": fpol.interp(psi_norm=psi_norm).expand_dims({"t": [t]}),
            "psi": psirz.T.expand_dims({"t": [t]}),
            "psi_norm": DataArray(psi_norm, coords={"psi_norm": psi_norm}),
            "psi_boundary": DataArray(gf.psi_boundary),
            "psi_axis": DataArray(gf.psi_axis),
            "phi": phi.interp(psi_norm=np.linspace(0, 1, gf.nx)).expand_dims(
                {"t": [t]}
            ),
            "R_boundary": DataArray(gf.rbdry, dims=("index",)).expand_dims({"t": [t]}),
            "z_boundary": DataArray(gf.zbdry, dims=("index",)).expand_dims({"t": [t]}),
            "R_mag": DataArray(gf.rmagx).expand_dims({"t": [t]}),
            "z_mag": DataArray(gf.zmagx).expand_dims({"t": [t]}),
        }
