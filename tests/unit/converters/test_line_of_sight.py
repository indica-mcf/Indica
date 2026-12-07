"""Tests for line-of-sight coordinate transforms."""

from copy import deepcopy

import numpy as np
import pytest
from xarray import DataArray

from indica.converters import line_of_sight
from indica.defaults.load_defaults import load_default_objects


class TestHelike:
    def setup_class(self, machine: str = "st40", instrument="xrcs"):
        equilibrium = load_default_objects(machine, "equilibrium")
        self.machine_dims = (
            (equilibrium.R.min(), equilibrium.R.max()),
            (equilibrium.z.min(), equilibrium.z.max()),
        )

        transforms = load_default_objects(machine, "geometry")
        self.los_transform = transforms[instrument]
        self.los_transform.set_equilibrium(equilibrium)

        _profile_1d = np.abs(np.linspace(-1, 0))
        coords = [("rhop", np.linspace(0, 1.0))]
        self.profile_1d = (
            DataArray(_profile_1d, coords=coords)
            .expand_dims({"t": equilibrium.t.size})
            .assign_coords(t=equilibrium.t)
        )
        self.profile_2d = self.profile_1d.interp(rhop=equilibrium.rhop).drop_vars(
            "rhop"
        )

    def test_convert_to_xy(self):
        x1 = self.los_transform.x1[0]
        x2 = self.los_transform.x2[0]
        t = self.los_transform.equilibrium.t[0]

        x, y = self.los_transform.convert_to_xy(x1, x2, t)
        _, z = self.los_transform.convert_to_Rz(x1, x2, t)

        assert np.all(
            x.values <= np.max([self.los_transform.x_start, self.los_transform.x_end])
        )
        assert np.all(
            x >= np.min([self.los_transform.x_start, self.los_transform.x_end])
        )
        assert np.all(
            y <= np.max([self.los_transform.y_start, self.los_transform.y_end])
        )
        assert np.all(
            y >= np.min([self.los_transform.y_start, self.los_transform.y_end])
        )
        assert np.all(
            z <= np.max([self.los_transform.z_start, self.los_transform.z_end])
        )
        assert np.all(
            z >= np.min([self.los_transform.z_start, self.los_transform.z_end])
        )

    def test_convert_to_Rz(self):
        x1 = self.los_transform.x1[0]
        x2 = self.los_transform.x2[0]
        t = self.los_transform.equilibrium.t[0]

        # Test method
        R_, z_ = self.los_transform.convert_to_Rz(x1, x2, t)

        x, y = self.los_transform.convert_to_xy(x1, x2, t)
        R = np.sqrt(x**2 + y**2)

        assert R == R_

    def test_distance(self):
        x1 = self.los_transform.x1[0]
        x2 = self.los_transform.x2
        t = self.los_transform.equilibrium.t[0]

        dist = self.los_transform.distance("los_position", x1, x2, t)
        for beamlet in dist.beamlet:
            _dist = dist.sel(beamlet=beamlet).values
            dls = [_dist[i + 1] - _dist[i] for i in range(len(_dist) - 1)]
            print(dls)

            assert all(np.abs(dls - dls[0]) / dls[0] < (dls[0] * 1.0e-6))

    def test_set_dl(self):
        dl = 0.002

        self.los_transform.set_dl(dl)
        dl_out = self.los_transform.dl

        print(dl, dl_out, np.abs(dl - dl_out) / dl)

        assert pytest.approx(np.abs(dl - dl_out) / dl, abs=1.0e-2) == 0

    def test_missing_los(self):
        # TODO: substitute print with better testing assertion
        origin = np.array(
            [
                [4.0, -2.0, 0.5],
            ]
        )
        direction = np.array(
            [
                [0.0, 1.0, 0.0],
            ]
        )

        try:
            _ = line_of_sight.LineOfSightTransform(
                origin[:, 0],
                origin[:, 1],
                origin[:, 2],
                direction[:, 0],
                direction[:, 1],
                direction[:, 2],
                machine_dimensions=self.machine_dims,
                name="los_test",
            )
        except ValueError:
            print("LOS initialisation failed with ValueError as expected")

    def test_2d_los_mapping(self):
        los_transform_1d = self.los_transform
        los_transform_2d = deepcopy(self.los_transform)

        time = los_transform_2d.equilibrium.rhop.t.values[0:2]

        los_int_1d = los_transform_1d.integrate_on_los(self.profile_1d, t=time)
        los_int_2d = los_transform_2d.integrate_on_los(self.profile_2d, t=time)

        along_los_1d = los_transform_1d.along_los
        along_los_2d = los_transform_2d.along_los

        assert (
            pytest.approx(
                np.mean((along_los_1d - along_los_2d) / along_los_1d), abs=1.0e-2
            )
            == 0
        )
        assert (
            pytest.approx(np.mean((los_int_1d - los_int_2d) / los_int_1d), abs=1.0e-2)
            == 0
        )


def _three_channel_los(**kwargs):
    return line_of_sight.LineOfSightTransform(
        origin_x=np.array([1.0, 1.0, 1.0]),
        origin_y=np.zeros(3),
        origin_z=np.zeros(3),
        direction_x=np.array([-0.8, -0.8, -0.8]),
        direction_y=np.array([0.4, 0.1, 0.0]),
        direction_z=np.zeros(3),
        name="test",
        machine_dimensions=((0.15, 0.85), (-0.75, 0.75)),
        **kwargs,
    )


class TestPerChannelSpot:
    def test_scalar_spot_applies_to_all_channels(self):
        los = _three_channel_los(
            spot_width=0.01,
            spot_height=0.01,
            spot_shape="square",
            focal_length=-0.5,
            beamlets_method="simple",
            n_beamlets=9,
        )
        assert los.spot_width == 0.01
        np.testing.assert_allclose(los.spot_width_arr, 0.01)
        np.testing.assert_allclose(los.focal_length_arr, -0.5)

    def test_per_channel_spot_size(self):
        los = _three_channel_los(
            spot_width=[0.01, 0.02, 0.04],
            spot_height=[0.01, 0.02, 0.04],
            spot_shape="square",
            focal_length=[-0.5, -0.4, -0.3],
            beamlets_method="simple",
            n_beamlets=9,
        )
        extent = np.ptp(los.beamlet_origin_z, axis=1)
        np.testing.assert_allclose(extent, [0.01, 0.02, 0.04])

    def test_wrong_number_of_values_raises(self):
        with pytest.raises(ValueError):
            _three_channel_los(
                spot_width=[0.01, 0.02],
                spot_height=0.01,
                spot_shape="square",
                beamlets_method="simple",
                n_beamlets=9,
            )

    def test_zero_spot_with_several_beamlets_has_no_nan(self):
        los = _three_channel_los(
            spot_width=0.0,
            spot_height=0.0,
            spot_shape="square",
            beamlets_method="simple",
            n_beamlets=9,
        )
        assert np.isfinite(los.beamlet_origin_z).all()
        assert np.isfinite(los.beamlet_direction_x).all()

    def test_zero_first_channel_does_not_shrink_the_others(self):
        los = _three_channel_los(
            spot_width=[0.0, 0.01, 0.01],
            spot_height=[0.0, 0.01, 0.01],
            spot_shape="square",
            beamlets_method="simple",
            n_beamlets=9,
        )
        np.testing.assert_allclose(
            np.ptp(los.beamlet_origin_z, axis=1), [0, 0.01, 0.01]
        )

    def test_setting_focal_length_moves_the_focus(self):
        los = _three_channel_los(
            spot_width=0.01,
            spot_height=0.01,
            spot_shape="square",
            focal_length=-0.5,
            beamlets_method="simple",
            n_beamlets=9,
        )
        before = los.beamlet_direction_z.copy()
        los.focal_length = 0.03
        los.distribute_beamlets(9, "simple")
        np.testing.assert_allclose(los.focal_length_arr, 0.03)
        assert not np.allclose(before, los.beamlet_direction_z)

    def test_objects_pickled_with_scalar_spot(self):
        los = _three_channel_los(
            spot_width=0.01,
            spot_height=0.01,
            spot_shape="square",
            focal_length=-0.5,
            beamlets_method="simple",
            n_beamlets=9,
        )
        state = los.__dict__.copy()
        for name in ("spot_width", "spot_height", "focal_length"):
            state[name] = float(state.pop(f"{name}_arr")[0])
        legacy = line_of_sight.LineOfSightTransform.__new__(
            line_of_sight.LineOfSightTransform
        )
        legacy.__setstate__(state)
        np.testing.assert_allclose(legacy.spot_width_arr, 0.01)
        legacy.distribute_beamlets(9, "simple")
        np.testing.assert_allclose(legacy.beamlet_origin_z, los.beamlet_origin_z)
