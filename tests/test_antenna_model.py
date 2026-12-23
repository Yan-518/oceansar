"""Physical antenna/configuration regressions; use small arrays and scenes."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np
from netCDF4 import Dataset
from drama.performance.sar.antenna_patterns import pattern

from oceansar import ocs_io
from oceansar.radarsim.antenna import sinc_bp
from oceansar.radarsim.antenna_model import SarAntenna, channel_positions, resolve_acquisition
from oceansar.radarsim.scansar_dc import _antenna_model
from oceansar.sar_l1.sar_processor import processing_antenna_pattern, compensate_azimuth_antenna


def configuration():
    return NS(sar=NS(f0=1.2575e9, num_ch=5, b_ati=[-4., -1., 0., 2., 7.], b_xti=0.),
              mode=NS(mode='scansar', inc_angle=30., prf=1378., rg_bw=64e6, t_burst=.1),
              processing=NS(doppler_bw=643., az_weighting=1., antenna_equalization=True),
              ocean=NS(Lx=5000., Ly=10000., dx=2., dy=2.),
              tx_ant=NS(La=11., Le=1., Na=10, Ne=1, type_a='phased_array', type_e='phased_array', wa_tx=1),
              rx_ant=NS(La=2.2, Le=1., Na=2, Ne=1, type_a='phased_array', type_e='phased_array', wa_rx=1))


def definition(cfg, **extra):
    values=dict(mode='scansar', inc_angle=30., pol='vv', PRF=1378.,
                pulse_bw=64e6, over_fs=1.08, burst_length=.1,
                proc_bw=643., proc_tapering=1.)
    values.update(extra)
    return NS(**values)


class AntennaModelTests(unittest.TestCase):
    def test_uniform_array_matches_old_field_and_preserves_shape(self):
        cfg = configuration()
        model = SarAntenna.from_config(cfg)
        u = np.linspace(-.05, .05, 103).reshape(-1, 1)
        expected = sinc_bp(u, 11., cfg.sar.f0, field=True)*sinc_bp(u, 2.2, cfg.sar.f0, field=True)
        actual = model.field(u)
        self.assertEqual(actual.shape, u.shape)
        self.assertEqual(actual.dtype, np.complex64)
        np.testing.assert_allclose(actual, expected, atol=2e-7)
        self.assertAlmostEqual(model.stripmap_sine_span()/(299792458/cfg.sar.f0/11), 1.506, places=2)

    def test_taper_and_mode_phase_weights_are_delegated_to_drama(self):
        cfg = configuration()
        cfg.rx_ant.Na = 5
        cfg.rx_ant.wa_rx = .7
        cfg.mode.definition = 'SM'
        cfg.SM = definition(cfg, inc_angle=[22., 30.], inc_near=[20., 29.], inc_far=[25., 35.],
                    steering_rate=0., wa_tx_phase_1=np.arange(10)*3.,
                    wa_tx_phase_2=np.linspace(-30., 40., 10))
        rx = pattern(cfg.sar.f0, La=2.2, Le=1., Nel_a=5, Nel_e=1,
                     type_a='phased_array', type_e='phased_array', verbosity=0, wa=.7)
        u = np.linspace(-.04, .04, 101)
        for number, phases in enumerate((cfg.SM.wa_tx_phase_1, cfg.SM.wa_tx_phase_2), start=1):
            with self.subTest(subswath=number):
                cfg.mode.subswath = number
                model = SarAntenna.from_config(cfg)
                tx = pattern(cfg.sar.f0, La=11., Le=1., Nel_a=10, Nel_e=1,
                             type_a='phased_array', type_e='phased_array', verbosity=0,
                             wa=np.exp(1j*np.deg2rad(phases)))
                np.testing.assert_allclose(model.field(u), tx.azimuth(u)[0]*rx.azimuth(u)[0])
                self.assertGreater(np.max(abs(model.field(u).imag)), .01)
                self.assertEqual(model.configuration['mode']['subswath'], number - 1)
                product = NS(antenna_configuration=json.dumps(model.configuration))
                restored = SarAntenna.from_product(cfg, product)
                np.testing.assert_array_equal(restored.field(u), model.field(u))

    def test_compound_rx_is_one_channel_and_replication_does_not_change_pattern(self):
        cfg = configuration()
        cfg.element = cfg.rx_ant
        cfg.rx_ant = NS(La=2.2, Le=1., Na=5, Ne=1, type_a='phased_spacedarray',
                        type_e='element', wa_rx=[1., .8, 1., .8, 1.],
                        azimuth_spacing=3.5, element_pattern=['element']*5)
        cfg.sar.num_ch = 1
        cfg.sar.b_ati = [3.]
        one = SarAntenna.from_config(cfg)
        self.assertEqual(channel_positions(cfg)[0].shape, (1,))
        cfg.sar.num_ch = 5
        cfg.sar.b_ati = [-5., -2., 0., 3., 8.]
        many = SarAntenna.from_config(cfg)
        self.assertEqual(many.rx.Na, 5)
        np.testing.assert_array_equal(channel_positions(cfg)[0], [-5., -2., 0., 3., 8.])
        u = np.linspace(-.1, .1, 151)
        np.testing.assert_array_equal(one.field(u), many.field(u))
        # Compare the entire internally combined response with DRAMA directly.
        reference = pattern(cfg.sar.f0, type_a='phased_spacedarray', type_e='element',
                            La=2.2, Le=1., Nel_a=5, Nel_e=1, wa=np.array([1., .8, 1., .8, 1.]),
                            spacing_a=3.5, element_pattern=[many.rx.element_pattern[0]]*5, verbosity=0)
        np.testing.assert_allclose(many.rx.azimuth(u)[0], reference.azimuth(u)[0])

    def test_mode_resolution_has_one_source_and_preserves_scene(self):
        cfg = configuration()
        before = vars(cfg.ocean).copy()
        cfg.mode.definition = 'SM'
        cfg.mode.subswath = 2
        cfg.SM = definition(cfg, inc_near=[20., 29.], inc_far=[25., 35.], PRF=[1000., 1500.],
                    pulse_bw=[10e6, 20e6], proc_bw=[300., 600.], steering_rate=[0., 0.])
        resolve_acquisition(cfg)
        self.assertEqual((cfg.mode.prf, cfg.mode.rg_bw, cfg.processing.doppler_bw), (1500., 20e6, 600.))
        self.assertEqual(cfg.mode.t_burst, .1)
        self.assertEqual(vars(cfg.ocean), before)
        cfg.SM.steering_rate = [0., .5]
        with self.assertRaisesRegex(ValueError, 'steering'):
            resolve_acquisition(cfg)
        cfg.SM.steering_rate = 0
        cfg.mode.subswath = 1
        with self.assertRaisesRegex(ValueError, 'incidence'):
            resolve_acquisition(cfg)

    def test_metadata_reconstructs_compound_pattern_and_mode_phase_weights(self):
        cfg = configuration()
        cfg.mode.definition = 'SM'
        cfg.SM = definition(cfg, inc_near=[29.], inc_far=[31.], wa_tx_phase_1=np.arange(10)*3., steering_rate=0)
        cfg.rx_element = cfg.rx_ant
        cfg.rx_ant = NS(La=2.2, Le=1., Na=3, Ne=1, type_a='phased_spacedarray',
                        type_e='element', wa_rx=[1., .8, 1.], azimuth_spacing=3.5,
                        az_offset=.75, element_pattern=['rx_element']*3)
        original = SarAntenna.from_config(cfg)
        with tempfile.TemporaryDirectory() as folder:
            with Dataset(Path(folder)/'raw.nc', 'w') as product:
                original.save(product)
                snapshot = json.loads(product.antenna_configuration)
                self.assertNotIn('cfg_file_name', snapshot)
                cfg.tx_ant.La = 15.
                cfg.rx_element.La = 99.
                cfg.rx_ant.az_offset = 99.
                cfg.SM.wa_tx_phase_1[:] = 0
                restored = SarAntenna.from_product(cfg, product)
                u = np.linspace(-.04, .04, 50)
                np.testing.assert_array_equal(original.field(u), restored.field(u))
                cfg.sar.f0 *= 1.01
                with self.assertRaisesRegex(ValueError, 'carrier'):
                    SarAntenna.from_product(cfg, product)

    def test_complex_phase_and_null_mask_match_dc_equalization(self):
        cfg = configuration()
        cfg.rx_ant.az_offset = .7
        cfg.processing.antenna_min_relative_field = .02
        model = SarAntenna.from_config(cfg)
        u = np.linspace(-.05, .05, 201)
        field = model.field(u)
        effective = processing_antenna_pattern(cfg, field)
        values = field[None, :, None]*np.ones((1, 1, 2))
        result = compensate_azimuth_antenna(values, effective)
        np.testing.assert_allclose(result[0, effective != 0], 1., atol=1e-7)
        np.testing.assert_array_equal(result[0, effective == 0], 0.)
        geom = NS(Doppler2tuv=lambda look, f, f0: (None, np.asarray(f)[None, :], None, None, None))
        power, inverse = _antenna_model(cfg, geom, .5, u, cfg.sar.f0, model)
        np.testing.assert_allclose(power, abs(field)**2)
        np.testing.assert_allclose(inverse[effective != 0], 1/abs(effective[effective != 0])**2)
        np.testing.assert_array_equal(inverse[effective == 0], 0.)

    def test_named_mode_and_weights_survive_configuration_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'source.cfg'
            target = Path(folder)/'saved.cfg'
            source.write_text('[mode]\ndefinition=SM\nsubswath=1\n'
                              '[processing]\n[SM]\nmode=scansar\ninc_angle=[30]\npol=vv\nover_fs=1.08\nburst_length=[1.2]\nproc_tapering=1\ninc_near=[29]\ninc_far=[31]\n'
                              'PRF=[1378]\npulse_bw=[6.47856e+7]\nproc_bw=[643]\n'
                              'pulse_length=[0.00004]\n[rx_ant]\nwa_rx=[0.1234567890123, 1]\n')
            cfg = ocs_io.ConfigFile(str(source))
            cfg.save(str(target))
            restored = ocs_io.ConfigFile(str(target))
            resolve_acquisition(restored)
            self.assertEqual(restored.mode.subswath, 1)
            self.assertEqual(restored.mode.prf, 1378.)
            self.assertEqual(restored.mode.rg_bw, 6.47856e7)
            np.testing.assert_array_equal(restored.rx_ant.wa_rx, cfg.rx_ant.wa_rx)
            np.testing.assert_array_equal(restored.SM.pulse_length, [4e-5])
            source.write_text(source.read_text().replace('subswath=1', 'subswath=0'))
            with self.assertRaisesRegex(ValueError, 'use 1 for the first subswath'):
                ocs_io.ConfigFile(str(source))

    def test_invalid_geometry_and_recursive_models_fail_before_simulation(self):
        cfg = configuration()
        cfg.sar.b_ati = [0., 1.]
        with self.assertRaisesRegex(ValueError, 'num_ch'):
            channel_positions(cfg)
        cfg.rx_ant.element_pattern = 'rx_ant'
        with self.assertRaisesRegex(ValueError, 'Cyclic'):
            SarAntenna.from_config(cfg)


if __name__ == '__main__':
    unittest.main()
