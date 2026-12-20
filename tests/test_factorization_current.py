"""Known-current centering, frozen clocks and broad-band raw reconstruction."""
from types import SimpleNamespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from netCDF4 import Dataset

from oceansar import constants
from oceansar.radarsim.factorize_raw import (
    factorization_current_range, factorization_scene_time, aggregate_factorized_raw,
)


class CurrentReferenceTests(unittest.TestCase):
    def test_large_range_is_not_rounded_before_forming_complex_phase(self):
        # At orbital slant range float32 spacing is centimetres. A premature
        # cast would erase this sub-millimetre history and corrupt its phase,
        # even though storing the resulting complex phasor in complex64 is safe.
        count,factor=8,4
        reference=784000.+.0003*np.sin(np.arange(count*factor)*.27)
        params=dict(nblocks=1,az_steps=count,n_pulses_b=factor,k0=2*np.pi/.238,
            Fs=0.,az_crop_start=0,output_az_steps=count*factor)
        coarse=np.ones((1,count,1,4),np.complex64)
        quiet=SimpleNamespace(msg=lambda *args,**kwargs:None)
        actual,_=aggregate_factorized_raw(coarse,None,reference[::factor,None],
            reference[:,None],params,None,None,quiet,workers=1)
        expected=np.exp(-2j*params['k0']*reference)
        np.testing.assert_allclose(actual[0,:,0],expected,rtol=0,atol=2e-7)
        rounded=np.exp(-2j*params['k0']*reference.astype(np.float32).astype(np.float64))
        self.assertGreater(np.max(abs(expected-rounded)),.01)

    def test_projection_clock_and_frozen_displacement(self):
        cfg = SimpleNamespace(srg=SimpleNamespace(), ocean=SimpleNamespace(frozen_ocean=False))
        surface = SimpleNamespace(current=np.array([1.2, -.4]))
        params = dict(scene_time_offset=1.4, frozen_scene_time=.8)
        elapsed = np.array([-.3, 0., .5])
        sine = np.array([-.1, 0., .1])
        reference = factorization_current_range(cfg, params, surface, elapsed, .5, sine)
        np.testing.assert_allclose(reference, (elapsed+1.4)*(.6-.4*sine))
        cfg.ocean.frozen_ocean = True
        np.testing.assert_array_equal(factorization_scene_time(cfg, params, elapsed), [.8, .8, .8])
        frozen = factorization_current_range(cfg, params, surface, elapsed, .5, sine)
        np.testing.assert_allclose(frozen, .8*(.6-.4*sine))
        cfg.srg.factorize_current = False
        np.testing.assert_array_equal(factorization_current_range(cfg, params, surface, elapsed, .5, sine), 0.)
        cfg.srg.factorize_current = True
        surface.current[:] = 0.
        np.testing.assert_array_equal(factorization_current_range(cfg, params, surface, elapsed, .5, sine), 0.)

    def test_full_and_coarse_references_match_at_identical_samples(self):
        cfg = SimpleNamespace(srg=SimpleNamespace(), ocean=SimpleNamespace(frozen_ocean=False))
        params = dict(scene_time_offset=.05950653120464444, frozen_scene_time=1.)
        surface = SimpleNamespace(current=np.array([1., .7]))
        factor, fs, count = 54, 1378., 48
        fine_time = np.arange(count*factor)/fs
        coarse_time = np.arange(count)*(factor/fs)
        # Representative changing block look, not an independent constant tone.
        sine = lambda t: .002-.009*t
        for frozen in (False, True):
            cfg.ocean.frozen_ocean = frozen
            fine = factorization_current_range(cfg, params, surface, fine_time, .5, sine(fine_time))
            coarse = factorization_current_range(cfg, params, surface, coarse_time, .5, sine(coarse_time))
            np.testing.assert_allclose(fine[::factor], coarse, rtol=0, atol=1e-15)

    def test_broadband_aliasing_is_removed_and_current_phase_and_range_restored(self):
        # An occupied 12-Hz stochastic band shifted by -8 Hz crosses the
        # 12.8-Hz coarse Nyquist limit. Test the whole band, not just a tone.
        coarse_count, coarse_fs, factor, ranges = 64, 25.6, 54, 24
        full_count = coarse_count*factor
        t_coarse = np.arange(coarse_count)/coarse_fs
        t_full = np.arange(full_count)/(coarse_fs*factor)
        wavelength, current_hz = .238, -8.
        k0 = 2*np.pi/wavelength
        current_speed = -current_hz*wavelength  # sin(theta)=.5
        cfg = SimpleNamespace(srg=SimpleNamespace(), ocean=SimpleNamespace(frozen_ocean=False))
        surface = SimpleNamespace(current=np.array([current_speed, 0.]))
        params = dict(nblocks=1, az_steps=coarse_count, n_pulses_b=factor,
            k0=k0, Fs=70e6, az_crop_start=0, output_az_steps=full_count)
        coarse_ref = factorization_current_range(cfg, params, surface, t_coarse, .5, 0.)
        full_ref = factorization_current_range(cfg, params, surface, t_full, .5, 0.)
        # Physical Doppler sign follows exp(-2j*k0*range).
        phase_rate = np.diff(-2*k0*full_ref)/(2*np.pi*np.diff(t_full))
        np.testing.assert_allclose(phase_rate, current_hz, atol=1e-10)
        rng = np.random.default_rng(201)
        bins = np.arange(-15, 16)
        coeff = (rng.normal(size=len(bins))+1j*rng.normal(size=len(bins)))/np.sqrt(len(bins))
        frequencies = bins*coarse_fs/coarse_count
        envelope = lambda t: np.exp(2j*np.pi*t[:, None]*frequencies)@coeff
        rg_bins = np.array([-6, -3, -1, 0, 1, 3, 6])/ranges
        rg_coeff = rng.normal(size=len(rg_bins))+1j*rng.normal(size=len(rg_bins))
        def physical(t, reference):
            # Direct continuous range-frequency evaluation provides an
            # independent full-rate truth including fractional range motion.
            delay = reference*2/constants.c*params['Fs']
            coordinate = np.arange(ranges)[None, :]-delay[:, None]
            profile = np.sum(rg_coeff[None, None, :]*
                np.exp(2j*np.pi*coordinate[:, :, None]*rg_bins), axis=-1)
            return envelope(t)[:, None]*profile*np.exp(-2j*k0*reference)[:, None]
        truth = physical(t_full, full_ref)
        # Removing the current from BOTH range and phase leaves the centred
        # broad-band envelope on an unshifted range grid.
        centred = physical(t_coarse, np.zeros_like(coarse_ref))[None, :, None, :]
        old = physical(t_coarse, coarse_ref)[None, :, None, :]
        quiet = SimpleNamespace(msg=lambda *args, **kwargs: None)
        restored, _ = aggregate_factorized_raw(centred.astype(np.complex64), None, coarse_ref[:, None],
            full_ref[:, None], params, None, None, quiet, workers=1)
        aliased, _ = aggregate_factorized_raw(old, None, np.zeros((coarse_count, 1)),
            np.zeros((full_count, 1)), params, None, None, quiet, workers=1)
        rms = lambda value: np.sqrt(np.mean(abs(value)**2))
        self.assertLess(rms(restored[0]-truth)/rms(truth), 3e-6)
        self.assertGreater(rms(aliased[0]-truth)/rms(truth), .2)

    def test_actual_generator_reference_grids_and_frozen_clock(self):
        from oceansar import ocs_io
        from oceansar.radarsim.sar_raw_experimental import sar_raw_test, RawTestOptions
        import matplotlib.pyplot as plt
        cfg = ocs_io.ConfigFile(str(Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'))
        cfg.sim.seed = 11
        cfg.sim.memory_limit_gib = 0.
        cfg.sim.nworkers = 1
        cfg.sim.add_point_target = False
        cfg.sar.num_ch = 1
        cfg.RWV.burst_length[0] = .1
        cfg.ocean.Lx = cfg.ocean.Ly = 256.
        cfg.ocean.dx = cfg.ocean.dy = 8.
        cfg.ocean.current_mag = 1.
        cfg.ocean.current_dir = 0.
        cfg.srg.factorize = True
        cfg.srg.scat_bragg_enable = False
        cfg.srg.scat_spec_enable = False
        options = RawTestOptions(guards=4, scene_epoch_s=1., save_coarse=True)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ocean = root/'ocean.nc'
            for frozen in (False, True):
                histories = {}
                cfg.ocean.frozen_ocean = frozen
                for enabled in (False, True):
                    folder = root/f'{frozen}_{enabled}'
                    folder.mkdir()
                    cfg.srg.factorize_current = enabled
                    config = folder/'sim.cfg'
                    cfg.save(str(config))
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        audit = sar_raw_test(config, folder/'raw.nc', ocean, ocean.exists(), options=options)
                    plt.close('all')
                    with h5py.File(folder/'factorization_inputs.h5') as saved:
                        self.assertEqual(saved['vv'].dtype,np.dtype('complex64'))
                        self.assertEqual(saved['coarse_reference_m'].dtype,np.dtype('float64'))
                        self.assertEqual(saved['full_reference_m'].dtype,np.dtype('float64'))
                        params = json.loads(saved.attrs['parameters_json'])
                        coarse, fine = saved['coarse_reference_m'][:], saved['full_reference_m'][:]
                    np.testing.assert_allclose(coarse, fine[::params['n_pulses_b']], rtol=0, atol=1e-7)
                    self.assertEqual(audit['current_reference']['enabled'], enabled)
                    with Dataset(folder/'raw.nc') as saved:
                        self.assertEqual(saved.factorization_current_reference, int(enabled))
                        self.assertEqual(saved['raw_data_r'].shape[-2], audit['output_count'])
                    histories[enabled] = fine
                current_term = histories[True]-histories[False]
                elapsed = np.arange(current_term.shape[0])/cfg.mode.prf
                if frozen:
                    np.testing.assert_allclose(current_term, np.full_like(current_term, current_term[0, 0]),
                                               rtol=0, atol=1e-7)
                    self.assertGreater(current_term[0, 0], .45)
                else:
                    time = elapsed+audit['scene_time_offset_s']
                    projection = current_term/time[:, None]
                    np.testing.assert_allclose(projection, np.full_like(projection, projection[0, 0]),
                                               rtol=0, atol=1e-7)
                    self.assertTrue(.45 < projection[0, 0] < .55)


if __name__ == '__main__':
    unittest.main()
