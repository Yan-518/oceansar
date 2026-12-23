"""Band centring, product timing and diagnostic plotting regressions."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from netCDF4 import Dataset
from matplotlib import pyplot as plt
from scipy import fft as sp_fft

from oceansar import constants, ocs_io
from oceansar.ocs_io import product_metadata as metadata
from oceansar.ocs_io.sar_config import resolve_acquisition
from oceansar.radarsim.antenna_model import SarAntenna
from oceansar.radarsim.sar_system_errors import sar_system_errors
from oceansar.radarsim.scansar_dc import scansar_response_model
from oceansar.radarsim.insar_processor import insar_process
from oceansar.radarsim.ati_processor import ati_process
from oceansar.radarsim.dc_processor import dc_process
from oceansar.radarsim.L2_wavespectrum import l2_wavespectrum
from oceansar.radarsim.xspec_compression import load_compressed_xspec
from oceansar.sar_l1.sar_processor import (
    azimuth_common_band_filter, make_geohistory, point_target_geometry, sar_focus, scene_coordinates,
)


class CommonBandTests(unittest.TestCase):
    def test_zero_centred_population_doppler_for_odd_even_and_full_bands(self):
        for n, fs, bw in ((2048,1378.,643.), (4096,1378.,643.),
                          (127,1000.,999.), (128,1000.,1000.)):
            for taper in (.5, .7, 1.):
                with self.subTest(n=n, bw=bw, taper=taper):
                    f = np.fft.fftfreq(n, 1/fs)
                    w = azimuth_common_band_filter(f, bw, taper)
                    np.testing.assert_allclose(w, w[(-np.arange(n)) % n], atol=1e-14)
                    power = w*w
                    rho = np.sum(power*np.exp(2j*np.pi*f/fs))
                    # Full-band white noise has zero lag-one correlation;
                    # its undefined DC is deliberately excluded from this test.
                    if np.count_nonzero(w) == n and taper == 1.:
                        self.assertLess(abs(rho), 1e-12*power.sum())
                    else:
                        self.assertAlmostEqual(np.angle(rho)*fs/(2*np.pi), 0., places=10)
                    if taper < 1.:
                        self.assertEqual(int(np.argmax(w)), 0)

    def test_invalid_or_unresolved_band_is_rejected(self):
        f = np.fft.fftfreq(128, 1/1000.)
        for bandwidth in (0., np.nan, .1):
            with self.assertRaises(ValueError):
                azimuth_common_band_filter(f, bandwidth, .5)


class Surface:
    """Small scene for interface checks; no assertion of physical image quality."""
    def load(self, path, compute):
        self.Lx, self.Ly = 128., 512.
        self.dx = self.dy = 8.
        self.Vx = np.zeros((64,16))
        self.Vz = np.zeros_like(self.Vx)
        self.Dz = np.zeros_like(self.Vx)


class ProductHeaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        example = Path(__file__).resolve().parents[1]/'par/sim_example_rosel.cfg'
        self.cfg = ocs_io.ConfigFile(str(example))
        self.cfg.mode.definition = 'RWV'
        resolve_acquisition(self.cfg)
        self.cfg.processing.azimuth_output_decimation = 1
        self.cfg.sim.memory_limit_gib = 0
        self.cfg.sim.nworkers = 1
        self.cfg.sim.add_point_target = False
        self.cfg.sar.num_ch = 2
        self.cfg.ocean.Lx = 128.
        self.cfg.ocean.Ly = 512.
        self.cfg.ocean.dx = self.cfg.ocean.dy = 8.
        self.cfg.insar.resolution = [32.,32.]
        self.cfg.srg.nesz = -np.inf
        for section in ('processing','insar','ati','L2_wavespectrum'):
            target = getattr(self.cfg,section)
            for name in vars(target):
                if name.startswith('plot_') and isinstance(getattr(target,name),bool):
                    setattr(target,name,False)
        self.cfg.processing.reramp = False
        self.raw = self.root/'raw.nc'
        # Upsampled grid at 3x the acquisition PRF. No actual reconstruction is
        # performed here: only the focusing/downstream sample timing contract.
        fs, pulse_prf = 4134., 1378.
        shape = (1,2,192,32)
        rng = np.random.default_rng(62)
        samples = rng.normal(size=shape)+1j*rng.normal(size=shape)
        file = ocs_io.RawFile(str(self.raw),'w',shape)
        file.set('raw_data*', samples)
        for name,value in dict(f0=self.cfg.sar.f0,prf=pulse_prf,
                sr0=782975.,az0=-96*6829.444/fs,v_ground=6829.444,
                inc_angle=30.,num_ch=2,orbit_alt=693000.,
                rg_sampling=69968448.,rg_bw=64785600.,b_ati=[0.,2.2],b_xti=[0.,0.]).items():
            file.set(name,value)
        metadata.write_sampling(file.__file__,fs,pulse_prf)
        metadata.write_geometry(file.__file__,self.cfg,['vv'])
        SarAntenna.from_config(self.cfg).save(file.__file__)
        file.__file__.raw_data_state='ideal'
        file.__file__.createVariable('cal_factor','f8')[...] = 1.
        file.__file__.renameVariable('sr_pt','unused_test_range_history')
        file.close()
        self.cfg.save(str(self.root/'baseline.cfg'))
        self.stale = copy.deepcopy(self.cfg)
        self.stale.RWV.PRF[0] = 1000.
        self.stale.RWV.pulse_bw[0] = 1.e7
        self.stale.RWV.over_fs = 1.5
        self.stale.RWV.pol = 'hh'
        self.stale.RWV.mode = 'stripmap'
        self.stale.sar.f0 *= 1.2
        self.stale.sar.num_ch = 5
        self.stale.orbit.Horb += 10000.
        self.stale.orbit.mean_anomaly += 5.
        self.stale.ocean.Ly = 1024.
        self.stale.save(str(self.root/'stale.cfg'))
        self.addCleanup(plt.close,'all')

    def focus(self, cfg='stale.cfg', output='slc.nc', **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            sar_focus(str(self.root/cfg),str(self.raw),str(self.root/output),**kwargs)
        return self.root/output

    def test_focuser_uses_header_geometry_and_actual_upsampled_rate(self):
        baseline = self.focus('baseline.cfg','baseline.nc')
        stale = self.focus()
        with Dataset(baseline) as a, Dataset(stale) as b:
            np.testing.assert_array_equal(a['slc_r'][:],b['slc_r'][:])
            np.testing.assert_array_equal(a['slc_i'][:],b['slc_i'][:])
            self.assertEqual(metadata.azimuth_sampling(b),4134.)
            self.assertEqual(metadata.scalar(b,'prf'),1378.)
            self.assertEqual(metadata.scalar(b,'rg_sampling'),69968448.)
            self.assertEqual(metadata.scalar(b,'f0'),self.cfg.sar.f0)
            self.assertEqual(metadata.scalar(b,'num_ch'),2)
            self.assertEqual(b['slc_r'].shape[2],int(np.ceil(512*4134/6829.444)))
            self.assertEqual(b.acquisition_mode,'scansar')
            self.assertEqual(json.loads(b.polarizations),['vv'])
            duration = b.dc_burst_stop_s-b.dc_burst_start_s
            self.assertAlmostEqual(duration,192/4134.)
            slant_range = b['scansar_slant_range'][:]
            self.assertEqual(slant_range.shape, (b['slc_r'].shape[-1],))
            velocity = b.dc_effective_velocity_m_s
            wavelength = constants.c / metadata.scalar(b, 'f0')
            half_span = duration / 2.
            burst_bandwidth = 2 * (2 * velocity**2 * half_span
                                   / (wavelength * np.hypot(slant_range, velocity * half_span)))
            np.testing.assert_allclose(b['scansar_burst_doppler_bandwidth'][:], burst_bandwidth)
            np.testing.assert_allclose(b['scansar_doppler_bandwidth_margin'][:],
                                       burst_bandwidth - b.processed_doppler_bandwidth_hz)

    def test_decimation_keeps_focusing_grid_and_updates_slc_sampling(self):
        full = self.focus('baseline.cfg', 'full.nc')
        self.cfg.processing.azimuth_output_decimation = 3
        self.cfg.save(str(self.root/'decimated.cfg'))
        decimated = self.focus('decimated.cfg', 'decimated.nc')

        with Dataset(full) as a, Dataset(decimated) as b:
            self.assertEqual(metadata.azimuth_sampling(b), 1378.)
            self.assertEqual(metadata.scalar(b, 'prf'), 1378.)
            self.assertEqual(b.azimuth_focusing_sample_rate_hz, 4134.)
            self.assertEqual(b.azimuth_fft_size, a.azimuth_fft_size)
            self.assertEqual(b.dc_burst_start_s, a.dc_burst_start_s)
            self.assertEqual(b.dc_burst_stop_s, a.dc_burst_stop_s)
            self.assertEqual(metadata.scalar(a, 'az0'), metadata.scalar(b, 'az0'))
            np.testing.assert_array_equal(a['slc_r'][:, :, ::3, :], b['slc_r'][:])
            np.testing.assert_array_equal(a['slc_i'][:, :, ::3, :], b['slc_i'][:])
            np.testing.assert_allclose(a['sin_az'][::3], b['sin_az'][:], atol=1e-14)
            np.testing.assert_array_equal(a['dc_processing_frequency'][:], b['dc_processing_frequency'][:])

        reader = ocs_io.ProcFile(decimated, 'r')
        try:
            response = scansar_response_model(None, reader)
            self.assertEqual(response['fs'], 1378.)
            self.assertEqual(response['processing_fs'], 4134.)
        finally:
            reader.close()

    def test_scansar_output_decimation_rejects_aliasing(self):
        for factor, reramp, message in ((7, False, 'must exceed the processed Doppler bandwidth'),
                                        (3, True, 'requires processing.reramp=False')):
            with self.subTest(factor=factor, reramp=reramp):
                self.cfg.processing.azimuth_output_decimation = factor
                self.cfg.processing.reramp = reramp
                self.cfg.save(str(self.root/'invalid.cfg'))
                with self.assertRaisesRegex(ValueError, message):
                    self.focus('invalid.cfg')

    def test_decimated_point_target_plot_uses_shared_scene_coordinates(self):
        self.cfg.sim.add_point_target = True
        self.cfg.processing.azimuth_output_decimation = 3
        self.cfg.save(str(self.root/'targets.cfg'))
        with Dataset(self.raw, 'a') as raw:
            cfg = metadata.focusing_configuration(self.cfg, raw)
            incidence = np.deg2rad(cfg.mode.inc_angle)
            _, look, _ = next(target for target in point_target_geometry(cfg, incidence)
                              if target[0] == 'center')
            raw['sr0'][...] = make_geohistory(cfg, incidence).sr_spl(look, 0).item() - 20.
            raw.reconstruction_phase_reference_baselines = json.dumps([1.1, 6.6])

        with patch('oceansar.sar_l1.sar_processor.plot_point_target_azimuth_grid') as plot, \
             patch('oceansar.sar_l1.sar_processor.plot_scansar_doppler_bandwidth'):
            slc = self.focus('targets.cfg', 'targets.nc', plot_show=True)
        self.assertEqual(plot.call_count, 2)
        targets = []
        for call in plot.call_args_list:
            _, coordinates, _, sample_rate, *_ = call.args
            self.assertEqual(sample_rate, 1378.)
            self.assertAlmostEqual(call.kwargs['span'] / sample_rate, 8 / 643.)
            self.assertTrue(any(name == 'center' for name, _, _ in coordinates))
            targets.append(coordinates)
        self.assertEqual(targets[0], targets[1])
        with Dataset(slc) as data:
            np.testing.assert_array_equal(data['b_ati'][:], [0., 2.2])

    def test_scansar_image_extent_uses_header_and_short_scene_override(self):
        # A smaller acquired image than the simulated scene: current config
        # still specifies 20 km, so consulting it would produce a wrong crop.
        with Dataset(self.raw,'a') as dataset:
            dataset.burst_image_length_m=256.
        small=self.focus(output='small.nc')
        with Dataset(small) as dataset:
            self.assertEqual(dataset['slc_r'].shape[2],int(np.ceil(256*4134/6829.444)))
            self.assertEqual(dataset.burst_image_length_m,256.)
            self.assertGreaterEqual(dataset.azimuth_fft_size,dataset.azimuth_fft_minimum_size)
            self.assertEqual(dataset.azimuth_fft_minimum_size,
                             192+dataset.azimuth_focusing_filter_samples-1)
            self.assertEqual(dataset.azimuth_fft_size,
                             sp_fft.next_fast_len(dataset.azimuth_fft_minimum_size,real=False))

        # Short scene: default clips to scene length; override retains the
        # entire acquired image, while preserving the saved scene geometry.
        with Dataset(self.raw,'a') as dataset:
            dataset.burst_image_length_m=1024.
        clipped=self.focus(output='clipped.nc')
        self.cfg.processing.scansar_full_image=True
        self.cfg.save(str(self.root/'full.cfg'))
        full=self.focus('full.cfg','full.nc')
        with Dataset(clipped) as a,Dataset(full) as b:
            self.assertEqual(a['slc_r'].shape[2],int(np.ceil(512*4134/6829.444)))
            self.assertEqual(b['slc_r'].shape[2],int(np.ceil(1024*4134/6829.444)))
            self.assertEqual(b.scansar_full_image,1)
            self.assertEqual(json.loads(b.processing_geometry)['ocean']['Ly'],512.)
            self.assertTrue(np.isfinite(b['slc_r'][:]).all())

    def test_scansar_bandwidth_cap_and_threshold_select_and_record_deramp(self):
        with Dataset(self.raw, 'a') as dataset:
            metadata.write_sampling(dataset, 413.4, 413.4)
        cfg = self.cfg
        cfg.processing.elements.extend([
            'scansar_doppler_bw_limit', 'scansar_hybrid_min_bandwidth_ratio'])
        cfg.processing.scansar_doppler_bw_limit = 200.
        cfg.processing.scansar_hybrid_min_bandwidth_ratio = 1.1
        cfg.save(str(self.root/'hybrid.cfg'))
        cfg.processing.scansar_hybrid_min_bandwidth_ratio = 1.4
        cfg.save(str(self.root/'centered.cfg'))
        hybrid = self.focus('hybrid.cfg', 'hybrid.nc')
        centered = self.focus('centered.cfg', 'centered.nc')
        with Dataset(hybrid) as a, Dataset(centered) as b:
            self.assertEqual(a.processed_doppler_bandwidth_hz, 200.)
            self.assertEqual(b.processed_doppler_bandwidth_hz, 200.)
            self.assertEqual(a.scansar_deramp_model, 'hybrid')
            self.assertEqual(b.scansar_deramp_model, 'burst_centered')
            ratio = a['scansar_burst_doppler_bandwidth'][:].min() / 200.
            self.assertAlmostEqual(a.scansar_min_burst_to_processed_bandwidth_ratio, ratio)
            self.assertLess(a.scansar_hybrid_min_bandwidth_ratio, ratio)
            self.assertLess(ratio, b.scansar_hybrid_min_bandwidth_ratio)
            np.testing.assert_array_equal(a['dc_processing_power'][:], b['dc_processing_power'][:])
            self.assertFalse(np.allclose(a['slc_r'][:], b['slc_r'][:]))
        reader = ocs_io.ProcFile(hybrid, 'r')
        try:
            self.assertEqual(scansar_response_model(None, reader)['hybrid_bandwidth'], 200.)
        finally:
            reader.close()

    def test_scansar_crop_coordinates_do_not_depend_on_fft_parity(self):
        with Dataset(self.raw,'a') as dataset:
            dataset.burst_image_length_m=256.
        reference=self.focus(output='reference.nc')
        with Dataset(reference) as dataset:
            minimum=int(dataset.azimuth_fft_minimum_size)
        even_size=minimum+minimum%2
        self.cfg.processing.azimuth_fft_size=even_size
        self.cfg.save(str(self.root/'even.cfg'))
        self.cfg.processing.azimuth_fft_size=even_size+1
        self.cfg.save(str(self.root/'odd.cfg'))
        even=self.focus('even.cfg','even.nc')
        odd=self.focus('odd.cfg','odd.nc')
        with Dataset(even) as a,Dataset(odd) as b:
            self.assertEqual(a['slc_r'].shape,b['slc_r'].shape)
            self.assertAlmostEqual(metadata.scalar(a,'az0'),metadata.scalar(b,'az0'),places=10)

    def test_scipy_focusing_transforms_receive_configured_workers(self):
        # This checks thread dispatch, separately from the 3x-upsampled
        # geometry checks above. Keep its transform arrays small.
        with Dataset(self.raw,'a') as dataset:
            metadata.write_sampling(dataset,137.8,137.8)
        self.cfg.sim.nworkers=2
        self.cfg.save(str(self.root/'workers.cfg'))
        calls={}
        def record(name, function):
            # Record scalars only; MagicMock would keep all transform arrays.
            def wrapped(*args,**kwargs):
                calls.setdefault(name,[]).append(kwargs.get('workers'))
                return function(*args,**kwargs)
            return wrapped
        with patch('oceansar.sar_l1.sar_processor.sp_fft.fftn',new=record('fftn',sp_fft.fftn)), \
                patch('oceansar.sar_l1.sar_processor.sp_fft.fft',new=record('fft',sp_fft.fft)), \
                patch('oceansar.sar_l1.sar_processor.sp_fft.ifft',new=record('ifft',sp_fft.ifft)):
            output=self.focus('workers.cfg')
        for name in ('fftn','fft','ifft'):
            self.assertTrue(calls[name])
            self.assertTrue(all(workers==2 for workers in calls[name]))
        with Dataset(output) as dataset:
            self.assertEqual(dataset.fft_workers,2)

    def test_actual_rate_reaches_noise_dc_insar_ati_and_cross_spectra(self):
        reconstruction_groups = json.dumps([[0], [1, 2]])
        reconstruction_references = json.dumps([0., 0.])
        with Dataset(self.raw, 'a') as raw:
            raw.reconstruction_channel_groups = reconstruction_groups
            raw.reconstruction_phase_reference_baselines = reconstruction_references
            raw.azimuth_coregistered = 1
        system = self.root/'system.nc'
        sar_system_errors(str(self.root/'stale.cfg'),self.raw,system)
        with Dataset(system) as source:
            self.assertEqual(metadata.azimuth_sampling(source),4134.)
            self.assertEqual(metadata.polarizations(source,1),['vv'])
        slc = self.focus()
        dc = dc_process(self.root/'stale.cfg',slc,resolution=32.,plot=False,
                        scansar_correction=False,crlb=False)
        self.assertEqual(dc.attrs['fs_az_hz'],4134.)
        self.assertEqual(dc.polarization.values.tolist(),['vv'])
        self.assertAlmostEqual(dc.attrs['pixel_spacing_m'][0],6829.444/4134.)
        # Downstream stages must use the band actually focused into the SLC,
        # even if the current config now requests a different processing band.
        downstream = copy.deepcopy(self.stale)
        downstream.RWV.proc_bw[0] = 80.
        downstream.insar.plot_proc_ampl = True
        downstream.insar.plot_coh = True
        downstream.L2_wavespectrum.plot_proc_ampl = True
        downstream.L2_wavespectrum.plot_spectrum = True
        downstream.L2_wavespectrum.n_sublook = 3
        downstream.save(str(self.root/'downstream.cfg'))
        phases = []

        def capture_phase():
            axis = plt.gcf().axes[0]
            if axis.get_title() == 'InSAR Phase':
                phases.append(axis.images[0])

        with patch('oceansar.radarsim.insar_processor.OceanSurface',Surface), \
             patch('matplotlib.pyplot.show', side_effect=capture_phase) as show, \
             contextlib.redirect_stdout(io.StringIO()):
            insar_process(str(self.root/'downstream.cfg'),str(slc),'unused',str(self.root/'insar.nc'))
        self.assertEqual(show.call_count,4)
        self.assertEqual(len(phases),1)
        self.assertEqual(phases[0].get_cmap().name, 'bwr')
        self.assertAlmostEqual(sum(phases[0].get_clim()), 0.)
        self.assertFalse(plt.get_fignums())
        with Dataset(self.root/'insar.nc') as insar:
            self.assertEqual(metadata.azimuth_sampling(insar),4134.)
            self.assertEqual(metadata.scalar(insar,'prf'),1378.)
            self.assertEqual(insar.acquisition_mode,'scansar')
            self.assertEqual(insar.reconstruction_phase_reference_baselines, reconstruction_references)
            self.assertEqual(insar.azimuth_coregistered, 1)
        with patch('oceansar.radarsim.ati_processor.OceanSurface',Surface), \
             contextlib.redirect_stdout(io.StringIO()):
            ati = ati_process(str(self.root/'stale.cfg'),str(self.root/'insar.nc'),
                              'unused',str(self.root/'ati.txt'))
        self.assertEqual(ati.polarization.values.tolist(),['vv'])
        self.assertAlmostEqual(ati.attrs['pixel_spacing_m'][0],6829.444/4134.)
        with patch('oceansar.radarsim.L2_wavespectrum.OceanSurface',Surface), \
             patch('matplotlib.pyplot.show') as show, contextlib.redirect_stdout(io.StringIO()):
            l2_wavespectrum(str(self.root/'downstream.cfg'),str(slc),'unused',str(self.root/'xspec.nc'))
        self.assertEqual(show.call_count,8)
        self.assertFalse(plt.get_fignums())
        self.assertFalse(list(self.root.rglob('*.png')))
        spectrum = load_compressed_xspec(self.root/'xspec.nc')
        self.assertEqual(spectrum.attrs['az_sampling'],4134.)
        self.assertEqual(spectrum.attrs['prf'],1378.)
        self.assertEqual(spectrum.attrs['processed_doppler_bandwidth_hz'],643.)
        self.assertEqual(spectrum.attrs['reconstruction_channel_groups'], reconstruction_groups)
        self.assertEqual(spectrum.attrs['reconstruction_phase_reference_baselines'], reconstruction_references)
        self.assertEqual(spectrum.polarization.values.tolist(),['vv'])
        self.assertAlmostEqual(spectrum.attrs['azimuth_pixel_spacing'],6829.444/4134.)
        self.assertTrue(np.isfinite(spectrum.wxspec).all())

    def test_plot_save_false_displays_and_closes_without_creating_directory(self):
        cfg = copy.deepcopy(self.cfg)
        cfg.processing.plot_image_valid = True
        cfg.processing.plot_rcmc_dopp = cfg.processing.plot_rcmc_time = True
        cfg.processing.plot_path = 'unsaved'
        cfg.save(str(self.root/'plots.cfg'))
        snapshots = []
        def capture():
            snapshots.append(plt.gcf())
        with patch('matplotlib.pyplot.show',side_effect=capture):
            path = self.focus('plots.cfg')
        self.assertEqual(len(snapshots),6) # Three figures per channel.
        self.assertTrue(path.exists())
        self.assertFalse((self.root/'unsaved').exists())
        self.assertFalse(plt.get_fignums())
        image = snapshots[2].axes[0].images[0]
        self.assertEqual(snapshots[2].axes[0].get_aspect(),1.)
        with Dataset(path) as source:
            extent = image.get_extent()
            da = 6829.444/4134.
            self.assertAlmostEqual(extent[2],metadata.scalar(source,'az0')-.5*da)
            self.assertAlmostEqual(extent[3]-extent[2],source['slc_r'].shape[2]*da)

    def test_plots_can_be_saved_and_shown_then_closed(self):
        cfg = copy.deepcopy(self.cfg)
        cfg.processing.plot_image_valid = cfg.processing.plot_save = True
        cfg.processing.plot_path = 'new/nested/plots'
        cfg.save(str(self.root/'plots.cfg'))
        with patch('matplotlib.pyplot.show') as show, contextlib.chdir(self.root), \
             contextlib.redirect_stdout(io.StringIO()):
            sar_focus(str(self.root/'plots.cfg'),str(self.raw),'relative_slc.nc',plot_show=True)
        self.assertEqual(show.call_count,3)
        plot_path = self.root/'new/nested/plots'
        self.assertEqual(len(list(plot_path.glob('*.png'))),3)
        self.assertTrue((plot_path/'plot_scansar_doppler_bandwidth.png').is_file())
        self.assertFalse(plt.get_fignums())

    def test_saved_geometry_records_actual_surface_counts(self):
        from types import SimpleNamespace
        surface = SimpleNamespace(Lx=160.,Ly=640.,dx=10.,dy=10.,Nx=16,Ny=64)
        with Dataset(self.raw,'a') as source:
            metadata.write_geometry(source,self.cfg,['vv'],surface=surface)
            restored = metadata.focusing_configuration(self.stale,source)
        x,y = scene_coordinates(restored)
        self.assertEqual((x.size,y.size),(16,64))
        np.testing.assert_array_equal(x[[0,-1]],[-80.,80.])
        np.testing.assert_array_equal(y[[0,-1]],[-320.,320.])
        self.assertEqual(self.cfg.ocean.Lx,128.)

    def test_explicit_invalid_sampling_is_not_replaced_by_nominal_prf(self):
        with Dataset(self.raw,'a') as source:
            source['az_sampling'][...] = np.nan
        with self.assertRaisesRegex(ValueError,'az_sampling'):
            self.focus()

    def test_identical_input_output_is_rejected_without_touching_raw(self):
        original = self.raw.read_bytes()
        with self.assertRaises(ValueError):
            self.focus(output='raw.nc')
        self.assertEqual(self.raw.read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
