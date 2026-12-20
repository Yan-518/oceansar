"""Independent scene, ScanSAR image and padded processing extents."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import fft as sp_fft

from oceansar.ocs_io.product_metadata import burst_image_length
from oceansar.sar_l1.sar_processor import (
    scansar_azimuth_grid, azimuth_filter_samples, range_processing_grid,
)
from oceansar import constants


class ScanSARGridTests(unittest.TestCase):
    def test_scene_larger_shorter_and_full_image_override(self):
        fs, vg, raw = 1378., 6829.444, 1653
        for scene, full, length in ((40000.,False,20000.),
                                   (10000.,False,10000.),
                                   (10000.,True,20000.)):
            with self.subTest(scene=scene,full=full):
                count, minimum, offset = scansar_azimuth_grid(
                    scene,20000.,fs,vg,raw,doppler_rate=600.,full_image=full)
                self.assertEqual(count,int(np.ceil(length*fs/vg)))
                self.assertEqual(minimum,max(raw+azimuth_filter_samples(fs,600.)-1,count))
                for fft_size in (minimum,minimum+1,2*minimum):
                    insert=(fft_size-raw)//2
                    self.assertGreaterEqual(insert+offset,0)
                    self.assertLessEqual(insert+offset+count,fft_size)
                    # Crop coordinates, including half-sample tie choice, must
                    # remain identical for odd/even FFT lengths.
                    self.assertEqual(-insert+(insert+offset),offset)
                self.assertLessEqual(abs(offset+(count-raw)/2),.5)

    def test_uses_actual_sample_rate_and_unannotated_scene_fallback(self):
        a=scansar_azimuth_grid(10000.,20000.,1378.,6829.444,1653,doppler_rate=600.)
        b=scansar_azimuth_grid(10000.,20000.,4134.,6829.444,4959,doppler_rate=600.)
        self.assertLessEqual(abs(b[0]-3*a[0]),2)
        self.assertEqual(a,scansar_azimuth_grid(10000.,None,1378.,6829.444,1653,doppler_rate=600.))

    def test_longer_scene_does_not_increase_convolution_guard(self):
        small=scansar_azimuth_grid(20000.,20000.,1378.,6829.444,1653,doppler_rate=600.)
        large=scansar_azimuth_grid(40000.,20000.,1378.,6829.444,1653,doppler_rate=600.)
        self.assertEqual(small,large)

    def test_filter_support_uses_full_band_or_stripmap_band_and_slowest_rate(self):
        self.assertEqual(azimuth_filter_samples(1378.,600.),3165)
        self.assertEqual(azimuth_filter_samples(1378.,600.,643.),1477)
        self.assertEqual(azimuth_filter_samples(1378.,[-650.,-600.]),3165)
        self.assertEqual(azimuth_filter_samples(1378.,600.,2000.),3165)
        for rate in (0.,np.nan,[],[600.,0.]):
            with self.assertRaises(ValueError):
                azimuth_filter_samples(1378.,rate)
        minimum=1653+azimuth_filter_samples(1378.,600.)-1
        fast=sp_fft.next_fast_len(minimum,real=False)
        self.assertGreaterEqual(fast,minimum)
        self.assertLess(fast,8192)

    def test_retained_single_filter_convolution_has_no_period_wrap(self):
        rng=np.random.default_rng(63)
        for raw in (5,6):
            for output in (3,4,13,14):
                # A compact, centred Nh=7 impulse response, unlike the
                # infinite tails excluded by the nominal chirp approximation.
                nh=7
                count, minimum, offset=scansar_azimuth_grid(
                    output,output,1.,1.,raw,doppler_rate=1/nh)
                for n in (minimum,minimum+1):
                    samples=rng.normal(size=raw)+1j*rng.normal(size=raw)
                    impulse=np.zeros(n,complex)
                    support=np.arange(-(nh//2),nh//2+1)
                    impulse[support%n]=rng.normal(size=nh)+1j*rng.normal(size=nh)
                    insert=(n-raw)//2
                    padded=np.zeros(n,complex)
                    padded[insert:insert+raw]=samples
                    actual=np.fft.ifft(np.fft.fft(padded)*np.fft.fft(impulse))
                    expected=[]
                    for k in range(count):
                        lags=offset+k-np.arange(raw)
                        valid=(lags>=-(n//2)) & (lags<=(n-1)//2)
                        expected.append(np.sum(samples[valid]*impulse[lags[valid]%n]))
                    np.testing.assert_allclose(actual[insert+offset:insert+offset+count],
                                               expected,atol=1e-13)

    def test_invalid_lengths_and_override_are_rejected(self):
        for length in (0.,-1.,np.nan,np.inf,True):
            with self.assertRaises(ValueError):
                scansar_azimuth_grid(100.,length,100.,10.,50,doppler_rate=600.)
        with self.assertRaises(ValueError):
            scansar_azimuth_grid(100.,200.,100.,10.,50,doppler_rate=600.,full_image='False')

    def test_image_length_header_is_authoritative(self):
        cfg=SimpleNamespace(mode=SimpleNamespace(image_length=20000.))
        product=SimpleNamespace(burst_image_length_m=12000.)
        self.assertEqual(burst_image_length(product,cfg),12000.)
        self.assertEqual(burst_image_length(SimpleNamespace(),cfg),20000.)
        product.burst_image_length_m=np.nan
        with self.assertRaises(ValueError):
            burst_image_length(product,cfg)

    def test_range_grid_guards_migration_before_fast_size_rounding(self):
        fs=constants.c/2  # one metre per range sample
        with patch('oceansar.sar_l1.sar_processor.geohistory_reference_filter',
                   return_value=(np.array([10.2,9.5]),None,None,None)) as reference:
            fft_size,minimum,guard=range_processing_grid(None,.4,100,fs,1378.,1.2575e9)
        self.assertEqual(guard,12)
        self.assertEqual(minimum,112)
        self.assertEqual(fft_size,sp_fft.next_fast_len(minimum,real=False))
        call=reference.call_args
        np.testing.assert_array_equal(call.args[2],[-689.,689.])
        self.assertEqual(call.args[3],1.2575e9-fs/2)


if __name__=='__main__':
    unittest.main()
