"""Paired refocus analysis uses shared support and independent-seed statistics."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from adpm.validation.refocus_half_bin_batches import compare_case, estimate, former_filter


class RefocusComparisonTests(unittest.TestCase):
    def test_paired_slope_change_is_measured_on_same_physical_centres(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            az=np.arange(-2000.,2001.,1000.)
            rg=np.arange(5)*500.
            reference=np.broadcast_to(3.+.1*az[:,None]/1000,(5,5))
            for name,offset,slope in (('old',1.,.4),('new',1.5,.1)):
                folder=root/name;folder.mkdir()
                residual=offset+slope*az[:,None]/1000+np.zeros((5,5))
                values=np.broadcast_to(reference+residual,(1,1,2,5,5)).copy()
                ds=xr.Dataset(dict(dc_shift_corrected=(('channel','polarization','estimator','azimuth','range'),values),
                                   dc=(('channel','polarization','estimator','azimuth','range'),values+.3)),
                              coords=dict(channel=[0],polarization=['vv'],estimator=['cde','sde'],azimuth=az,range=rg))
                ds.to_netcdf(folder/'dc_data.nc',engine='h5netcdf')
                ati=xr.Dataset(dict(lag_dc=(('lag','polarization','azimuth','range'),reference[None,None])),
                               coords=dict(lag=[4],polarization=['vv'],azimuth=az,range=rg))
                ati.to_netcdf(folder/'ati_maps.nc',engine='h5netcdf')
            records=compare_case(root/'old',root/'new')
            record=next(r for r in records if r['estimator']=='cde' and r['variable']=='residual_corrected')
            self.assertAlmostEqual(record['old']['slope_hz_per_km'],.4)
            self.assertAlmostEqual(record['new']['slope_hz_per_km'],.1)
            self.assertAlmostEqual(record['delta']['slope_hz_per_km'],-.3)
            self.assertAlmostEqual(record['delta']['mean_hz'],.5)
            self.assertEqual(record['windows'],25)
            self.assertTrue((root/'new/paired_maps.nc').exists())

    def test_seed_standard_error_and_former_filter_are_not_redefined(self):
        stats=estimate([1.,2.,3.,4.])
        self.assertEqual(stats['n'],4)
        self.assertAlmostEqual(stats['sem'],np.std([1.,2.,3.,4.],ddof=1)/2)
        self.assertIsNone(estimate([1.])['sem'])
        f=np.fft.fftfreq(2048,1/1378.)
        w=former_filter(f,643.,1.)
        correlation=np.sum(w*w*np.exp(2j*np.pi*f/1378.))
        self.assertAlmostEqual(np.angle(correlation)*1378/(2*np.pi),-1378/(2*2048))


if __name__=='__main__':unittest.main()
