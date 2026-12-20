import unittest

import numpy as np
import xarray as xr

from adpm.validation.compare_raw_interpolators import matched_residual,residual_statistics


class MatchedDopplerTests(unittest.TestCase):
    def test_shared_scene_ramp_cancels_and_residual_ramp_is_measured(self):
        azimuth=np.array([-1000.,0.,1000.])
        ranges=np.array([100.,300.])
        dense_az=np.linspace(-1500,1500,7)
        dense_rg=np.linspace(0,400,5)
        # Both estimators contain the same scene ramp. Only the second DC
        # estimate has an additional slope; range variation survives detrending.
        truth=lambda az,rg:-8.+.3*az[:,None]/1000+.2*rg[None,:]/1000
        common=truth(azimuth,ranges)
        dc_values=np.stack((common+2,common+2+.5*azimuth[:,None]/1000+[-.1,.1]))
        dc=xr.Dataset(dict(dc_shift_corrected=(('channel','polarization','estimator','azimuth','range'),
            dc_values[None,None])),coords=dict(estimator=['cde','sde'],azimuth=azimuth,range=ranges),
            attrs=dict(effective_resolution_m=[2000.,2000.]))
        ati=xr.Dataset(dict(lag_dc=(('lag','polarization','azimuth','range'),
            truth(dense_az,dense_rg)[None,None])),
            coords=dict(azimuth=dense_az,range=dense_rg),attrs=dict(effective_resolution_m=[2000.,2000.]))
        field,reference,residual,az,rg=matched_residual(dc,ati)
        np.testing.assert_allclose(reference,common)
        first=residual_statistics(residual[0],az)
        self.assertAlmostEqual(first['mean_hz'],2.)
        self.assertAlmostEqual(first['slope_hz_per_km'],0.)
        second=residual_statistics(residual[1],az)
        self.assertAlmostEqual(second['slope_hz_per_km'],.5)
        self.assertAlmostEqual(second['detrended_rms_hz'],.1)
        # No extrapolation: matching ATI coverage must also mask the DC
        # samples used for the separately reported common-domain means.
        cropped=ati.isel(azimuth=slice(2,None))
        field,reference,residual,az,rg=matched_residual(dc,cropped)
        self.assertTrue(np.isnan(field[:,0]).all())
        self.assertTrue(np.isnan(reference[0]).all())
        self.assertAlmostEqual(residual_statistics(residual[0],az)['valid_fraction'],2/3)
        ati.attrs['effective_resolution_m']=[1000.,1000.]
        with self.assertRaisesRegex(ValueError,'averaging resolutions differ'):
            matched_residual(dc,ati)


if __name__=='__main__':unittest.main()
