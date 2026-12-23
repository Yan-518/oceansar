"""Calibrate seed-level oscillation tests with correlated spatial noise."""
import unittest
import numpy as np
import xarray as xr
from adpm.validation.audit_dc_oscillation import harmonic_tests


class OscillationTests(unittest.TestCase):
    def test_spatial_overlap_does_not_manufacture_independent_trials(self):
        rng=np.random.default_rng(73);x=np.arange(14)*.5
        covariance=np.exp(-abs(x[:,None]-x[None,:])/.8)
        noises=rng.multivariate_normal(np.zeros(14),covariance,size=(600,10))
        hits=[]
        for noise in noises:
            data=xr.Dataset({'dc_minus_ati':(('seed','estimator','azimuth','range'),noise[:,None,:,None])},
                coords={'seed':np.arange(10),'estimator':['cde'],'azimuth':1000*x,'range':[0.]})
            rows=harmonic_tests(data,'Gaussian null')
            hits.append(rows[1]['p_unadjusted']<.05)
        self.assertTrue(.025<np.mean(hits)<.08,np.mean(hits))
        signal=5*np.sin(2*np.pi*2*x/(14*.5))
        data['dc_minus_ati'][:]=noises[0,:,None,:,None]+signal[None,None,:,None]
        row=harmonic_tests(data,'Injected oscillation')[1]
        self.assertLess(row['p_unadjusted'],1e-5)


if __name__=='__main__':unittest.main()
