"""Verify seed variance and physical support in the unattended comparison."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from adpm.validation.compare_current_ensemble import compare
from adpm.validation.publish_moving_comparison import publish


class CurrentEnsembleTests(unittest.TestCase):
    def test_seed_sd_is_not_sem_and_full_prf_is_not_extrapolated(self):
        with TemporaryDirectory() as temporary:
            source, output = Path(temporary)/'full', Path(temporary)/'corrected'
            seeds = [314,315,316]
            for root, offset, template in (
                    (source,0.,'seed{seed:04d}_{scene}_full_prf'),
                    (output,.25,'seed{seed:04d}_{scene}_fft_g08')):
                root.mkdir()
                az = np.arange(5.)+offset
                rg = np.arange(3.)
                values = np.stack([np.broadcast_to(i+az[:,None]*.1,(2,5,3)) for i in (-1.,0.,1.)])
                xr.Dataset({'dc_minus_ati':(('case','estimator','azimuth','range'),values)},
                    coords={'case':[f'seed{s}_moving' for s in seeds],
                        'seed':('case',seeds),'scene':('case',['moving']*3),
                        'estimator':['cde','sde'],'azimuth':az,'range':rg}).to_netcdf(
                            root/'matched_residuals.nc',engine='h5netcdf')
                for seed in seeds:
                    folder=root/template.format(seed=seed,scene='moving');folder.mkdir()
                    xr.Dataset({'lag_dc_mean':(('polarization','lag'),np.ones((1,4))*(-7.5))}).to_netcdf(
                        folder/'ati_maps.nc',engine='h5netcdf')
            (output/'manifest.json').write_text(json.dumps(dict(state='complete',seeds=seeds,
                guards=8,save_coarse=False,case_name_template='seed{seed:04d}_{scene}_fft_g08')))

            def nominal(source_case, destination):
                destination.mkdir(parents=True)
                xr.Dataset({'dc_crlb_std':(('azimuth','range'),np.ones((5,3))*2)},
                    coords={'azimuth':np.arange(5.)+.25,'range':np.arange(3.)}).to_netcdf(
                        destination/'scansar_crlb_reference.nc',engine='h5netcdf')

            with patch('adpm.validation.predict_scansar_crlb.predict',side_effect=nominal):
                report=compare(source,output)
            self.assertEqual(report['comparison_domain_windows'],12)
            for group in report['groups']:
                self.assertAlmostEqual(group['local_sample_sd_rms_hz'],1.)
                self.assertAlmostEqual(group['sd_over_crlb'],.5)
                self.assertAlmostEqual(group['mean_hz']['sem'],1/np.sqrt(3))
            with xr.open_dataset(output/'comparison/ensemble_vs_full_prf.nc',engine='h5netcdf') as saved:
                np.testing.assert_allclose(saved.dc_minus_ati.isel(variant=0),saved.dc_minus_ati.isel(variant=1))
            manifest=json.loads((output/'manifest.json').read_text())
            manifest['analysis_status']='complete'
            (output/'manifest.json').write_text(json.dumps(manifest))
            public=publish(output,Path(temporary)/'public-checkout')
            self.assertNotIn('/Users/',public.read_text())
            self.assertIn('Local SD',public.read_text())
            self.assertTrue((public.parent/'data/moving_current_ensemble/ensemble_vs_full_prf.png').exists())


if __name__ == '__main__':
    unittest.main()
