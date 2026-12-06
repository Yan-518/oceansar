"""Numerical monostatic GMFs from the same surface and facet models as SAR raw generation."""

from collections import namedtuple

import numpy as np
import xarray as xr
from drama.utils import get_par_file

from oceansar import closure, nrcs, ocs_io, utils
from oceansar.constants import c, g
from oceansar.ocs_io.sar_config import resolve_acquisition
from oceansar.surfaces import OceanSurface
from oceansar.surfaces.field_plots import plot_ocean_fields
from oceansar.surfaces.hydrodynamic import (
    MODELS, HydrodynamicModulation, bragg_action_slope, bragg_power_gain,
)
from oceansar.swell_spec.dir_swell_spec import ardhuin_swell_spec


GMF = namedtuple('GMF', ['U10', 'azimuth', 'incident', 'NRCS_hh', 'NRCS_vv', 'v_r_whh', 'v_r_wvv',
                         'v_ATI_hh', 'v_ATI_vv', 'sigma_v_r', 'sigma_v_r_whh', 'sigma_v_r_wvv',
                         'surfcoh_ati_hh', 'surfcoh_ati_vv'])


class RadarSurface:
    """Evaluate scattering statistics for a fixed ocean, using a local plane-wave look.

    Azimuths and wind direction are measured from +x towards +y in degrees.
    Range rate is positive away from the radar. Doppler in Hz uses -2*f0/c
    times range rate, including the signed travelling Bragg branch velocities.
    Finite-lag statistics use the expected Bragg covariance; surface_S can
    additionally return a realization with the current simulator's speckle.
    """

    def __init__(self, cfg_file=None, ntimes=2, t_step=1e-2, pol='DP', winddir=0, U10=None,
                 po_model=None, *, seed=None, hmtf_model=None, scene_size=None, grid_spacing=None):
        self.cfg = (cfg_file if isinstance(cfg_file, ocs_io.ConfigFile)
                    else ocs_io.ConfigFile(get_par_file(parfile=cfg_file)))
        cfg = resolve_acquisition(self.cfg)
        radar = cfg.sar if hasattr(cfg, 'sar') else cfg.radar
        mode = getattr(cfg, 'mode', radar)
        self.f0 = float(radar.f0)
        self.k0 = 2*np.pi*self.f0/c
        self.pol = str(getattr(mode, 'pol', getattr(radar, 'pol', 'VV')) if pol is None else pol).lower()
        if self.pol not in ('dp', 'hh', 'vv'):
            raise ValueError('pol must be DP, hh or vv')
        self.pols = ('hh', 'vv') if self.pol == 'dp' else (self.pol,)
        self.ntimes, self.t_step = int(ntimes), float(t_step)
        if self.ntimes != ntimes or self.ntimes < 1 or not np.isfinite(t_step) or t_step <= 0:
            raise ValueError('Use positive ntimes and t_step')
        self.seed = utils.get_sim_seed(cfg) if seed is None else seed
        if self.seed is None:
            self.seed = np.random.SeedSequence().entropy
        self.hmtf = HydrodynamicModulation.from_config(cfg.srg, hmtf_model)
        self.specular_mode = po_model or cfg.srg.scat_spec_mode
        self.wind_u = cfg.ocean.wind_U if U10 is None else float(U10)
        self.wind_dir = np.deg2rad(cfg.ocean.wind_dir if winddir is None else winddir)
        ocean = cfg.ocean
        self.surface = OceanSurface()
        compute = ['D', 'Diff', 'V']
        if cfg.srg.scat_spec_enable:
            compute.append('Diff2')
        if self.hmtf.fields:
            compute.append('hMTF')
        lx, ly = (ocean.Lx, ocean.Ly) if scene_size is None else scene_size
        dx, dy = (ocean.dx, ocean.dy) if grid_spacing is None else np.broadcast_to(grid_spacing, (2,))
        self.surface.init(
            lx, ly, dx, dy, ocean.cutoff_wl, ocean.spec_model, ocean.spread_model,
            self.wind_dir, ocean.wind_fetch, self.wind_u, ocean.current_mag,
            np.deg2rad(ocean.current_dir),
            dir_swell_dir=getattr(ocean, 'dir_swell_dir', 0.),
            freq_r=getattr(ocean, 'freq_r', .068), sigf=getattr(ocean, 'sigf', .007),
            sigs=getattr(ocean, 'sigs', 8.), Hs=getattr(ocean, 'Hs', 1.),
            swell_dir_enable=getattr(ocean, 'swell_dir_enable', False),
            swell_enable=ocean.swell_enable, swell_ampl=ocean.swell_ampl,
            swell_dir=np.deg2rad(ocean.swell_dir), swell_wl=ocean.swell_wl,
            choppy_enable=ocean.choppy_enable, compute=compute, opt_res=ocean.opt_res,
            fft_max_prime=ocean.fft_max_prime, depth=getattr(ocean, 'depth', None),
            dir_swell_spec=ardhuin_swell_spec, workers=getattr(cfg.sim, 'nworkers', 1),
            rng=utils.random_generator(self.seed, 'surface'), hmtf=self.hmtf)
        self._surface_time = None
        self.set_inc(getattr(mode, 'inc_angle', getattr(radar, 'inc_angle', 35.)))

    def set_inc(self, inc_deg=25):
        """Set the local incidence angle and rebuild the geometry-specific scatterers."""
        if not 0 < inc_deg < 90:
            raise ValueError('Incidence angle must be between 0 and 90 degrees')
        self.incidence_deg = float(inc_deg)
        self.inc_angle = np.deg2rad(self.incidence_deg)
        self.sin_inc, self.cos_inc = np.sin(self.inc_angle), np.cos(self.inc_angle)
        self.slope = (bragg_action_slope(self.cfg, self.surface, self.k0, self.inc_angle)
                      if self.hmtf.model == 'orbital_straining' else 0.)
        surface, srg = self.surface, self.cfg.srg
        self.bragg = self.specular = None
        if srg.scat_bragg_enable:
            if srg.scat_bragg_model != 'romeiser97':
                raise NotImplementedError(f'Unsupported Bragg model {srg.scat_bragg_model}')
            self.bragg = nrcs.RCSRomeiser97(
                self.k0, np.array([[self.inc_angle]]), 'DP' if self.pol == 'dp' else self.pol,
                surface.dx, surface.dy, surface.wind_U_eff, surface.wind_dir_eff,
                surface.wind_fetch, srg.scat_bragg_spec, srg.scat_bragg_spread,
                srg.scat_bragg_d, use_lut=False,
                unresolved_tilt=getattr(srg, 'bragg_unresolved_tilt', False),
                surface_cutoff_wl=self.cfg.ocean.cutoff_wl)
        if srg.scat_spec_enable:
            if self.specular_mode == 'kodis':
                self.specular = nrcs.RCSKodis(self.inc_angle, self.k0, surface.dx, surface.dy)
            else:
                self.specular = nrcs.RCSKA(self.specular_mode, self.k0, surface.x, surface.y,
                                           surface.dx, surface.dy)

    def copy_fourier_modes_from(self, reference):
        """Pair the surface with a finer RadarSurface on the same scene."""
        self.surface.copy_fourier_modes_from(reference.surface)
        self._surface_time = None

    def plot_surface(self, azimuth=0., *, time=0., directory=None):
        """Generate the ocean height, slopes and modulation maps and cuts."""
        self._surface_time = None
        return plot_ocean_fields(self.surface, self.hmtf, self.slope,
                                 azimuth=azimuth, time=time, directory=directory)

    def _facet_scattering(self, az, slant, *, fixed_look=False):
        surface = self.surface
        spec_field = 0j if self.specular is None else nrcs.specular_field(
            self.specular, az, slant, self.inc_angle, surface.Dz, surface.Diffx, surface.Diffy,
            surface.Diffxx, surface.Diffyy, surface.Diffxy)
        if self.bragg is None:
            return spec_field, (None,) * len(self.pols)
        if fixed_look:
            powers = self.bragg.rcs_fixed_look(az, surface.Diffx, surface.Diffy,
                                               surface.rmss_x, surface.rmss_y)
        else:
            powers = self.bragg.rcs(az, surface.Diffx, surface.Diffy)
        return spec_field, powers if self.pol == 'dp' else (powers,)

    def _observe(self, az_deg, keep_fields=False, *, snapshot_cache=None, fixed_look=False):
        surface = self.surface
        rows, columns = surface.Ny, surface.Nx
        area = surface.dx*surface.dy*rows*columns
        az = np.deg2rad(az_deg)
        lx, ly = self.sin_inc*np.cos(az), self.sin_inc*np.sin(az)
        position = lx*surface.x.astype(float) + ly*surface.y[:, None].astype(float)
        q_b = 2*self.k0*self.sin_inc
        c_b = self.sin_inc*np.sqrt(g/q_b + .072e-3*q_b)
        tau = closure.grid_coherence(self.wind_u, surface.dx, self.f0) if self.bragg is not None else np.inf
        lag_coherence = np.exp(-(self.t_step/tau)**2)
        want_fields = self.ntimes > 1 or keep_fields
        names = ('power', 'orbital_sum', 'orbital_squared', 'bragg_sum', 'lag', 'power_a', 'power_b')
        stats = {pol: dict.fromkeys(names, 0.) for pol in self.pols}
        result = {f'scene_{pol}': None for pol in ('hh', 'vv')}
        result.update({f'NRCS_{pol}': None for pol in ('hh', 'vv')})
        for pol in self.pols:
            result[f'NRCS_{pol}'] = np.empty(self.ntimes)
            if keep_fields:
                result[f'scene_{pol}'] = np.empty((self.ntimes, rows, columns), dtype=complex)

        scatterers = ()
        if keep_fields and self.bragg is not None:
            scatterers = tuple(closure.randomscat_ts(
                tau, (rows, columns), 1/self.t_step, rng=utils.random_generator(self.seed, stream))
                for stream in ('bragg_negative', 'bragg_positive'))
        previous = {}
        previous_spec = None
        clip_count = 0
        modulation_minimum = np.inf
        modulation_sum = modulation_squared = radial_sum = radial_squared = 0.
        for index in range(self.ntimes):
            time = index*self.t_step
            if time != self._surface_time:
                surface.t = time
                self._surface_time = time
            radial = lx*surface.Vx + ly*surface.Vy - self.cos_inc*surface.Vz
            radial_sum += radial.sum(dtype=float)
            radial_squared += np.einsum('ij,ij->', radial, radial, dtype=float)
            if index == 0 and keep_fields:
                result['v_r'], result['height'] = radial, surface.Dz.copy()
            radial2 = radial**2
            mod = self.hmtf.modulation(surface, az, self.slope)
            gain = bragg_power_gain(mod)
            if self.hmtf.fields:
                clip_count += np.count_nonzero(mod <= -1.)
                modulation_minimum = min(modulation_minimum, float(np.min(mod)))
                modulation_sum += np.sum(mod, dtype=float)
                modulation_squared += np.einsum('ij,ij->', mod, mod, dtype=float)

            slant = position + lx*surface.Dx + ly*surface.Dy - self.cos_inc*surface.Dz
            if snapshot_cache is None:
                spec_field, powers = self._facet_scattering(az, slant, fixed_look=fixed_look)
                spec_power = np.abs(spec_field)**2
                spec_cov = 0j if previous_spec is None else np.sum(spec_field*previous_spec.conjugate())
                previous_spec = spec_field
            else:
                key = (self.inc_angle, az)
                if key not in snapshot_cache:
                    spec_field, powers = self._facet_scattering(az, slant, fixed_look=fixed_look)
                    snapshot_cache[key] = np.abs(spec_field)**2, powers
                spec_power, powers = snapshot_cache[key]
                spec_cov = 0j
            if self.bragg is not None and want_fields:
                phase = -2j*self.k0*slant
                cap = 2j*self.k0*c_b*time
                propagator = np.exp(np.stack((phase-cap, phase+cap)))
            scats = tuple(scatterer.scats(time) for scatterer in scatterers)
            for pol, power in zip(self.pols, powers):
                power_total = np.broadcast_to(spec_power, (rows, columns)).copy()
                bragg_velocity_sum = 0.
                if power is not None:
                    if snapshot_cache is None:
                        power *= gain
                    else:
                        power = power*gain
                    power_total += power[0] + power[1]
                    bragg_velocity_sum = c_b*(power[0].sum(dtype=float) - power[1].sum(dtype=float))
                sum_power = power_total.sum(dtype=float)
                result[f'NRCS_{pol}'][index] = sum_power/area
                accumulator = stats[pol]
                accumulator['power'] += sum_power
                accumulator['orbital_sum'] += np.sum(power_total*radial, dtype=float)
                accumulator['orbital_squared'] += np.sum(power_total*radial2, dtype=float)
                accumulator['bragg_sum'] += bragg_velocity_sum
                lag = spec_cov
                if power is not None and want_fields:
                    field = np.sqrt(power)*propagator
                    if pol in previous:
                        lag += lag_coherence*np.vdot(previous[pol], field)
                    previous[pol] = field
                if index:
                    accumulator['lag'] += lag
                    accumulator['power_b'] += sum_power
                    accumulator['power_a'] += result[f'NRCS_{pol}'][index-1]*area
                if keep_fields:
                    realization = result[f'scene_{pol}'][index]
                    realization[...] = spec_field
                    if power is not None:
                        realization += field[0]*scats[0] + field[1]*scats[1]

        count = self.ntimes*rows*columns
        result.update(
            sigma_v_r=np.sqrt(max(0., radial_squared/count - (radial_sum/count)**2)),
            modulation_min=modulation_minimum if self.hmtf.fields else 0.,
            modulation_mean=modulation_sum/count, modulation_rms=np.sqrt(modulation_squared/count),
            clipped_fraction=clip_count/count, action_slope=self.slope)
        for pol in ('hh', 'vv'):
            for key in ('v_r_w', 'sigma_v_r_w', 'v_ATI_', 'surfcoh_ati_', 'doppler_hz_'):
                result[key + pol] = np.nan
        for pol, sums in stats.items():
            total = sums['power']
            if total > 0.:
                orbital = sums['orbital_sum']/total
                result[f'v_r_w{pol}'] = orbital
                result[f'sigma_v_r_w{pol}'] = np.sqrt(max(0., sums['orbital_squared']/total-orbital**2))
                result[f'doppler_hz_{pol}'] = -2*self.f0/c*(orbital+sums['bragg_sum']/total)
            if sums['power_a'] > 0 and sums['power_b'] > 0 and sums['lag'] != 0:
                result[f'v_ATI_{pol}'] = -np.angle(sums['lag']) / (2*self.k0*self.t_step)
                result[f'surfcoh_ati_{pol}'] = sums['lag'] / np.sqrt(sums['power_a']*sums['power_b'])
        return result

    def surface_S(self, az_deg=0):
        """Return local scattering statistics and complex speckle realizations."""
        return self._observe(az_deg, keep_fields=True)

    def gmf(self, inc_deg, naz=12):
        """Return the historical namedtuple, evaluated without storing time cubes."""
        grid = self.gmf_dataset(inc_deg, naz)
        extract = {
            'NRCS': 'nrcs', 'v_r_w': 'orbital_range_rate', 'v_ATI': 'lag_range_rate',
            'sigma_v_r_w': 'weighted_orbital_std', 'surfcoh_ati': 'coherence',
        }
        def field(name):
            if name == 'sigma_v_r':
                return grid.orbital_std.values
            stem, pol = name[:-2].rstrip('_'), name[-2:]
            return grid[extract[stem]].sel(polarization=pol).values
        return GMF(self.wind_u, grid.azimuth.values, grid.incidence.values,
                   *(field(name) for name in GMF._fields[3:]))

    def gmf_dataset(self, inc_deg, naz=12, *, wind_relative=False, use_lut=False, _snapshot_cache=None):
        """Generate one sea realization's GMFs, optionally using 0° upwind.

        Use one LUT at each GMF look when ``use_lut`` is enabled.
        """
        if _snapshot_cache is not None and self.ntimes != 1:
            raise ValueError('Reusing the scattering snapshot requires ntimes=1')
        incs = np.atleast_1d(np.asarray(inc_deg, dtype=float))
        if int(naz) != naz or naz < 1 or incs.ndim != 1 or not incs.size:
            raise ValueError('Supply one or more incidence angles and a positive azimuth count')
        azs = np.arange(naz)*360./naz
        look_azimuths = (azs + np.rad2deg(self.wind_dir) + 180.) % 360. if wind_relative else azs
        shape = (incs.size, azs.size)
        per_pol = {
            'nrcs': 'NRCS_', 'doppler_hz': 'doppler_hz_', 'orbital_range_rate': 'v_r_w',
            'lag_range_rate': 'v_ATI_', 'weighted_orbital_std': 'sigma_v_r_w', 'coherence': 'surfcoh_ati_',
        }
        overall = {'orbital_std': 'sigma_v_r', 'modulation_min': 'modulation_min',
                   'modulation_mean': 'modulation_mean', 'modulation_rms': 'modulation_rms',
                   'clipped_fraction': 'clipped_fraction', 'action_slope': 'action_slope'}
        pol_arrays = {name: np.empty((*shape, 2)) for name in per_pol}
        overall_arrays = {name: np.empty(shape) for name in overall}
        for i, inc in enumerate(incs):
            self.set_inc(inc)
            for j, az in enumerate(look_azimuths):
                sample = self._observe(az, snapshot_cache=_snapshot_cache, fixed_look=use_lut)
                for name, prefix in per_pol.items():
                    for p, pol in enumerate(('hh', 'vv')):
                        values = sample[prefix+pol]
                        pol_arrays[name][i, j, p] = (np.nan if values is None else
                            np.mean(values) if name == 'nrcs' else np.abs(values) if name == 'coherence' else values)
                for name, key in overall.items():
                    overall_arrays[name][i, j] = sample[key]
        dims = ('incidence', 'azimuth')
        result = xr.Dataset(
            {**{name: (dims+('polarization',), values) for name, values in pol_arrays.items()},
             **{name: (dims, values) for name, values in overall_arrays.items()}},
            coords={'incidence': incs, 'azimuth': azs, 'polarization': ['hh', 'vv']},
            attrs={'wind_direction_deg': float(np.rad2deg(self.wind_dir)), 'carrier_frequency_hz': self.f0,
                   'azimuth_reference': 'wind_from' if wind_relative else 'scene_x',
                   'time_samples': self.ntimes, 'time_step_s': self.t_step,
                   'scene_size_m': [float(self.surface.Lx), float(self.surface.Ly)],
                   'grid_spacing_m': [float(self.surface.dx), float(self.surface.dy)],
                   'long_wave_spectrum': self.cfg.ocean.spec_model,
                   'short_wave_spectrum': self.bragg.sw_spec_func if self.bragg is not None else 'off',
                   'short_wave_spreading': self.bragg.sw_dir_func if self.bragg is not None else 'off',
                   'choppy_waves': int(self.surface.choppy_enable),
                   'doppler_convention': 'negative for increasing propagation range'})
        if self.bragg is not None:
            metadata = self.bragg.tilt_metadata()
            for name in ('bragg_unresolved_mss_x', 'bragg_unresolved_mss_y',
                         'bragg_unresolved_slope_cov_xy'):
                if name in metadata:
                    result[name] = metadata.pop(name)
            result.attrs.update(metadata)
        if wind_relative:
            result = result.assign_coords(look_azimuth=('azimuth', look_azimuths))
            result.azimuth.attrs.update(units='degree', long_name='Look relative to wind-from direction (0 upwind)')
        result.doppler_hz.attrs.update(units='Hz', long_name='Power-weighted Doppler including Bragg propagation')
        result.nrcs.attrs.update(units='m2/m2', long_name='Mean normalized radar cross section in linear power')
        result.clipped_fraction.attrs.update(units='1', long_name='Fraction of facets with modulation at or below -1')
        return result


def compare_hmtf_gmfs(cfg_file, *, winds, incidences, seeds, naz=12, winddir=0.,
                      scene_size=(1024., 1024.), grid_spacing=4., ntimes=2, t_step=.005, wind_relative=False):
    """Run off, legacy and straining GMFs with paired ocean seeds per wind speed."""
    cfg = cfg_file if isinstance(cfg_file, ocs_io.ConfigFile) else ocs_io.ConfigFile(cfg_file)
    winds, seeds = list(winds), list(seeds)
    if not winds or not seeds:
        raise ValueError('Supply at least one wind speed and one seed')

    def case(wind, seed, model):
        radar = RadarSurface(cfg, U10=wind, winddir=winddir, seed=seed, hmtf_model=model,
                             scene_size=scene_size, grid_spacing=grid_spacing, ntimes=ntimes, t_step=t_step)
        return radar.gmf_dataset(incidences, naz, wind_relative=wind_relative).expand_dims(hmtf_model=[model])

    result = xr.concat(
        [xr.concat(
            [xr.concat([case(wind, seed, model) for model in MODELS], dim='hmtf_model')
             .expand_dims(seed=[seed]) for seed in seeds], dim='seed')
         .expand_dims(wind_speed=[wind]) for wind in winds], dim='wind_speed')
    controls = HydrodynamicModulation.from_config(cfg.srg, 'orbital_straining')
    result.attrs.update(hmtf_relaxation_rate_s_inv=controls.relaxation_rate,
                        hmtf_min_wavelength_m=controls.min_wavelength,
                        current_speed_m_s=float(cfg.ocean.current_mag),
                        directional_swell=int(getattr(cfg.ocean, 'swell_dir_enable', False)),
                        monochromatic_swell=int(cfg.ocean.swell_enable),
                        specular_scattering=int(cfg.srg.scat_spec_enable))
    return result


def plot_hmtf_gmfs(gmf, *, wind, incidence, polarization='vv', reference=None):
    """Plot ensemble curves and paired differences from the no-modulation case."""
    from matplotlib import pyplot as plt

    view = gmf.sel(wind_speed=wind, incidence=incidence, polarization=polarization)
    if reference is not None:
        reference = reference.sel(wind_speed=wind, incidence=incidence, polarization=polarization,
                                  azimuth=view.azimuth, drop=True)
    figure, axes = plt.subplots(2, 2, sharex=True, layout='constrained', figsize=(11, 6))
    azimuth = np.r_[view.azimuth.values, 360.]

    def close_circle(values):
        return np.r_[values, values[0]]

    for (absolute, delta), (name, label) in zip(
            axes, (('nrcs', 'NRCS [dB]'), ('doppler_hz', 'Doppler [Hz]'))):
        data = view[name]
        ensemble = data.mean('seed')
        if name == 'nrcs':
            ensemble = 10*np.log10(ensemble)
            data = 10*np.log10(data)
        difference = data - data.sel(hmtf_model='off')
        for model, style in zip(MODELS, ('--', '-.', '-')):
            line, = absolute.plot(azimuth, close_circle(ensemble.sel(hmtf_model=model).values),
                                  linestyle=style, label=model.replace('_', ' '))
            if model != 'off':
                change = difference.sel(hmtf_model=model)
                center = change.mean('seed').values
                spread = change.std('seed').values
                delta.plot(azimuth, close_circle(center), linestyle=style, color=line.get_color())
                if change.sizes['seed'] > 1:
                    delta.fill_between(azimuth, close_circle(center-spread), close_circle(center+spread),
                                       color=line.get_color(), alpha=.15)
        if reference is not None and name in reference:
            values = reference[name].values
            if name == 'nrcs':
                values = 10*np.log10(values)
            if np.isfinite(values).any():
                absolute.plot(azimuth, close_circle(values), color='.15', linewidth=1.5,
                              label=reference[name].attrs['reference_model'])
        absolute.set_ylabel(label)
        delta.set_ylabel(f'Change in {label}')
        delta.axhline(0., color='0.5', linewidth=.7)
        for axis in (absolute, delta):
            axis.set_xticks(np.arange(0, 361, 60))
            axis.set_xlim(0., 360.)
            axis.grid(alpha=.25)
    axes[0, 0].set_title('Ensemble curves')
    axes[0, 1].set_title('Paired change from off (±1 seed standard deviation)')
    for axis in axes[:, 0]:
        axis.legend()
    azimuth_label = ('Wind-relative look [deg] · 0 upwind, 180 downwind'
                     if gmf.attrs.get('azimuth_reference') == 'wind_from' else 'Look azimuth [deg]')
    for axis in axes[-1, :]:
        axis.set_xlabel(azimuth_label)
    figure.suptitle(f'{polarization.upper()} · {wind:g} m/s wind · {incidence:g}° incidence')
    return figure


def view_surface(radsurf, rel, ml=2):
    """Plot a realized height and backscatter map."""
    from matplotlib import pyplot as plt

    surface = radsurf.surface
    extent = (0., surface.Lx, -surface.Ly/2, surface.Ly/2)
    field = rel[f'scene_{radsurf.pols[0]}'][0]
    sigma = utils.smooth(np.abs(field)**2, ml)/(surface.dx*surface.dy)
    figure, axes = plt.subplots(1, 2, layout='constrained')
    for axis, values, title, label in zip(
            axes, (rel['height'], utils.db(sigma)), ('Surface height', 'Backscatter'), ('m', 'dB')):
        image = axis.imshow(values, origin='lower', extent=extent)
        axis.set(title=title, xlabel='Ground range [m]', ylabel='Azimuth [m]')
        figure.colorbar(image, ax=axis, label=label)
    return figure


def v_r_stats(rsurf, rel, ml=1):
    """Plot true and per-polarization NRCS-weighted range-rate histograms."""
    from matplotlib import pyplot as plt

    velocity = rel['v_r']
    extent = max(float(np.max(np.abs(velocity))), .01)
    bins = np.linspace(-extent, extent, max(2, int(80*extent)+1))
    figure, axis = plt.subplots()
    for key in (None, *rsurf.pols):
        weights = None if key is None else utils.smooth(np.abs(rel[f'scene_{key}'][0])**2, ml)
        hist, edges = np.histogram(velocity, bins=bins, weights=weights, density=True)
        axis.stairs(hist, edges, label='True' if key is None else f'{key.upper()} weighted')
    axis.set(xlabel='Range rate [m/s]', ylabel='Probability density')
    axis.legend()
    return figure
