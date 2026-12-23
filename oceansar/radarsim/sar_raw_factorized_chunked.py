"""Factorized raw generation with bounded azimuth workspaces.

The public sar_raw entry point selects this backend for Bragg/Kodis scenes.
The independent unchunked path remains available for numerical comparisons
and KA specular modes that do not yet support spatial chunks.
"""

import os
import time
import argparse

import numpy as np
from matplotlib import pyplot as plt
from scipy import linalg
from scipy.integrate import trapezoid
import numexpr as ne
import datetime
from contextlib import closing

from tqdm import tqdm

from drama import utils as drtls
from drama.geo.geo_history import GeoHistory
from drama.performance.sar.sar_performance_common import calc_analysis_time
from oceansar.memory import memory_limited
from oceansar import utils
from oceansar import ocs_io as tpio
from oceansar.ocs_io import product_metadata as metadata
from oceansar.utils import geometry as geosar
from oceansar.radarsim.antenna_model import SarAntenna, resolve_acquisition, channel_positions
from oceansar import constants as const

from oceansar import nrcs as rcs
from oceansar import closure
from oceansar.radarsim import range_profile as raw

from oceansar.radarsim.point_targets import point_target_indices
from oceansar.surfaces import OceanSurface
from oceansar.surfaces.field_plots import plot_ocean_fields
from oceansar.surfaces.hydrodynamic import (
    HydrodynamicModulation, bragg_action_slope, bragg_power_gain,
)
from oceansar.surfaces.scene import SurfaceScene, periodic_azimuth_length
from oceansar.swell_spec import dir_swell_spec as s_spec
from oceansar.radarsim.factorize_raw import (
    aggregate_factorized_raw,
    bragg_azimuth_span,
    factorize_raw_params,
    factorization_scene_time,
    factorization_current_range,
    nominal_raw_time_span,
)


@memory_limited
def sar_raw_factorized_chunked(cfg_file, output_file, ocean_file, reuse_ocean_file=False,
                               plot_save=True, bistatic=False, dau=0, *,
                               blocks_per_chunk=16, factorization=None, overwrite=False):
    """Generate a factorized raw product using bounded azimuth workspaces.

    Parameters
    ----------
    cfg_file : str or path-like
        Simulator configuration. srg.factorize must be True. Supports Romeiser
        Bragg scattering, Kodis specular scattering and point targets.
    output_file : str or path-like
        Ideal, uncalibrated RawFile destination. Must be fresh unless overwrite
        is True. Variables, calibration, geometry and sampling follow sar_raw;
        chunk provenance is added.
    ocean_file : str or path-like
        Ocean initial-condition file to create or reuse.
    reuse_ocean_file : bool, optional
        Load ocean_file instead of creating another realization when possible.
    plot_save : bool, optional
        Retain the reference generator's diagnostic plotting behaviour.
    bistatic : bool, optional
        Pass bistatic geometry to GeoHistory; the same quasi-monostatic
        scattering/antenna approximations as sar_raw still apply.
    dau : float, optional
        Along-track spacecraft displacement in metres.
    blocks_per_chunk : int, optional
        Number of existing factorization blocks in each spatial work group.
        Defaults to 16. The last group may be smaller; the physical block
        sizes, centres, coarse times and interpolation remain unchanged.
    factorization : object, optional
        Same parameters/aggregate strategy interface as sar_raw, allowing
        validation of the coarse profiles before unchanged reconstruction.

    overwrite : bool, optional
        Allow replacing an existing raw output. Defaults to False for direct
        backend/test calls. Public sar_raw passes True to preserve its normal
        rerun behaviour; existing data are not removed before generation.

    Returns
    -------
    None
        Write ideal raw samples, metadata and diagnostics to disk. System
        errors and focusing remain explicit later orchestration steps.

    Notes
    -----
    Public sar_raw selects this implementation from srg.factorize. Initialization
    and writing originated in the unchunked backend at commit 2d6f7f4; propagate
    common fixes to both and preserve the independent equivalence checks.
    By default the FFT surface and coarse profiles cover the whole scene.
    ocean.periodic_azimuth_length bounds both to a Fourier period and enables
    regional reconstruction into a common raw grid. Absolute ranges remain
    float64 through origin subtraction and phase formation.
    sim.memory_limit_gib applies through the same monitored-worker decorator.
    """
    if (isinstance(blocks_per_chunk, (bool, np.bool_))
            or not isinstance(blocks_per_chunk, (int, np.integer))
            or blocks_per_chunk <= 0):
        raise ValueError('blocks_per_chunk must be a positive integer')
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError('overwrite must be a boolean')
    if not overwrite and os.path.exists(output_file):
        raise FileExistsError(output_file)

    print('-------------------------------------------------------------------')
    print(time.strftime("- OCEANSAR SAR RAW GENERATOR: %Y-%m-%d %H:%M:%S", time.localtime()))
    print('- Copyright (c) Gerard Marull Paretas, Paco Lopez Dekker')
    print('-------------------------------------------------------------------')

    ## CONFIGURATION FILE
    # Note: variables are 'copied' to reduce code verbosity
    cfg = resolve_acquisition(tpio.ConfigFile(cfg_file))
    period = periodic_azimuth_length(cfg.ocean)
    if period is not None and factorization is not None:
        raise ValueError('Periodic ocean regions use the production factorization strategy')
    if not cfg.srg.factorize:
        raise ValueError('Chunked generator requires srg.factorize=True')
    if cfg.srg.scat_spec_enable and cfg.srg.scat_spec_mode != 'kodis':
        raise NotImplementedError('Chunked specular generation currently supports only kodis')
    antennas = SarAntenna.from_config(cfg)
    b_ati, b_xti = channel_positions(cfg)
    has_cross_track_baseline = bool(np.any(b_xti != 0.0))
    seed = utils.get_sim_seed(cfg)
    surface_rng = utils.random_generator(seed, 'surface')
    bragg_positive_rng = utils.random_generator(seed, 'bragg_positive')
    bragg_negative_rng = utils.random_generator(seed, 'bragg_negative')
    info = drtls.PrInfo(cfg.sim.verbosity, "SAR raw")
    # RAW
    wh_tol = cfg.srg.wh_tol
    hmtf = HydrodynamicModulation.from_config(cfg.srg)
    use_hmtf = bool(hmtf.fields)
    scat_spec_enable = cfg.srg.scat_spec_enable
    scat_bragg_enable = cfg.srg.scat_bragg_enable
    scat_bragg_model = cfg.srg.scat_bragg_model
    scat_bragg_d = cfg.srg.scat_bragg_d
    scat_bragg_spec = cfg.srg.scat_bragg_spec
    scat_bragg_spread = cfg.srg.scat_bragg_spread
    use_lut = cfg.srg.use_lut
    simpar = {}
    # SAR
    inc_angle = np.deg2rad(cfg.mode.inc_angle)
    f0 = cfg.sar.f0
    k0 = 2.*np.pi*f0/const.c
    pol = cfg.mode.pol
    simpar['pol'] = pol
    simpar['f0'] = f0
    if pol == 'DP':
        do_hh = True
        do_vv = True
    elif pol == 'hh':
        do_hh = True
        do_vv = False
    else:
        do_hh = False
        do_vv = True

    prf = cfg.mode.prf
    simpar['prf'] = prf
    num_ch = int(cfg.sar.num_ch)
    #ant_L = cfg.sar.ant_L
    alt = cfg.orbit.Horb
    v_ground = cfg.sar.v_ground
    rg_bw = cfg.mode.rg_bw
    over_fs = cfg.mode.over_fs
    simpar['Fs'] = rg_bw * over_fs

    # OCEAN / OTHERS
    ocean_dt = cfg.ocean.dt
    if hasattr(cfg.sim, 'add_point_target'):
        add_point_target = cfg.sim.add_point_target
    else:
        add_point_target = False
    point_targets_follow_current = getattr(cfg.sim, 'point_targets_follow_current', False)

    n_sinc_samples = 8
    sinc_ovs = 20
    chan_sinc_vec = raw.calc_sinc_vec(n_sinc_samples, sinc_ovs, Fs=over_fs)
    # OCEAN SURFACE

    info.msg('Initializing ocean surface...', importance=2)

    surface = OceanSurface()

    # Setup compute values
    compute = ['D', 'Diff', 'Diff2'] if scat_spec_enable else ['D', 'Diff']

    if use_hmtf:
        compute.append('hMTF')
    field_names = ['Dx', 'Dy', 'Dz', 'Diffx', 'Diffy']
    if scat_spec_enable:
        field_names.extend(('Diffxx', 'Diffyy', 'Diffxy'))

    # Try to reuse initialized surface
    if reuse_ocean_file and os.path.exists(ocean_file):
        with closing(tpio.OceanStateFile(ocean_file, 'r')) as state:
            saved_extent = state.dataset.attrs.get('scene_azimuth_length_m')
            if ((period is None) != (saved_extent is None)
                    or (period is not None and (not np.isclose(cfg.ocean.Ly, saved_extent)
                                                or not np.isclose(period, state.get('Ly'))))):
                raise ValueError('Ocean state does not match the requested scene and Fourier period')
        try:
            surface.load(ocean_file, compute, hmtf=hmtf)
        except RuntimeError:
            pass

    if (not reuse_ocean_file) or (not surface.initialized):
        if hasattr(cfg.ocean, 'use_buoy_data'):
            if cfg.ocean.use_buoy_data:
                bdataf = cfg.ocean.buoy_data_file
                date = datetime.datetime(int(cfg.ocean.year),
                                         int(cfg.ocean.month),
                                         int(cfg.ocean.day),
                                         int(cfg.ocean.hour),
                                         int(cfg.ocean.minute), 0)
                date, bdata = tpio.load_buoydata(bdataf, date)
                # FIX-ME: direction needs to consider also azimuth of beam
                buoy_spec = tpio.BuoySpectra(bdata, heading=cfg.radar.heading, depth=cfg.ocean.depth)
                dirspectrum_func = buoy_spec.Sk2
                # Since the wind direction is included in the buoy data
                wind_dir = 0
            else:
                dirspectrum_func = None
                if cfg.ocean.swell_dir_enable:
                    dir_swell_spec = s_spec.ardhuin_swell_spec
                else:
                    dir_swell_spec = None

                wind_dir = np.deg2rad(cfg.ocean.wind_dir)
        else:
            if cfg.ocean.swell_dir_enable:
                dir_swell_spec = s_spec.ardhuin_swell_spec
            else:
                dir_swell_spec = None
            dirspectrum_func = None
            wind_dir = np.deg2rad(cfg.ocean.wind_dir)

        surface.init(cfg.ocean.Lx, cfg.ocean.Ly if period is None else period, cfg.ocean.dx,
                     cfg.ocean.dy, cfg.ocean.cutoff_wl,
                     cfg.ocean.spec_model, cfg.ocean.spread_model,
                     wind_dir,
                     cfg.ocean.wind_fetch, cfg.ocean.wind_U,
                     cfg.ocean.current_mag,
                     np.deg2rad(cfg.ocean.current_dir),
                     cfg.ocean.dir_swell_dir,
                     cfg.ocean.freq_r, cfg.ocean.sigf,
                     cfg.ocean.sigs, cfg.ocean.Hs,
                     cfg.ocean.swell_dir_enable,
                     cfg.ocean.swell_enable, cfg.ocean.swell_ampl,
                     np.deg2rad(cfg.ocean.swell_dir),
                     cfg.ocean.swell_wl,
                     compute, cfg.ocean.opt_res,
                     cfg.ocean.fft_max_prime,
                     choppy_enable=cfg.ocean.choppy_enable,
                     depth=cfg.ocean.depth,
                     dirspectrum_func=dirspectrum_func,
                     dir_swell_spec=dir_swell_spec,
                     workers=cfg.sim.nworkers,
                     rng=surface_rng, hmtf=hmtf)

        surface.save(ocean_file, scene_azimuth_length=cfg.ocean.Ly if period is not None else None)

        # Now we plot the directional spectrum
        # self.wave_dirspec[good_k] = dirspectrum_func(self.kx[good_k], self.ky[good_k])
        plt.figure()
        plt.imshow(np.fft.fftshift(surface.wave_dirspec),
                   extent=[surface.kx.min(), surface.kx.max(),
                           surface.ky.min(), surface.ky.max()],
                   origin='lower',
                   cmap='inferno_r')

        plt.grid(True)
        pltax = plt.gca()
        pltax.set_xlim((-0.1, 0.1))
        pltax.set_ylim((-0.1, 0.1))
        Narr_length = 0.08 # np.min([surface.kx.max(), surface.ky.max()])
        pltax.arrow(0, 0,
                    -Narr_length * np.sin(np.radians(cfg.sar.heading)),
                    Narr_length * np.cos(np.radians(cfg.sar.heading)),
                    fc="k", ec="k")
        plt.xlabel('$k_x$ [rad/m]')
        plt.ylabel('$k_y$ [rad/m]')
        plt.colorbar()
        #plt.show()
        # Create plots directory
        plot_path = os.path.dirname(output_file) + os.sep + 'raw_plots'
        if plot_save:
            os.makedirs(plot_path, exist_ok=True)
            plt.savefig(os.path.join(plot_path, 'input_dirspectrum.png'))

        plt.close()

    ocean_scene = SurfaceScene(surface, azimuth_length=cfg.ocean.Ly if period is not None else None)
    hmtf_slope = (bragg_action_slope(cfg, surface, k0, inc_angle)
                  if hmtf.model == 'orbital_straining' else 0.)
    if getattr(cfg.ocean, 'plot_diagnostics', False):
        plot_ocean_fields(surface, hmtf, hmtf_slope, scene=ocean_scene,
                          directory=os.path.join(os.path.dirname(output_file), 'ocean_plots'))

    geometry_surface = ocean_scene if period is not None else surface

    # CALCULATE PARAMETERS

    info.msg('Initializing simulation parameters...', importance=2)


    # SR/GR/INC Matrixes
    sr0 = geosar.inc_to_sr(inc_angle, alt)
    gr0 = geosar.inc_to_gr(inc_angle, alt)
    simpar['sr0'] = sr0
    simpar['gr0'] = gr0
    gr = surface.x + gr0
    sr, inc, la = geosar.gr_to_geo(gr, alt)
    # Slant range of first range gate
    # We have to correct one sample delay introduced in the range profile creator
    rg_sampling = rg_bw * over_fs
    simpar['rg_sampling'] = rg_sampling
    sr_near = sr[0] - wh_tol + const.c / 2 / (rg_sampling)
    simpar['sr_near'] = sr_near
    sr -= np.min(sr)

    # Let's try to safe some memory and some operations
    inc = inc.reshape(1, inc.size)
    sr = sr.reshape(1, sr.size)
    gr = gr.reshape(1, gr.size)
    sin_inc = np.sin(inc)
    cos_inc = np.cos(inc)

    # lambda, K, resolution, time, etc.
    l0 = const.c/f0
    sr_res = const.c/(2.*rg_bw)
    simpar['sr_res'] = sr_res
    simpar['l0'] = l0
    simpar['k0'] = k0
    ant_l_tx = antennas.tx.La
    simpar['ant_l_tx'] = ant_l_tx
    if getattr(cfg.mode, 'mode', 'stripmap').lower() == 'stripmap' and not hasattr(cfg.mode, 'aperture_time'):
        simpar['antenna_sine_span'] = antennas.stripmap_sine_span()

    # Complete receive antennas are translated independently of their elements.
    simpar['b_ati'], simpar['b_xti'] = b_ati, b_xti
    k0_b_ati, k0_b_xti = k0 * b_ati, k0 * b_xti

    derive_v_ground = v_ground == 'auto'
    if derive_v_ground:
        provisional_v_ground = geosar.orbit_to_vel(
            alt, ground=True, inc=inc_angle)
    else:
        provisional_v_ground = v_ground
    simpar['v_ground'] = provisional_v_ground
    provisional_t_span = nominal_raw_time_span(cfg, simpar, geometry_surface)
    if period is not None:
        provisional_t_span += ocean_scene.Ly / provisional_v_ground
    ghist = GeoHistory(
        cfg,
        #tilt=txcnf.tilt,
        #tilt_b=rxcnf.tilt,
        latitude=10,
        bistatic=bistatic,
        dau=dau,
        inc_range= np.degrees(np.array([inc_angle, inc_angle+np.radians(30)])) + np.array([-3, 3]),
        inc_swth=np.degrees(inc_angle)+ np.array([-1, 1]),
        #=verbosity,
        n_la_pts=800,
        #r_planet=r_planet,
        #gm_planet=gm_planet,
        aei=None,
        #ellipsoid=ellipsoid,
        #orb_type=orb_type,
        # The extra two seconds make this conservative with respect to the
        # provisional circular-orbit ground velocity.
        t_analysis=provisional_t_span + 2.0 + calc_analysis_time(
            cfg.orbit.Horb, inc_angle, cfg.sar.f0, cfg.mode.prf, n_amb=1)

    )
    # recompute sr using ghist
    sr = ghist.sr_spl(la, 0).flatten()
    simpar['sr0'] = sr[0]
    sr0 = simpar['sr0']
    sr_near = sr[0] - wh_tol + const.c / 2 / (rg_sampling)
    simpar['sr_near'] = sr_near
    sr = sr - np.min(sr)
    sr = sr.reshape(1, sr.size)
    if derive_v_ground:
        v_ground = geosar.geohistory_ground_velocity(
            ghist, la[la.size // 2])
        info.msg(
            "GeoHistory ground velocity: %.3f m/s "
            "(provisional value: %.3f m/s)"
            % (v_ground, provisional_v_ground),
            importance=2)
    else:
        v_ground = provisional_v_ground
    simpar['v_ground'] = v_ground
    parameter_builder = factorize_raw_params if factorization is None else factorization.parameters
    simpar = parameter_builder(cfg, simpar, geometry_surface, info)
    az_span = bragg_azimuth_span(simpar, ocean_scene.y)

    # Number of RG samples
    max_sr = np.max(sr) + wh_tol + (np.max(ocean_scene.y) + (simpar["t_span"]/2.)*v_ground)**2./(2.*sr0)
    min_sr = np.min(sr) - wh_tol
    rg_samp_orig = int(np.ceil(((max_sr - min_sr)/sr_res)*over_fs))
    rg_samp = int(drtls.optimize_fftsize(rg_samp_orig))

    full_az_steps = simpar['az_steps'] * simpar['n_pulses_b']
    NRCS_avg_vv = np.zeros(simpar["az_steps"], dtype=float)
    NRCS_avg_hh = np.zeros(simpar["az_steps"], dtype=float)
    sr_pt_history = np.zeros(simpar["az_steps"], dtype=float)
    pt_x, pt_y = point_target_indices(cfg, ocean_scene.x, ocean_scene.y)
    sr_pt_x, sr_pt_y = pt_x[1], pt_y[1]
    point_targets = tuple((target_y, target_x)
                          for target_y in pt_y for target_x in pt_x)
    sr_pt_block = sr_pt_y//simpar['block_Ny']


    ## RCS MODELS
    if scat_spec_enable:
        rcs_spec = rcs.RCSKodis(inc, k0, surface.dx, surface.dy)
    # Bragg
    if scat_bragg_enable:
        tau_c = closure.grid_coherence(cfg.ocean.wind_U,surface.dx, f0)
        info.msg("Surface grid coherence time: %f s" % (tau_c))
        scatterer_shape = (ocean_scene.Ny, ocean_scene.Nx) if period is None else (0,)
        shared_scatterers_p = closure.randomscat_ts(
            tau_c, scatterer_shape, 1/simpar["t_step"],
            rng=bragg_positive_rng)
        shared_scatterers_m = closure.randomscat_ts(
            tau_c, scatterer_shape, 1/simpar["t_step"],
            rng=bragg_negative_rng)
        if period is not None:
            bragg_row_seed_p = int(bragg_positive_rng.integers(2**63))
            bragg_row_seed_m = int(bragg_negative_rng.integers(2**63))
        # NOTE: This ignores slope, may be changed
        k_b = 2.*k0*sin_inc
        c_b = sin_inc*np.sqrt(const.g/k_b + 0.072e-3*k_b)

        if scat_bragg_model == 'romeiser97':
            current_dir = np.deg2rad(cfg.ocean.current_dir)
            current_vec = (cfg.ocean.current_mag *
                           np.array([np.cos(current_dir),
                                     np.sin(current_dir)]))
            U_dir = np.deg2rad(cfg.ocean.wind_dir)
            U_vec = (cfg.ocean.wind_U *
                     np.array([np.cos(U_dir), np.sin(U_dir)]))
            U_eff_vec = U_vec - current_vec

            rcs_bragg = rcs.RCSRomeiser97(k0, inc, pol,
                                          surface.dx, surface.dy,
                                          linalg.norm(U_eff_vec),
                                          np.arctan2(U_eff_vec[1],
                                                     U_eff_vec[0]),
                                          surface.wind_fetch,
                                          scat_bragg_spec, scat_bragg_spread,
                                          scat_bragg_d,
                                          rmss_x=surface.rmss_x,
                                          rmss_y=surface.rmss_y,
                                          az_span=az_span,
                                          use_lut=use_lut,
                                          unresolved_tilt=getattr(cfg.srg, 'bragg_unresolved_tilt', False),
                                          surface_cutoff_wl=cfg.ocean.cutoff_wl)
        else:
            raise NotImplementedError('RCS model %s for Bragg scattering not implemented' % scat_bragg_model)

    surface_area = ocean_scene.dx * ocean_scene.dy * ocean_scene.Nx * ocean_scene.Ny
    block_rows = simpar['block_Ny']
    nrcs = {name: avg for name, avg, enabled in (('hh', NRCS_avg_hh, do_hh),
                                               ('vv', NRCS_avg_vv, do_vv)) if enabled}

    def reference_history(region, track_steps=iter):
        """Keep full-rate range references only for this region's blocks."""
        centres = ocean_scene.y[region.start + block_rows//2:region.stop:block_rows]
        history = np.empty((full_az_steps, centres.size))
        for step in track_steps(range(full_az_steps)):
            t_now = step * simpar['t_step'] / simpar['n_pulses_b']
            az_now = simpar['az0'] + t_now * v_ground
            t_az = -(centres - az_now) / v_ground
            offsets = ghist.sr_spl(la[0], t_az[::-1]).ravel()[::-1] - sr0
            sin_az = ghist.t2u_spl(la[la.size//2], t_az[::-1]).ravel()[::-1]
            history[step] = offsets + factorization_current_range(
                cfg, simpar, geometry_surface, t_now, sin_inc[0, 0], sin_az)
        return history

    def compute_profiles(region, report_pulse=None):
        """Build coarse profiles and scattering caches for one global row region."""
        ny = region.stop - region.start
        nblocks = ny // block_rows
        y = ocean_scene.y[region]
        profiles = {name: np.zeros((num_ch, simpar['az_steps'], nblocks, rg_samp),
                                   dtype=np.complex64) for name in nrcs}
        coarse_reference = np.empty((simpar['az_steps'], nblocks))
        specular_power = np.empty((ny, surface.Nx)) if scat_spec_enable else None
        rcs_cache = {}
        last_rcs_time = -1.
        if scat_bragg_enable:
            rndscat_p = (shared_scatterers_p if period is None else
                         shared_scatterers_p.for_rows(region, surface.Nx, bragg_row_seed_p))
            rndscat_m = (shared_scatterers_m if period is None else
                         shared_scatterers_m.for_rows(region, surface.Nx, bragg_row_seed_m))
        steps = range(simpar['az_steps'])
        if report_pulse is None:
            info.msg('Computing profiles for rows %d:%d' % (region.start, region.stop))
            steps = tqdm(steps)
        for az_step in steps:
            t_now = az_step * simpar['t_step']
            az_now = simpar['az0'] + t_now * v_ground
            scene_time = factorization_scene_time(cfg, simpar, t_now)
            az = (y - az_now).reshape((ny, 1))
            t_az = -az / simpar['v_ground']
            sin_az_all = np.flip(
                ghist.t2u_spl(la[la.size // 2], np.flip(t_az.flatten())), axis=1).T
            az_proj_angle = np.arcsin(az / simpar['gr0'])

            update_rcs = scat_bragg_enable and (
                last_rcs_time < 0 or (not cfg.ocean.frozen_ocean
                                     and (t_now - last_rcs_time) > ocean_dt))
            completed = 0
            pulse_work = nblocks * (int(update_rcs) + num_ch*len(profiles))
            if update_rcs:
                if report_pulse is not None:
                    report_pulse(az_step, completed, pulse_work, f'Bragg · blocks 0/{nblocks}')
                # The surface provider evaluates the Fourier period once per
                # scene time. Cache RCS on the physical rows of this region.
                rcs_fields = ('Diffx', 'Diffy', *hmtf.fields)
                for first in range(0, nblocks, blocks_per_chunk):
                    stop = min(first + blocks_per_chunk, nblocks)
                    rows = slice(first * block_rows, stop * block_rows)
                    ocean = ocean_scene.region(
                        slice(region.start + rows.start, region.start + rows.stop),
                        scene_time, rcs_fields)
                    powers = rcs_bragg.rcs(az_proj_angle[rows], ocean.Diffx, ocean.Diffy)
                    powers = dict(zip(('hh', 'vv'), powers)) if pol == 'DP' else {next(iter(profiles)): powers}
                    if use_hmtf:
                        gain = bragg_power_gain(hmtf.modulation(ocean, az_proj_angle[rows], hmtf_slope))
                    for name, power in powers.items():
                        if use_hmtf:
                            power *= gain
                        if name not in rcs_cache:
                            # Preserve the reference reduction order for the LUT
                            # and direct models, which have different layouts.
                            shape = (2, ny, surface.Nx)
                            order = np.argsort(power.strides)[::-1]
                            storage = np.empty(tuple(shape[i] for i in order), dtype=power.dtype)
                            rcs_cache[name] = storage.transpose(np.argsort(order))
                        rcs_cache[name][:, rows, :] = power
                    if report_pulse is not None:
                        completed += stop - first
                        report_pulse(az_step, completed, pulse_work, f'Bragg · blocks {stop}/{nblocks}')
                last_rcs_time = t_now
            bragg_nrcs = ({name: np.sum(rcs_cache[name]) / surface_area for name in profiles}
                          if scat_bragg_enable else {})

            if report_pulse is not None:
                report_pulse(az_step, completed, pulse_work, f'range profiles · blocks 0/{nblocks}')
            for first in range(0, nblocks, blocks_per_chunk):
                stop = min(first + blocks_per_chunk, nblocks)
                row_start, row_stop = first * block_rows, stop * block_rows
                rows = slice(row_start, row_stop)
                global_rows = slice(region.start + row_start, region.start + row_stop)
                ocean = ocean_scene.region(global_rows, scene_time, field_names)
                nrows = row_stop - row_start
                sin_az = sin_az_all[rows]
                # Absolute satellite ranges remain float64 until the global
                # origin has been subtracted and the complex phase formed.
                sr_history = np.flip(
                    ghist.sr_spl(la, np.flip(t_az[rows].flatten())), axis=1).T
                sr_history -= simpar['sr0']
                sr_surface = (sr_history - cos_inc * ocean.Dz
                              + ocean.Dx * sin_inc + ocean.Dy * sin_az)
                local_centres = np.arange(block_rows // 2, nrows, block_rows)
                reference = sr_history[local_centres, 0] + factorization_current_range(
                    cfg, simpar, geometry_surface, t_now, sin_inc[0, 0], sin_az[local_centres, 0])
                coarse_reference[az_step, first:stop] = reference
                sr_surface = (sr_surface.reshape(stop-first, block_rows, surface.Nx)
                              - reference[:, None, None]).reshape(nrows, surface.Nx)
                fields = {name: np.zeros((nrows, surface.Nx), dtype=complex) for name in profiles}
                if global_rows.start <= sr_pt_y < global_rows.stop:
                    sr_pt_history[az_step] = (sr_history[sr_pt_y-global_rows.start, sr_pt_x]
                                              - reference[sr_pt_block-global_rows.start//block_rows])
                    if point_targets_follow_current:
                        sr_pt_history[az_step] += t_now * (
                            surface.current[0] * sin_inc[0, sr_pt_x]
                            + surface.current[1] * sin_az[sr_pt_y-global_rows.start, 0])
                if add_point_target:
                    for target_y, target_x in point_targets:
                        if global_rows.start <= target_y < global_rows.stop:
                            local_y = target_y - global_rows.start
                            target_block = target_y // block_rows
                            sr_target = sr_history[local_y, target_x] - reference[target_block-global_rows.start//block_rows]
                            if point_targets_follow_current:
                                sr_target += t_now * (
                                    surface.current[0] * sin_inc[0, target_x]
                                    + surface.current[1] * sin_az[local_y, 0])
                            pt_scat = 100. * np.exp(-1j * 2. * k0 * sr_target)
                            for scene in fields.values():
                                scene[local_y, target_x] = pt_scat
                            sr_surface[local_y, target_x] = sr_target
                if scat_spec_enable:
                    Esn_sp = rcs.specular_field(
                        rcs_spec, az_proj_angle[rows], sr_surface, inc, ocean.Dz,
                        ocean.Diffx, ocean.Diffy, ocean.Diffxx,
                        ocean.Diffyy, ocean.Diffxy)
                    specular_power[rows] = np.abs(Esn_sp)**2
                    for scene in fields.values():
                        scene += Esn_sp
                if scat_bragg_enable:
                    surf_phase = -(2 * k0) * sr_surface
                    if cfg.ocean.frozen_ocean:
                        cap_phase = 0.0
                    else:
                        cap_phase = (2 * k0) * simpar['t_step'] * c_b * (az_step + 1)
                        cap_phase += (2*k0)*c_b*simpar.get('scene_time_offset', 0.)
                    phase_bragg = np.empty((2, nrows, surface.Nx))
                    phase_bragg[0] = surf_phase - cap_phase
                    phase_bragg[1] = surf_phase + cap_phase
                    bragg_scats = np.empty((2, nrows, surface.Nx), dtype=complex)
                    scatter_time = simpar.get('frozen_scene_time', 0.) if cfg.ocean.frozen_ocean else scene_time
                    rndscat_m.scats(scatter_time, index=(rows, slice(None)), out=bragg_scats[0])
                    rndscat_p.scats(scatter_time, index=(rows, slice(None)), out=bragg_scats[1])
                    for name, scene in fields.items():
                        RCS_power = rcs_cache[name][:, rows, :]
                        scene += ne.evaluate('sum(sqrt(RCS_power) * exp(1j*phase_bragg) * bragg_scats, axis=0)')

                wave_dinc = ((ocean.Dz * sin_inc + ocean.Dx * sin_inc) / simpar['sr0']
                             if has_cross_track_baseline else None)
                tot_dinc = ((inc - inc_angle) + wave_dinc if has_cross_track_baseline else None)
                beam_pattern = antennas.field(sin_az)
                for scene in fields.values():
                    scene *= beam_pattern
                # Same complex128 per-row scatterer accumulation, then the
                # same block_Ny-row NumPy sum and complex64 storage as sar_raw.
                row_profiles = np.zeros((nrows, rg_samp), dtype=complex)
                for ch in np.arange(num_ch, dtype=int):
                    if k0_b_xti[ch] == 0:
                        chan_phase = (1. if k0_b_ati[ch] == 0
                                      else np.exp(-1j * k0_b_ati[ch] * sin_az))
                    else:
                        chan_phase_arg = (k0_b_xti[ch] * tot_dinc if k0_b_ati[ch] == 0
                                          else k0_b_ati[ch] * sin_az + k0_b_xti[ch] * tot_dinc)
                        chan_phase = ne.evaluate('cos(chan_phase_arg) - 1j * sin(chan_phase_arg)')
                    for name, scene in fields.items():
                        scene_bp = scene * chan_phase
                        row_profiles[:] = 0
                        # Possible future OPTION: prepare range-bin indices
                        # once per chunk and reuse across channels/pols. The
                        # phase-only baseline model shares their range geometry.
                        # Leave chan_profile_numba entirely unchanged for this
                        # equivalence/overhead test, including its repeated work.
                        raw.chan_profile_numba(sr_surface, scene_bp, sr_res/over_fs,
                                               min_sr, chan_sinc_vec, n_sinc_samples,
                                               sinc_ovs, row_profiles, rg_only=True)
                        profiles[name][ch, az_step, first:stop] = np.sum(
                            row_profiles.reshape(stop-first, block_rows, rg_samp), axis=1)
                        if report_pulse is not None:
                            completed += stop - first
                            report_pulse(az_step, completed, pulse_work,
                                         f'{name.upper()} ch {ch+1}/{num_ch} · blocks {stop}/{nblocks}')

            # Use the same specular-then-Bragg additions as the reference.
            # HH and VV receive identical specular field AND power, while
            # their Bragg terms keep their original polarization dependence.
            if scat_spec_enable:
                spec_nrcs = np.sum(specular_power) / surface_area
                for name in profiles:
                    nrcs[name][az_step] += spec_nrcs
            for name, value in bragg_nrcs.items():
                nrcs[name][az_step] += value

        return profiles.get('hh'), profiles.get('vv'), coarse_reference

    if factorization is not None:
        region = slice(0, ocean_scene.Ny)
        full_reference = reference_history(region)
        sr_pt_reference = full_reference[:, sr_pt_block].copy()
        proc_raw_hh, proc_raw_vv, coarse_reference = compute_profiles(region)
        proc_raw_hh, proc_raw_vv = factorization.aggregate(
            proc_raw_hh, proc_raw_vv, coarse_reference, full_reference,
            simpar, surface, cfg, info, workers=cfg.sim.nworkers)
        del full_reference, coarse_reference
    else:
        if period is None:
            output = None
            regions = (slice(0, ocean_scene.Ny),)
        else:
            raw_shape = (num_ch, simpar['output_az_steps'], rg_samp)
            output = tuple(np.zeros(raw_shape, dtype=np.complex64) if enabled else None
                           for enabled in (do_hh, do_vv))
            regions = tuple(ocean_scene.factorization_regions(block_rows))
        # Three passes over the global rows. The percentage measures work
        # completed, and each pass reports the smaller operations it finishes.
        with tqdm(total=3*ocean_scene.Ny, desc='SAR raw echoes', dynamic_ncols=True,
                  miniters=0, mininterval=.5,
                  bar_format='{desc}: {percentage:6.2f}%|{bar}| [{elapsed}{postfix}]') as progress:
            for index, region in enumerate(regions, 1):
                region_rows = region.stop - region.start
                region_label = f'region {index}/{len(regions)}'
                coarse_steps = simpar['az_steps']

                def start_pass(label):
                    progress.set_postfix_str(f'{region_label} · {label}')

                def report(phase, fraction, detail):
                    progress.set_postfix_str(f'{region_label} · {detail}', refresh=False)
                    target = 3*region.start + (phase + fraction)*region_rows
                    progress.update(target - progress.n)

                def track_references(steps):
                    total = len(steps)
                    for count, step in enumerate(steps, 1):
                        yield step
                        report(0, count/total, f'range references {count}/{total}')

                def report_pulse(step, done, total, label):
                    report(1, (step + done/total)/coarse_steps,
                           f'coarse pulse {step+1}/{coarse_steps} · {label}')

                def report_block(block, nblocks, step, steps, label):
                    report(2, (block + step/steps)/nblocks,
                           f'reconstruct and add · block {block+1}/{nblocks} · {label}')

                start_pass('range references')
                full_reference = reference_history(region, track_references)
                if region.start <= sr_pt_y < region.stop:
                    sr_pt_reference = full_reference[:, sr_pt_block - region.start//block_rows].copy()
                start_pass('coarse profiles · setup')
                hh, vv, coarse_reference = compute_profiles(region, report_pulse)
                regional_params = (simpar if period is None else
                                   dict(simpar, nblocks=region_rows//block_rows))
                start_pass('reconstruct and add · setup')
                proc_raw_hh, proc_raw_vv = aggregate_factorized_raw(
                    hh, vv, coarse_reference, full_reference, regional_params,
                    geometry_surface, cfg, info, workers=cfg.sim.nworkers, out=output,
                    report_block=report_block)
                del hh, vv, coarse_reference, full_reference
    sr_pt_history = drtls.quadresample(
        sr_pt_history,
        np.arange(simpar["az_steps"]*simpar["n_pulses_b"])/simpar["n_pulses_b"],
        extrapolate=True)
    sr_pt_history = sr_pt_history + sr_pt_reference
    crop_start = simpar["az_crop_start"]
    crop_stop = crop_start + simpar["output_az_steps"]
    sr_pt_history = sr_pt_history[crop_start:crop_stop]
    info.msg('Processing and saving results...')

    if do_hh:
        proc_raw_hh = proc_raw_hh[:, :, :rg_samp_orig]
    if do_vv:
        proc_raw_vv = proc_raw_vv[:, :, :rg_samp_orig]

    # Store the amplitude calibration without applying it to ideal samples.
    # The system-errors stage currently calibrates before adding NESZ noise,
    # keeping that unit conversion beside the receiver model for future changes.
    az_axis = np.linspace(-simpar["t_span"]/2*v_ground,
                          simpar["t_span"]/2*v_ground, 8193)

    # Use the same GeoHistory direction cosine and complex field as acquisition.
    cal_times = -az_axis/v_ground
    cal_sine = np.flip(ghist.t2u_spl(la[la.size//2], np.flip(cal_times)), axis=1).flatten()
    pattern = antennas.field(cal_sine)
    illuminated_area = trapezoid(np.abs(pattern)**2., az_axis)*sr_res/np.sin(inc_angle)
    if not np.isfinite(illuminated_area) or illuminated_area <= 0:
        raise ValueError("Antenna has no finite illuminated calibration area")
    cal_factor = 1./np.sqrt(illuminated_area)

    # Keep one accumulator per polarization through writing, including DP.
    raw_fields = [field for field in (proc_raw_hh, proc_raw_vv) if field is not None]
    raw_shape = (len(raw_fields),) + raw_fields[0].shape
    NRCS_avg = np.stack(tuple(nrcs.values()))
    NRCS_avg = drtls.linresample(
        NRCS_avg,
        np.arange(full_az_steps) / simpar["n_pulses_b"],
        axis=1,
        extrapolate=True)
    crop_start = simpar["az_crop_start"]
    crop_stop = crop_start + simpar["output_az_steps"]
    NRCS_avg = NRCS_avg[:, crop_start:crop_stop]

    if do_vv and plot_save:
        figure, axes = plt.subplots()
        axes.imshow(np.abs(proc_raw_vv[0]), origin='lower', cmap='inferno_r')
        plot_path = os.path.join(os.path.dirname(output_file), 'raw_plots')
        os.makedirs(plot_path, exist_ok=True)
        figure.savefig(os.path.join(plot_path, 'raw_vv.png'))
        plt.close(figure)

    raw_file = tpio.RawFile(output_file, 'w', raw_shape)
    antennas.save(raw_file.__file__)
    raw_file.__file__.point_targets_follow_current = int(point_targets_follow_current)
    raw_file.__file__.point_target_current_vector_m_s = np.asarray(surface.current, dtype=float)
    raw_file.__file__.point_target_elapsed_start_s = float(simpar['az_crop_start']/prf)
    raw_file.__file__.raw_generator_variant = ('factorized-azimuth-chunks-v1' if period is None
                                               else 'factorized-periodic-scene-v1')
    if period is not None:
        raw_file.__file__.scene_azimuth_period_m = float(ocean_scene.dy * ocean_scene.period_rows)
        raw_file.__file__.scene_azimuth_period_rows = ocean_scene.period_rows
        raw_file.__file__.scene_azimuth_region_max_rows = (
            ocean_scene.period_rows // block_rows * block_rows)
    raw_file.__file__.factorization_blocks_per_chunk = int(blocks_per_chunk)
    raw_file.__file__.raw_data_state = 'ideal'
    raw_file.__file__.calibration_applied = 0
    raw_file.__file__.factorization_profile_dtype = 'complex64'
    raw_file.__file__.factorization_current_reference = int(getattr(cfg.srg, 'factorize_current', True))
    raw_file.__file__.factorization_current_vector_m_s = np.asarray(surface.current, dtype=float)
    raw_file.__file__.factorization_coarse_sampling_hz = float(1/simpar['t_step'])
    if 'scansar_guard_coarse_samples' in simpar:
        raw_file.__file__.factorization_scansar_guard_coarse_samples = int(
            simpar['scansar_guard_coarse_samples'])
        raw_file.__file__.factorization_coarse_sample_count = int(simpar['az_steps'])
        full_count = simpar['az_steps'] * simpar['n_pulses_b']
        raw_file.__file__.factorization_azimuth_padding_full_prf_samples = np.array([
            simpar['az_crop_start'],
            full_count - simpar['az_crop_start'] - simpar['output_az_steps'],
        ], dtype=np.int64)
    raw_file.__file__.factorization_current_clock = ('fixed ocean snapshot' if cfg.ocean.frozen_ocean
                                                    else 'elapsed generator time plus scene_time_offset')
    raw_file.__file__.factorization_current_scene_time_offset_s = float(simpar.get('scene_time_offset', 0.))
    raw_file.__file__.factorization_current_frozen_scene_time_s = float(simpar.get('frozen_scene_time', 0.))
    raw_file.__file__.createVariable('cal_factor', 'f8')
    raw_file.__file__['cal_factor'].long_name = 'Amplitude scale from simulator field units to calibrated raw data'
    raw_file.set('cal_factor', cal_factor)
    raw_file.set('inc_angle', np.rad2deg(inc_angle))
    raw_file.set('f0', f0)
    raw_file.set('num_ch', num_ch)
    raw_file.set('ant_L', ant_l_tx)
    raw_file.__file__.setncatts(hmtf.metadata(hmtf_slope))
    if scat_bragg_enable:
        raw_file.__file__.bragg_short_wave_spectrum = rcs_bragg.sw_spec_func
        raw_file.__file__.bragg_short_wave_spreading = rcs_bragg.sw_dir_func
        raw_file.__file__.setncatts(rcs_bragg.tilt_metadata())
    metadata.write_sampling(raw_file.__file__, prf, prf)
    labels = ['hh', 'vv'] if str(pol).lower() == 'dp' else [str(pol).lower()]
    metadata.write_geometry(raw_file.__file__, cfg, labels, surface=geometry_surface)
    raw_file.set('v_ground', v_ground)
    raw_file.set('az0', simpar['output_az0'])
    raw_file.set('orbit_alt', alt)
    raw_file.set('sr0', sr_near)
    raw_file.set('rg_sampling', rg_bw*over_fs)
    raw_file.set('rg_bw', rg_bw)
    if sr_pt_history.shape[0] != raw_shape[2]:
        raise ValueError('sr_pt azimuth samples do not match raw az_dim')
    raw_file.set('sr_pt', sr_pt_history)
    real = raw_file.__file__['raw_data_r']
    imag = raw_file.__file__['raw_data_i']
    for pol_index, field in enumerate(raw_fields):
        for first in range(0, raw_shape[2], 128):
            rows = slice(first, first + 128)
            real[pol_index, :, rows, :] = field[:, rows, :].real
            imag[pol_index, :, rows, :] = field[:, rows, :].imag
    info.msg(NRCS_avg.shape)
    info.msg(raw_shape)
    raw_file.set('NRCS_avg', NRCS_avg)
    raw_file.set('b_ati', b_ati)
    raw_file.set('b_xti', b_xti)
    raw_file.close()

    print(time.strftime("Finished [%Y-%m-%d %H:%M:%S]", time.localtime()))


def main(argv=None):
    """Generate one factorized raw product from CLI paths; return None.

    argv is an optional list of command-line strings. Positional arguments
    supply configuration, fresh raw output and ocean initial-condition paths;
    --blocks-per-chunk controls work grouping, not physical factorization.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('output')
    parser.add_argument('ocean')
    parser.add_argument('--reuse-ocean', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--blocks-per-chunk', type=int, default=16)
    args = parser.parse_args(argv)
    sar_raw_factorized_chunked(args.config, args.output, args.ocean,
                              args.reuse_ocean, blocks_per_chunk=args.blocks_per_chunk,
                              overwrite=args.overwrite)


if __name__ == '__main__':
    main()
