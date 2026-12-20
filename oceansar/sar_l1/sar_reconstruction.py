import json
import numpy as np
from drama import utils as drtls
from oceansar import ocs_io as tpio
from scipy.signal import resample_poly
from oceansar import constants as const
from oceansar.ocs_io import product_metadata as metadata
from oceansar.utils import geometry as geo
from oceansar.sar_l1.sar_processor import make_geohistory, mean_orbital_velocity


def _normalize_channel_groups(channel_groups, channel_count):
    if channel_groups is None:
        groups = [list(range(min(5, channel_count)))]
    else:
        if isinstance(channel_groups, (str, bytes)):
            raise ValueError('channel_groups must be a sequence of channel groups')
        try:
            groups = list(channel_groups)
        except TypeError as exc:
            raise ValueError(
                'channel_groups must be a sequence of channel groups'
            ) from exc
        if not groups:
            raise ValueError('At least one channel group is required')

    normalized = []
    for group_index, group in enumerate(groups):
        if isinstance(group, (str, bytes)):
            raise ValueError(
                f'Channel group {group_index} must be a sequence of indices')
        try:
            indices = list(group)
        except TypeError as exc:
            raise ValueError(
                f'Channel group {group_index} must be a sequence of indices'
            ) from exc
        if not indices:
            raise ValueError(f'Channel group {group_index} cannot be empty')
        if any(isinstance(index, (bool, np.bool_))
               or not isinstance(index, (int, np.integer))
               for index in indices):
            raise ValueError(
                f'Channel group {group_index} indices must be integers')
        indices = [int(index) for index in indices]
        if len(set(indices)) != len(indices):
            raise ValueError(
                f'Channel group {group_index} contains duplicate indices')
        if any(index < 0 or index >= channel_count for index in indices):
            raise ValueError(
                f'Channel group {group_index} indices must be in '
                f'[0, {channel_count - 1}]')
        normalized.append(indices)
    return normalized


def _normalize_group_values(value, group_count, name, defaults=None):
    if value is None:
        if defaults is None:
            raise ValueError(f'{name} must be provided')
        values = list(defaults)
    elif isinstance(value, (int, np.integer)) and not isinstance(
            value, (bool, np.bool_)):
        values = [int(value)] * group_count
    else:
        if isinstance(value, (str, bytes)):
            raise ValueError(f'{name} must be an integer or one integer per group')
        try:
            values = list(value)
        except TypeError as exc:
            raise ValueError(
                f'{name} must be an integer or one integer per group'
            ) from exc
    if len(values) != group_count:
        raise ValueError(
            f'{name} must contain one value per channel group '
            f'(expected {group_count}, got {len(values)})')
    normalized = []
    for item in values:
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(f'{name} values must be positive integers')
        if isinstance(item, (int, np.integer)):
            integer = int(item)
        elif (isinstance(item, (float, np.floating))
              and np.isfinite(item) and item.is_integer()):
            integer = int(item)
        else:
            raise ValueError(f'{name} values must be positive integers')
        if integer < 1:
            raise ValueError(f'{name} values must be positive integers')
        normalized.append(integer)
    return normalized


def _validate_group_ambiguities(groups, ambiguity_counts):
    for group_index, (group, count) in enumerate(
            zip(groups, ambiguity_counts)):
        if len(group) < count:
            raise ValueError(
                f'Channel group {group_index} has {len(group)} channels; '
                f'K={count} requires at least {count}')


def _common_sample_rate_factors(ambiguity_counts, upsample_factors,
                                downsample_factors):
    factors = np.asarray([
        count * upsample / downsample
        for count, upsample, downsample in zip(
            ambiguity_counts, upsample_factors, downsample_factors)
    ])
    if not np.allclose(factors, factors[0], rtol=1e-12, atol=0):
        raise ValueError(
            'All reconstructed groups must share an output sample rate; '
            'choose compatible upsample_factor and downsample_factor values')
    return factors


def _group_reference_baseline(baselines):
    if len(baselines) == 5:
        return 0.0
    return float(np.mean(baselines))


def _baseline_transfer_matrix(baselines, f_matrix, wavelength, sr0,
                              v_orbit, reference_baseline):
    baseline_phase = (
        baselines[None, :, None] ** 2 / (2 * wavelength * sr0)
        + baselines[None, :, None] * f_matrix[:, None, :] / v_orbit
    )
    reference_phase = (
        reference_baseline**2 / (2 * wavelength * sr0)
        + reference_baseline * f_matrix / v_orbit
    )
    return np.exp(-1j * np.pi * (
        baseline_phase - reference_phase[:, None, :]
    ))


def _reconstruct_group(raw_data, baselines, reference_baseline, K, prf,
                       wavelength, sr0, v_orbit, upsample_factor,
                       downsample_factor):
    n_channels, n_azimuth, n_range = raw_data.shape
    baselines = np.asarray(baselines, dtype=float)
    if baselines.shape != (n_channels,) or K > n_channels:
        raise ValueError('Group baselines and channel data do not match K')
    doppler = np.fft.fftshift(
        np.fft.fftfreq(n_azimuth, d=1.0 / prf))
    k_start = np.ceil(-K / 2 - doppler / prf).astype(int)
    aliases = k_start[:, None] + np.arange(K)[None, :]
    f_matrix = doppler[:, None] + aliases * prf
    transfer = _baseline_transfer_matrix(
        baselines, f_matrix, wavelength, sr0, v_orbit, reference_baseline)
    if K == n_channels:
        inverse = K * np.linalg.inv(transfer)
    else:
        inverse = K * np.linalg.pinv(transfer)
    raw_spectrum = np.fft.fftshift(
        np.fft.fft(raw_data, axis=1), axes=1)
    reconstructed_spectrum = np.einsum(
        'car,abc->bar', raw_spectrum, inverse)

    n_output = K * n_azimuth
    frequency_step = prf / n_azimuth
    output_frequencies = np.fft.fftshift(
        np.fft.fftfreq(n_output, d=1.0 / (K * prf)))
    output_indices = np.rint(
        (f_matrix - output_frequencies[0]) / frequency_step
    ).astype(int)
    if (np.any(output_indices < 0) or np.any(output_indices >= n_output)
            or np.unique(output_indices).size != n_output):
        raise ValueError(
            'Reconstructed frequencies do not map one-to-one to the output grid')

    full_spectrum = np.zeros((n_output, n_range), dtype=complex)
    for azimuth_index in range(n_azimuth):
        for alias_index in range(K):
            output_index = output_indices[azimuth_index, alias_index]
            full_spectrum[output_index] = reconstructed_spectrum[
                alias_index, azimuth_index]
    upsampled = np.fft.ifft(
        np.fft.ifftshift(full_spectrum, axes=0), axis=0)
    if upsample_factor > 1 or downsample_factor > 1:
        result = resample_poly(
            upsampled, up=upsample_factor, down=downsample_factor, axis=0)
    else:
        result = upsampled
    return result


def raw_reconstr(cfg, raw_output_file, reconstr_output_file, K,
                 upsample_factor=1, downsample_factor=None,
                 channel_groups=None):
    # Load config and raw data
    """Reconstruct an azimuth-oversampled raw signal from along-track channels.

    Parameters
    ----------
    cfg : object
        Configuration object containing SAR processing parameters.
    raw_output_file : str or path-like
        RawFile with complex samples ordered (polarization, channel, azimuth,
        range), along-track baselines in metres and radar/geometry metadata.
        Only the first polarization is used.
    reconstr_output_file : str or path-like
        Destination RawFile with complex sample shape
        (1, number_of_groups, output_azimuth_samples, range_samples). The
        original acquisition PRF and reconstructed azimuth sampling rate are
        both recorded in the product metadata.
    K : int or sequence of int
        Number of ambiguities to reconstruct. A scalar applies to all groups;
        a sequence supplies one value per group. Each multi-channel group must
        contain at least its corresponding K input channels. Single-channel
        groups bypass reconstruction and use an effective K of 1; their
        configured K value is ignored.
    channel_groups : sequence of sequences of int, optional
        Each multi-channel group is reconstructed independently into one
        output channel; single-channel groups are passed through. Groups may
        use different K values, but must share the same output sampling grid.
        If ``downsample_factor`` is omitted, each group is decimated by its
        effective K (one for a single-channel group). Reconstructed groups of
        exactly five channels use a zero-baseline phase reference; other
        reconstructed groups use their mean baseline. Single-channel groups
        are not phase-referenced. Output ``b_ati`` stores the mean physical
        baseline of each group.
        A single group is valid;
        for example, ``channel_groups=[[0, 1]]`` reconstructs one output.
        Defaults to the first five available channels as one group.
    upsample_factor : int or sequence of int, optional
        Integer resampling factor applied to each reconstructed or
        pass-through group. A scalar applies to all groups; a sequence
        supplies one value per group. Defaults to 1.
    downsample_factor : int or sequence of int, optional
        Integer decimation factor applied to each group's output. A scalar
        applies to all groups; a sequence supplies one value per group.
        Defaults to each group's effective K (one for a single-channel group).
        The output sampling rate is
        ``effective_K * upsample_factor / downsample_factor * input_PRF``
        for each group; all groups must have the same output rate.

    Returns
    -------
    None
        Write reconstructed samples and copied geometry metadata to disk.

    Notes
    -----
    Apply the desired system errors before reconstruction. This function
    neither calibrates samples nor adds receiver noise.
    """
    raw_file = tpio.RawFile(raw_output_file, 'r')
    raw_data = raw_file.get('raw_data*')  # Shape: [num_bursts, num_ch, az_size, rg_size]
    sr0 = raw_file.get('sr0')
    az0 = raw_file.get('az0')
    inc_angle = raw_file.get('inc_angle')
    b_ati = raw_file.get('b_ati')
    ant_L = raw_file.get('ant_L')

    print(f"Raw data shape: {raw_data.shape}")

    # Extract parameters
    # Load the processed data
    f0 = raw_file.get('f0')
    # REVIEW (Yan Yuan): distinguish acquisition PRF from actual input sampling.
    # Resampled products can have az_sampling != prf. Use sample_rate throughout
    # FFT/alias grids, df and output time grids; retain acquisition_prf in headers.
    # acquisition_prf = metadata.scalar(raw_file.__file__, 'prf', positive=True)
    # sample_rate = metadata.azimuth_sampling(raw_file.__file__)
    prf = raw_file.get('prf')
    rg_bw = raw_file.get('rg_bw')
    rg_sampling = raw_file.get('rg_sampling')
    v_ground = raw_file.get('v_ground')
    alt = raw_file.get('orbit_alt')

    inc_angle_rad = np.asarray(np.deg2rad(inc_angle)).item()
    ghist = make_geohistory(cfg, inc_angle_rad)
    v_orbit = mean_orbital_velocity(ghist)

    l0 = const.c / f0

    print(f"v_orbit: {v_orbit}, prf: {prf}")

    if raw_data.ndim != 4:
        raise ValueError(
            "Expected raw data with shape "
            "(polarization, channel, azimuth, range); "
            f"got {raw_data.shape}")
    raw_channel_count = raw_data.shape[1]
    b_ati = np.asarray(b_ati, dtype=float)
    if b_ati.shape != (raw_channel_count,) or not np.isfinite(b_ati).all():
        raise ValueError("Raw b_ati must have one finite value per channel")
    groups = _normalize_channel_groups(channel_groups, raw_channel_count)
    configured_ambiguity_counts = _normalize_group_values(
        K, len(groups), 'K')
    ambiguity_counts = [
        count if len(group) > 1 else 1
        for group, count in zip(groups, configured_ambiguity_counts)
    ]
    _validate_group_ambiguities(groups, ambiguity_counts)
    for group_index, (group, configured_count) in enumerate(
            zip(groups, configured_ambiguity_counts)):
        if len(group) == 1:
            print(
                f"Channel group {group_index} has one channel; passing it "
                f"through without ambiguity reconstruction "
                f"(configured K={configured_count} is ignored).")
    N_az = raw_data.shape[2]
    N_rg = raw_data.shape[3]
    upsample_factors = _normalize_group_values(
        upsample_factor, len(groups), 'upsample_factor')
    downsample_factors = _normalize_group_values(
        downsample_factor, len(groups), 'downsample_factor',
        defaults=ambiguity_counts)
    sample_rate_factors = _common_sample_rate_factors(
        ambiguity_counts, upsample_factors, downsample_factors)
    reconstructions = []
    reference_baselines = []
    phase_reference_baselines = []
    for group, count, upsample, downsample in zip(
            groups, ambiguity_counts, upsample_factors, downsample_factors):
        group_baselines = b_ati[group]
        if len(group) == 1:
            group_data = raw_data[0, group[0], :, :]
            if upsample != 1 or downsample != 1:
                group_data = resample_poly(
                    group_data, up=upsample, down=downsample, axis=0)
            reconstructions.append(group_data)
            phase_reference_baselines.append(None)
        else:
            reference_baseline = _group_reference_baseline(group_baselines)
            reconstructions.append(_reconstruct_group(
                raw_data[0, group, :, :], group_baselines, reference_baseline,
                count, prf, l0, sr0, v_orbit, upsample, downsample))
            phase_reference_baselines.append(reference_baseline)
        reference_baselines.append(float(np.mean(group_baselines)))
    output_sizes = {reconstruction.shape[0]
                    for reconstruction in reconstructions}
    if len(output_sizes) != 1:
        raise ValueError(
            'Reconstructed groups have different azimuth sample counts')
    reconstr_data = np.stack(reconstructions, axis=0)[None, :, :, :]
    output_az = (
        np.arange(reconstr_data.shape[2]) * downsample_factors[0]
        / (ambiguity_counts[0] * upsample_factors[0])
    )
    print('Reconstruction completed!')
    # Map output samples back onto the original azimuth sample grid.
    sr_pt = np.ma.asarray(raw_file.get('sr_pt'))
    if (sr_pt.shape != (N_az,) or np.ma.is_masked(sr_pt)
            or not np.isfinite(sr_pt).all()):
        raise ValueError('Raw sr_pt must contain one finite value per azimuth sample')

    nrcs_avg = np.ma.asarray(raw_file.get('NRCS_avg'))
    if (nrcs_avg.shape != (raw_data.shape[0], N_az)
            or np.ma.is_masked(nrcs_avg)
            or not np.isfinite(nrcs_avg).all()):
        raise ValueError('Raw NRCS_avg must match the polarization and azimuth dimensions')

    source_labels = json.loads(
        getattr(raw_file.__file__, 'polarizations', '[]'))
    if source_labels:
        if len(source_labels) != raw_data.shape[0]:
            raise ValueError('Raw polarization labels do not match the polarization dimension')
        output_labels = [source_labels[0]]
    else:
        output_labels = ['pol0']

    # Preserve annotations that sar_focus uses to restore acquisition context.
    copied_attributes = {
        name: raw_file.__file__.getncattr(name)
        for name in (
            'antenna_configuration', 'antenna_pattern_scope',
            'processing_geometry', 'acquisition_mode',
            'burst_image_length_m', 'point_targets_follow_current',
            'point_target_current_vector_m_s', 'point_target_elapsed_start_s',
            'factorization_azimuth_padding_full_prf_samples')
        if name in raw_file.__file__.ncattrs()
    }
    raw_file.close()

    # Write the standard four-dimensional raw schema expected by sar_focus.
    # REVIEW (Yan Yuan): mode='w' overwrites an existing destination. Suggested
    # preflight before opening input/output (requires `from pathlib import Path`):
    # if Path(reconstr_output_file).exists():
    #     raise FileExistsError(reconstr_output_file)
    # Also use try/finally for this dataset, as suggested for the input above.
    reconstr_file = tpio.RawFile(reconstr_output_file, 'w', reconstr_data.shape)
    reconstr_file.set('inc_angle', inc_angle)
    reconstr_file.set('f0', f0)
    reconstr_file.set('num_ch', reconstr_data.shape[1])
    reconstr_file.set('ant_L', ant_L)
    output_sample_rate = sample_rate_factors[0] * prf
    metadata.write_sampling(
        reconstr_file.__file__, output_sample_rate, prf)
    sr_pt_output = drtls.quadresample(
        sr_pt, output_az, extrapolate=True)
    if sr_pt_output.shape != (reconstr_data.shape[2],):
        raise ValueError(
            'Resampled sr_pt does not match reconstructed azimuth samples')
    reconstr_file.set('sr_pt', sr_pt_output)
    # Reconstruction writes only the first polarization.
    nrcs_avg_output = drtls.linresample(
        nrcs_avg[:1], output_az, axis=1, extrapolate=True)
    if nrcs_avg_output.shape != (1, reconstr_data.shape[2],):
        raise ValueError(
            'Resampled NRCS_avg does not match reconstructed azimuth samples')
    reconstr_file.set(
        'NRCS_avg', nrcs_avg_output)
    reconstr_file.set('v_ground', v_ground)
    reconstr_file.set('az0', az0)
    reconstr_file.set('orbit_alt', alt)
    reconstr_file.set('sr0', sr0)
    reconstr_file.set('rg_sampling', rg_sampling)
    reconstr_file.set('rg_bw', rg_bw)
    reconstr_file.set('b_ati', np.asarray(reference_baselines, dtype=float))
    reconstr_file.set('b_xti', np.zeros(len(groups)))
    reconstr_file.set('raw_data*', reconstr_data)

    ids_ch = np.asarray(
        [channel_id for group in groups for channel_id in group],
        dtype=np.int32)
    reconstr_file.__file__.createDimension('ids_ch_dim', ids_ch.size)
    ids_ch_var = reconstr_file.__file__.createVariable(
        'ids_ch', 'i4', ('ids_ch_dim',))
    ids_ch_var.units = '[]'
    ids_ch_var[:] = ids_ch
    reconstr_file.__file__.reconstruction_channel_groups = json.dumps(groups)
    reconstr_file.__file__.reconstruction_ambiguity_counts = json.dumps(
        ambiguity_counts)
    reconstr_file.__file__.reconstruction_upsample_factors = json.dumps(
        upsample_factors)
    reconstr_file.__file__.reconstruction_downsample_factors = json.dumps(
        downsample_factors)
    reconstr_file.__file__.reconstruction_phase_reference_baselines = json.dumps(
        phase_reference_baselines)
    reconstr_file.__file__.reconstruction_reference = (
        'Single-channel groups are passed through without phase re-referencing. '
        'Reconstructed groups of exactly five channels use a zero-baseline '
        'phase reference; other reconstructed groups use their '
        'arithmetic-mean baseline. b_ati always stores the arithmetic-mean '
        'physical baseline of each selected input group.')
    reconstr_file.__file__.polarizations = json.dumps(output_labels)
    for name, value in copied_attributes.items():
        reconstr_file.__file__.setncattr(name, value)
    reconstr_file.close()
