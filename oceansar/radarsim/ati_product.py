"""Write full-resolution ATI maps and legacy statistics with bounded working arrays."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from netCDF4 import Dataset

from oceansar.radarsim.ati_pairs import ati_map_attributes, ati_pair_maps


MAP_ROWS = 128
PAIR_MAPS = ('phase', 'dc', 'radial_velocity', 'coherence')
ESTIMATES = ('dc', 'radial_velocity')


class Moments:
    """Combine population moments from disjoint blocks."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = 0.

    def add(self, values):
        if not values.size:
            return
        count = values.size
        mean = float(np.mean(values, dtype=np.float64))
        delta = mean - self.mean
        total = self.count + count
        self.m2 += (count * np.var(values, dtype=np.float64)
                    + delta**2 * self.count * count / total)
        self.mean += delta * count / total
        self.count = total

    def result(self):
        if not self.count:
            return np.nan, np.nan
        return self.mean, np.sqrt(self.m2 / self.count)


def map_rows(size, step=MAP_ROWS):
    for start in range(0, size, step):
        yield slice(start, min(start + step, size))


def real_values(variable, key):
    """Match the numerical representation used by the array-based ATI estimator."""
    return np.ma.asarray(variable[key], dtype=variable.dtype).filled(np.nan)


def _define_maps(output, layout):
    pair_coordinates = ' '.join(name for name, coord in layout.coords.items()
                                if coord.dims == ('pair',) and name != 'pair')
    grid = ('polarization', 'azimuth', 'range')

    def create(name, dims, dtype='f8'):
        chunks = None
        if dims[-2:] == grid[-2:]:
            chunks = (1,) * (len(dims)-2) + (min(MAP_ROWS, layout.sizes['azimuth']),
                                            min(2048, layout.sizes['range']))
        variable = output.createVariable(name, dtype, dims, chunksizes=chunks, fill_value=False)
        if chunks is not None:
            variable.set_var_chunk_cache(4 * 2**20, 521, .75)
        variable.setncatts(ati_map_attributes(name))
        if dims[0] == 'pair':
            variable.coordinates = pair_coordinates
        return variable

    for name in PAIR_MAPS:
        create('pair_' + name, ('pair',) + grid)
        if name != 'coherence':
            create(name, grid)
    for name in ('phase', *ESTIMATES):
        for stat in ('mean', 'std'):
            create(f'pair_{name}_{stat}', ('pair', 'polarization'))
    for name in ESTIMATES:
        for stat in ('mean', 'std'):
            create(f'{name}_{stat}', ('polarization',))
    if 'lag' in layout.coords:
        for name in ESTIMATES:
            create('lag_' + name, ('lag',) + grid)
            for stat in ('mean', 'std'):
                create(f'lag_{name}_{stat}', ('lag', 'polarization'))
        create('lag_valid_pair_count', ('lag',) + grid, 'i8')
        create('lag_pair_count', ('lag',), 'i8')
    create('intensity', ('channel',) + grid).setncatts(
        {'units': 'm2/m2', 'long_name': 'Multilooked channel intensity'})


def _write_lags(output, layout):
    for lag_index, lag in enumerate(layout.lag.values):
        pairs = np.flatnonzero(layout.antenna_lag.values == lag)
        output['lag_pair_count'][lag_index] = len(pairs)
        for pol in range(layout.sizes['polarization']):
            for name in ESTIMATES:
                moments = Moments()
                for rows in map_rows(layout.sizes['azimuth']):
                    planes = output['pair_' + name][pairs, pol, rows, :]
                    count = np.count_nonzero(~np.isnan(planes), axis=0)
                    mean = np.full(count.shape, np.nan)
                    np.divide(np.nansum(planes, axis=0), count, out=mean, where=count > 0)
                    key = (lag_index, pol, rows, slice(None))
                    output['lag_' + name][key] = mean
                    if name == 'dc':
                        output['lag_valid_pair_count'][key] = count
                    moments.add(mean[~np.isnan(mean)])
                mean, std = moments.result()
                output[f'lag_{name}_mean'][lag_index, pol] = mean
                output[f'lag_{name}_std'][lag_index, pol] = std


def write_ati_product(path, layout, indices, source, interior):
    """Read one interferogram plane at a time and publish the completed NetCDF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        layout.to_netcdf(pending, engine='netcdf4')
        with Dataset(pending, 'a') as output:
            output.set_auto_mask(False)
            _define_maps(output, layout)
            for pair, (time_separation, selected) in enumerate(
                    zip(layout.time_separation_s.values, indices)):
                for pol, index in enumerate(selected):
                    key = (int(index), *interior)
                    coherence = real_values(source['ml_coherence'], key)
                    coherence = coherence * np.exp(1j * real_values(source['ml_phase'], key))
                    maps = ati_pair_maps(coherence, time_separation, layout.attrs['input_f0'])
                    for name, plane in zip(PAIR_MAPS, maps):
                        output['pair_' + name][pair, pol] = plane
                        if pair == 0 and name != 'coherence':
                            output[name][pol] = plane
                        if name != 'coherence':
                            for stat, value in (('mean', np.nanmean(plane)),
                                                ('std', np.nanstd(plane))):
                                output[f'pair_{name}_{stat}'][pair, pol] = value
                                if pair == 0 and name in ESTIMATES:
                                    output[f'{name}_{stat}'][pol] = value
                    del coherence, maps, plane

            if 'lag' in layout.coords:
                _write_lags(output, layout)
            for channel in range(layout.sizes['channel']):
                for pol in range(layout.sizes['polarization']):
                    for rows in map_rows(layout.sizes['azimuth']):
                        origin = interior[0].start
                        source_rows = slice(origin + rows.start, origin + rows.stop)
                        output['intensity'][channel, pol, rows, :] = real_values(
                            source['ml_intensity'], (channel, pol, source_rows, interior[1]))

        os.replace(pending, path)


def write_ati_archive(path, statistics, result_file, map_names):
    """Preserve the NPZ map keys without loading those maps into memory."""
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        with Dataset(result_file) as dataset, ZipFile(pending, 'w', allowZip64=True) as archive:
            dataset.set_auto_mask(False)
            for name, value in statistics.items():
                with archive.open(name + '.npy', 'w') as member:
                    np.save(member, np.asarray(value))
            for name, variable in map_names.items():
                values = dataset[variable]
                with archive.open(name + '.npy', 'w', force_zip64=True) as member:
                    np.lib.format.write_array_header_2_0(member, {
                        'descr': np.lib.format.dtype_to_descr(values.dtype),
                        'fortran_order': False, 'shape': values.shape,
                    })
                    for index in np.ndindex(values.shape[:-2]):
                        for rows in map_rows(values.shape[-2]):
                            member.write(np.ascontiguousarray(values[index + (rows, slice(None))]))
        os.replace(pending, path)
