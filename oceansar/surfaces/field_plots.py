"""Optional map and transect diagnostics for the generated ocean."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from oceansar.surfaces.diagnostics import surface_plot_grid


def plot_ocean_fields(surface, hmtf, action_slope=0., *, scene=None, azimuth=0.,
                      time=0., directory=None, max_samples=600):
    """Plot height, both slopes and unfloored Bragg modulation for a nominal look.

    Azimuth is the look direction in degrees measured from +x towards +y.
    Returns the two Matplotlib figures. When a directory is supplied, both
    figures are saved there and closed.
    """
    from matplotlib import pyplot as plt

    fields = ('Dz', 'Diffx', 'Diffy', *hmtf.fields)
    shape = (surface.Ny, surface.Nx) if scene is None else (scene.Ny, scene.Nx)
    rows, columns, extent = surface_plot_grid(surface, scene, shape, None, 'scene', max_samples)
    if scene is None:
        surface.t = time
        maps = [getattr(surface, field)[np.ix_(rows, columns)] for field in fields[:3]]
        if hmtf.fields:
            # Sample only the displayed pixels before combining the tensor.
            sample = SimpleNamespace(**{
                field: getattr(surface, field)[np.ix_(rows, columns)] for field in hmtf.fields})
            maps.append(hmtf.modulation(sample, np.deg2rad(azimuth), action_slope))
        else:
            maps.append(np.zeros_like(maps[0]))
    else:
        maps = np.zeros((4, rows.size, columns.size), dtype=np.float32)
        for index, row in enumerate(rows):
            values = scene.region(slice(row, row + 1), time, fields)
            for i, field in enumerate(fields[:3]):
                maps[i, index] = getattr(values, field)[0, columns]
            if hmtf.fields:
                projected = hmtf.modulation(values, np.deg2rad(azimuth), action_slope)
                maps[3, index] = projected[0, columns]

    names = ('Surface height', 'Range slope', 'Azimuth slope', 'Bragg power modulation')
    units = ('m', 'm/m', 'm/m', 'fractional power')
    x = np.asarray(surface.x)[columns] + surface.Lx/2
    y = np.asarray(surface.y if scene is None else scene.y)[rows]
    ix, iy = len(x)//2, len(y)//2
    map_figure, axes = plt.subplots(2, 2, layout='constrained', figsize=(10, 7))
    cut_figure, cuts = plt.subplots(4, 2, layout='constrained', figsize=(10, 9), sharex='col')
    for axis, (along_range, along_azimuth), values, title, unit in zip(
            axes.flat, cuts, maps, names, units):
        limit = float(np.max(np.abs(values))) or 1.
        image = axis.imshow(values, origin='lower', extent=extent, cmap='RdBu_r',
                            vmin=-limit, vmax=limit, interpolation='nearest')
        axis.axhline(y[iy], color='0.25', alpha=.45, linewidth=.7)
        axis.axvline(x[ix], color='0.25', alpha=.45, linewidth=.7)
        axis.set(title=title, xlabel='Ground range [m]', ylabel='Azimuth [m]')
        map_figure.colorbar(image, ax=axis, label=unit)
        along_range.plot(x, values[iy])
        along_azimuth.plot(y, values[:, ix])
        along_range.set_ylabel(f'{title}\n[{unit}]')
        for cut in (along_range, along_azimuth):
            cut.axhline(0., color='0.6', linewidth=.7)
    cuts[0, 0].set_title(f'Range cut at azimuth {y[iy]:.1f} m')
    cuts[0, 1].set_title(f'Azimuth cut at range {x[ix]:.1f} m')
    cuts[-1, 0].set_xlabel('Ground range [m]')
    cuts[-1, 1].set_xlabel('Azimuth [m]')
    heading = f'Ocean at {time:g} s · {hmtf.model.replace("_", " ")} · look {azimuth:g}°'
    map_figure.suptitle(heading)
    cut_figure.suptitle(heading)
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for figure, name in ((map_figure, 'ocean_fields.png'), (cut_figure, 'ocean_transects.png')):
            try:
                figure.savefig(directory / name, dpi=150)
            finally:
                plt.close(figure)
    return map_figure, cut_figure
