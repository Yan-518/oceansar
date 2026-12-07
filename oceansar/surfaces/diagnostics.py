"""Surface previews in the azimuth and ground-range coordinates of radar maps."""

import numpy as np


def surface_plot_grid(surface, scene, shape, image_extent, domain, max_samples=900):
    """Choose display samples on a uniform grid and clip to the image if requested."""
    if domain not in ('image', 'scene'):
        raise ValueError("plot_surface_domain must be 'image' or 'scene'")

    ny, nx = shape
    if scene is None:
        y = np.linspace(-surface.Ly/2, surface.Ly/2, ny)
        x = np.linspace(0, surface.Lx, nx)
    else:
        y = scene.y
        x = scene.x + scene.Lx/2

    az_span = surface.Ly if scene is None else scene.Ly
    extent = (0., float(surface.Lx), -float(az_span)/2, float(az_span)/2)
    if domain == 'image':
        extent = (max(extent[0], image_extent[0]), min(extent[1], image_extent[1]),
                  max(extent[2], image_extent[2]), min(extent[3], image_extent[3]))
        if extent[0] >= extent[1] or extent[2] >= extent[3]:
            return None, None, extent

    def indices(axis, lower, upper):
        # Include the source cells containing both display edges.
        start = max(0, axis.searchsorted(lower, side='right') - 1)
        stop = min(axis.size, axis.searchsorted(upper, side='left') + 1)
        count = stop - start
        return np.linspace(start, stop - 1, min(count, max_samples), dtype=int)

    return indices(y, *extent[2:]), indices(x, *extent[:2]), extent


def surface_preview(surface, scene, field, image_extent, domain, max_samples=900):
    """Sample a single surface field without expanding the whole periodic scene."""
    shape = getattr(surface, field).shape if scene is None else (scene.Ny, scene.Nx)
    rows, columns, extent = surface_plot_grid(surface, scene, shape, image_extent, domain, max_samples)
    if rows is None:
        return None, extent
    if scene is None:
        return getattr(surface, field)[np.ix_(rows, columns)], extent

    preview = np.empty((rows.size, columns.size), dtype=np.float32)
    for index, row in enumerate(rows):
        values = getattr(scene.region(slice(row, row+1), 0., (field,)), field)
        preview[index] = values[0, columns]
    return preview, extent


def plot_surface_height(surface, scene, image_extent, domain):
    """Return a display-resolution height figure, or None for an empty overlap."""
    from matplotlib import pyplot as plt

    height, extent = surface_preview(surface, scene, 'Dz', image_extent, domain)
    if height is None:
        print('Surface and image footprints do not overlap. Skipping the surface plot.')
        return None
    figure, axis = plt.subplots()
    image = axis.imshow(height, cmap='ocean', extent=extent, origin='lower')
    axis.set(title='Surface Height', xlabel='Ground range [m]', ylabel='Azimuth [m]')
    figure.colorbar(image, ax=axis, label='[m]')
    return figure
