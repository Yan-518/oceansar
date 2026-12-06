"""Serve surface fields on a global grid using one resident Fourier period."""

from types import SimpleNamespace

import numpy as np

from oceansar.surfaces.hydrodynamic import TENSOR_FIELDS


def periodic_azimuth_length(ocean):
    """Return the configured Fourier period in metres, or None for a dense ocean."""
    length = getattr(ocean, 'periodic_azimuth_length', None)
    if length is None or (isinstance(length, str) and length.lower() == 'none'):
        return None
    if (isinstance(length, (bool, np.bool_))
            or not isinstance(length, (int, float, np.integer, np.floating))
            or not np.isfinite(length) or not 2 * ocean.dy <= length <= ocean.Ly):
        raise ValueError('ocean.periodic_azimuth_length must be between two azimuth '
                         'sample spacings and ocean.Ly, in metres, or None')
    return float(length)


def azimuth_cell_centres(count, spacing):
    """Centred grid with one sample per cell and no duplicated periodic endpoint."""
    return (np.arange(count, dtype=np.float64) + .5 - count / 2.) * spacing


class SurfaceScene:
    """Provide named fields for a contiguous slice of global rows at a given time.

    Regions cover the full range axis. A request returns a snapshot that is
    valid until the next time is evaluated. Fields should be treated as read
    only. Consumers need no knowledge of the underlying Fourier grid or how
    a future provider assembles a region from neighboring sea states.
    """

    def __init__(self, surface, *, azimuth_length=None):
        self._surface = surface
        self._time = None
        self.requested_azimuth_length = azimuth_length
        self.x, self.Nx, self.Lx, self.dx = surface.x, surface.Nx, surface.Lx, surface.dx
        self.dy = surface.dy if azimuth_length is None else float(surface.dy)
        self.current = surface.current
        self.azimuth_cell_centres = azimuth_length is not None
        self.period_rows = surface.Ny
        if self.azimuth_cell_centres:
            self.Ny = max(surface.Ny, int(np.rint(azimuth_length / self.dy)))
            self.Ly = self.Ny * self.dy
            self.y = azimuth_cell_centres(self.Ny, self.dy)
        else:
            self.Ny, self.Ly, self.y = surface.Ny, surface.Ly, surface.y

    @classmethod
    def from_saved_surface(cls, surface):
        return cls(surface, azimuth_length=getattr(surface, 'scene_azimuth_length', None))

    def regions(self, rows_per_region=None):
        """Yield disjoint global row slices, including a possibly shorter last one."""
        size = self.period_rows if rows_per_region is None else rows_per_region
        for start in range(0, self.Ny, size):
            yield slice(start, min(start + size, self.Ny))

    def factorization_regions(self, block_rows):
        """Group complete physical factorization blocks within a period's budget."""
        rows_per_region = (self.period_rows // block_rows) * block_rows
        return self.regions(rows_per_region)

    def region(self, rows, time, fields):
        """Read the fields at an absolute scene time and on global row coordinates."""
        first, stop, step = rows.indices(self.Ny)
        if step != 1:
            raise ValueError('Surface regions require contiguous, increasing rows')
        if time != self._time:
            self._surface.evolve(time, include_monochromatic_swell=not self.azimuth_cell_centres)
            self._time = time
        indices = slice(first, stop)
        if self.azimuth_cell_centres and stop > first:
            mapped_start = first % self.period_rows
            mapped_stop = mapped_start + stop - first
            indices = (slice(mapped_start, mapped_stop) if mapped_stop <= self.period_rows
                       else np.arange(first, stop) % self.period_rows)
        result = {field: getattr(self._surface, field)[indices] for field in fields}
        if self.azimuth_cell_centres and self._surface.swell_enable:
            self._add_swell(result, self.y[rows], time)
        return SimpleNamespace(**result)

    def radial_velocity_moments(self, time, incidence):
        """Return mean and standard deviation of radial truth over the scene."""
        total, squares = 0., 0.
        sin_inc, cos_inc = np.sin(incidence), np.cos(incidence)
        for rows in self.regions():
            fields = self.region(rows, time, ('Vx', 'Vz'))
            radial = np.asarray(fields.Vx, dtype=np.float64) * sin_inc
            radial -= fields.Vz * cos_inc
            total += radial.sum()
            squares += np.vdot(radial, radial).real
        count = self.Nx * self.Ny
        mean = total / count
        return mean, np.sqrt(max(0., squares / count - mean**2))

    def _add_swell(self, fields, y, time):
        # The analytic monochromatic swell generally does not repeat on the
        # Fourier period. Evaluate it at the global coordinates instead.
        surface = self._surface
        kx, ky, k = surface.swell_kx, surface.swell_ky, surface.swell_k
        omega = surface.swell_omega
        phase = surface.swell_ampl * np.exp(1j * (
            kx * self.x.astype(np.float64) + ky * y[:, None]
            + surface.swell_ph0 - omega * time))
        factors = dict(Dx=1j*kx/k, Dy=1j*ky/k, Dz=1., Diffx=1j*kx, Diffy=1j*ky,
                       Diffxx=-kx*kx, Diffyy=-ky*ky, Diffxy=-kx*ky,
                       Vx=omega*kx/k, Vy=omega*ky/k, Vz=-1j*omega,
                       Ax=-1j*omega**2*kx/k, Ay=-1j*omega**2*ky/k, Az=-omega**2)
        if fields.keys() & set(TENSOR_FIELDS):
            factors.update(surface.hmtf_swell_transfers())
        for name in fields.keys() & factors.keys():
            value = fields[name]
            fields[name] = value + np.real(factors[name] * phase).astype(value.dtype)
