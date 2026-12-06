
import numpy as np
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d
from scipy.special import roots_hermitenorm

from oceansar import spec
from oceansar import spread
from oceansar.spec.kudry_stereoid import KUDRY_STEREOID, kudry_bragg_spectrum
from oceansar.nrcs.unresolved_tilt import (
    RIM_TILT_CUTOFF_RATIO, projected_slope_rms, unresolved_slope_covariance,
)

from oceansar import constants as const
import numexpr as ne
from numba import njit


_TILT_NODES, _TILT_WEIGHTS = roots_hermitenorm(21)
_TILT_WEIGHTS /= np.sqrt(2*np.pi)


class RCSRomeiser97():
    """ Bragg scattering model (R. Romeiser '97)

        This function returns RCS using the model described in the paper titled:
        "An improved composite surface model for the radar backscattering cross
        section of the ocean surface", R. Romeiser and W. Alpers (1997)

        :param k0: Radar wave number
        :param inc_angle: Nominal incidence angle
        :param pol: Polarization ('vv', 'hh')
        :param dx: Surface facets X size
        :param dy: Surface facets Y size
        :param wind_U: Wind speed (U_10)
        :param wind_dir: Wind blowing direction (rad)
        :param wind_fetch: Wind fetch
        :param sw_spec_func: Omnidirectional spectrum function
        :param sw_spread_func: Spreading function
        :param d: Existing dimensionless Bragg/specular filter threshold
        :param numba: use to fly with numba defaults to True
        :param rmss_x: RMS slope in x direction
        :param rmss_y: RMS slope in y direction
        :params az_span: range of a azimuth angles (ground projected) for LUT
        :param use_lut: Precompute a lookup table to accelerate evaluation
        :param unresolved_tilt: Average Bragg power over unresolved along-look slopes
        :param surface_cutoff_wl: Optional wavelength cutoff of the resolved surface

    """

    def __init__(self, k0, inc_angle, pol, dx, dy,
                 wind_U, wind_dir, wind_fetch,
                 sw_spec_func, sw_spread_func, d, numba=True,
                 rmss_x=0.1, rmss_y=0.1, az_span=np.radians(1), use_lut=True, *,
                 unresolved_tilt=False, surface_cutoff_wl=None):

        # Save parameters
        self.wind_U = wind_U
        self.wind_dir = wind_dir
        self.wind_fetch = wind_fetch
        self.dx = dx
        self.dy = dy
        self.pol = pol
        self.k0 = k0
        self.inc_angle = inc_angle
        self.d = d
        self.sw_spec_func = sw_spec_func
        self.sw_dir_func = 'native' if sw_spec_func == KUDRY_STEREOID else sw_spread_func

        self._kudry = (kudry_bragg_spectrum(float(wind_U), float(wind_fetch))
                       if sw_spec_func == KUDRY_STEREOID else None)
        if self._kudry is None:
            k = np.arange(1, 2*k0, 0.1)
            spectrum = self.interpolator = spec.models[sw_spec_func](k, wind_U, wind_fetch)
            self.spec_interpolator = interpolate.interp1d(k, spectrum, bounds_error=False, fill_value=1)
        self.numba = numba

        if (self.sw_dir_func == 'none') and (self.sw_spec_func == 'elfouhaily'):
            raise Exception('Elfouhaily spectrum requires a direction function')
        self.unresolved_tilt = bool(unresolved_tilt)
        self.tilt_cutoff_wavenumber = RIM_TILT_CUTOFF_RATIO*k0
        self._tilt_covariance = None
        if self.unresolved_tilt:
            covariance = unresolved_slope_covariance(
                self._tilt_spectrum, dx, dy, self.tilt_cutoff_wavenumber, surface_cutoff_wl)
            if np.any(covariance):
                self._tilt_covariance = covariance

        self.use_lut = False
        if use_lut:
            lut_slope_step = 0.0025 # hard coded for now
            lut_Nsigma = 5
            if self._tilt_covariance is not None:
                # Bound the rotated resolved slopes over the LUT azimuth span.
                azimuth = az_span/2 + np.radians(.05)
                original_x, original_y = rmss_x, rmss_y
                rmss_x = original_x + min(1., abs(azimuth))*original_y
                rmss_y = original_y + min(1., abs(azimuth))*original_x
            lut_N_Diffx =  int(np.max([rmss_x,0.01]) * lut_Nsigma*2 / lut_slope_step)
            lut_N_Diffy =  int(np.max([rmss_y,0.01]) * lut_Nsigma*2 / lut_slope_step)
            self.lut_Diffx = (-lut_Nsigma * np.max([rmss_x,0.01]) + np.arange(lut_N_Diffx) * lut_slope_step)[np.newaxis,np.newaxis,:]
            self.lut_Diffy = (-lut_Nsigma * np.max([rmss_y,0.01]) + np.arange(lut_N_Diffy) * lut_slope_step)[np.newaxis,:, np.newaxis]
            # Now get range of values of az_angle
            lut_az_step = np.radians(0.05)
            self.lut_az = (-az_span/2 + np.arange(-1,int(az_span/lut_az_step)+2) * lut_az_step)[:,np.newaxis,np.newaxis]
            print("LUT size per incidence plane: %i "% (int(az_span/lut_az_step) * lut_N_Diffx * lut_N_Diffy))

            # Build the LUT at the near- and far-range incidence angles. RCS
            # values at intermediate ranges are linearly interpolated in
            # rcs_lut(). For a scalar incidence angle only one plane is needed.
            inc_tmp = self.inc_angle
            self.lut_inc_min = float(np.min(inc_tmp))
            self.lut_inc_max = float(np.max(inc_tmp))
            if self.lut_inc_max > self.lut_inc_min:
                self.lut_inc_weight = np.clip(
                    (inc_tmp - self.lut_inc_min) /
                    (self.lut_inc_max - self.lut_inc_min), 0., 1.)
            else:
                self.lut_inc_weight = 0.

            self.inc_angle = np.float64(self.lut_inc_min)
            self.lut_rcs_min = self._build_lut(lut_slope_step)
            if self.lut_inc_max > self.lut_inc_min:
                self.inc_angle = np.float64(self.lut_inc_max)
                self.lut_rcs_max = self._build_lut(lut_slope_step)
            else:
                self.lut_rcs_max = self.lut_rcs_min
            self.inc_angle = inc_tmp
            print("RCS LUT computed")
            self.use_lut = True

    def _tilt_spectrum(self, wavenumber, azimuth):
        relative_azimuth = (azimuth - self.wind_dir + np.pi) % (2*np.pi) - np.pi
        if self._kudry is not None:
            return self._kudry.directional(wavenumber, relative_azimuth)
        radial = spec.models[self.sw_spec_func](wavenumber, self.wind_U, self.wind_fetch)
        angular = spread.models[self.sw_dir_func](
            wavenumber, relative_azimuth, self.wind_U, self.wind_fetch)
        return radial*angular/wavenumber

    def tilt_metadata(self):
        """Store the configured tilt model and its scene-coordinate covariance."""
        metadata = {'bragg_unresolved_tilt': int(self.unresolved_tilt)}
        if self.unresolved_tilt:
            covariance = np.zeros((2, 2)) if self._tilt_covariance is None else self._tilt_covariance
            metadata.update(bragg_tilt_cutoff_rad_m=float(self.tilt_cutoff_wavenumber),
                            bragg_unresolved_mss_x=float(covariance[0, 0]),
                            bragg_unresolved_mss_y=float(covariance[1, 1]),
                            bragg_unresolved_slope_cov_xy=float(covariance[0, 1]))
        return metadata

    def _build_lut(self, step):
        if self._tilt_covariance is None:
            az, diffx, diffy = np.broadcast_arrays(self.lut_az, self.lut_Diffx, self.lut_Diffy)
            return self.rcs_numba(az, diffx, diffy)

        azimuths = self.lut_az[:, 0, 0]
        parallel = self.lut_Diffx[0]
        transverse = self.lut_Diffy[0]
        nx, ny = parallel.size, transverse.size
        tables = tuple(np.empty((2, azimuths.size, ny, nx)) for _ in range(2 if self.pol == 'DP' else 1))
        # Work one azimuth at a time. Extra parallel slopes supply the
        # Gaussian tails at the edge of the range of resolved slopes.
        for index, az in enumerate(azimuths):
            for table, field in zip(tables, self._tilt_lut_plane(az, parallel[0], transverse[:, 0], step)):
                table[:, index] = field
        return tables if self.pol == 'DP' else tables[0]

    def _tilt_lut_plane(self, azimuth, parallel, transverse, step):
        cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
        sigma_cells = projected_slope_rms(self._tilt_covariance, azimuth)/step
        pad = int(np.ceil(5*sigma_cells))
        nx = parallel.size
        p = parallel[0] + np.arange(-pad, nx + pad)[None, :]*step
        t = transverse[:, None]
        fields = self.rcs_numba(azimuth, cos_az*p - sin_az*t, sin_az*p + cos_az*t)
        fields = fields if self.pol == 'DP' else (fields,)
        if pad:
            return tuple(gaussian_filter1d(field, sigma_cells, axis=-1, truncate=5.)[..., pad:pad+nx]
                         for field in fields)
        return fields

    def rcs_fixed_look(self, azimuth, diffx, diffy, rmss_x, rmss_y):
        """Use one tilt LUT plane at a scalar look and incidence angle."""
        if self._tilt_covariance is None:
            return self.rcs(azimuth, diffx, diffy)
        cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
        p, t = cos_az*diffx + sin_az*diffy, -sin_az*diffx + cos_az*diffy
        step = .0025

        # Bound table size when choppy facets give a long slope tail.
        parallel_limit = 5*max(.01, abs(cos_az)*rmss_x + abs(sin_az)*rmss_y)
        transverse_limit = 5*max(.01, abs(sin_az)*rmss_x + abs(cos_az)*rmss_y)

        def grid_and_indices(slopes, limit):
            bound = int(np.ceil(limit/step))
            indices = np.rint(np.clip(slopes/step, -bound, bound)).astype(np.intp)
            lo, hi = int(indices.min()), int(indices.max())
            return np.arange(lo, hi+1)*step, indices-lo

        parallel, p_indices = grid_and_indices(p, parallel_limit)
        transverse, t_indices = grid_and_indices(t, transverse_limit)
        fields = self._tilt_lut_plane(azimuth, parallel, transverse, step)
        powers = tuple(field[:, t_indices, p_indices] for field in fields)
        outside = (np.abs(p) > parallel_limit) | (np.abs(t) > transverse_limit)
        if np.any(outside):
            exact = self.rcs(azimuth, diffx[outside][None, :], diffy[outside][None, :])
            for field, values in zip(powers, exact if self.pol == 'DP' else (exact,)):
                field[:, outside] = values[:, 0]
        return powers if self.pol == 'DP' else powers[0]

    def _bragg_spectrum(self, wavenumber, direction):
        if self._kudry is not None:
            return self._kudry.directional(wavenumber, direction)
        k = np.array([wavenumber, wavenumber])
        spectrum = self.spec_interpolator(wavenumber)
        return (spectrum / k *
                spread.models[self.sw_dir_func](k, direction, self.wind_U, self.wind_fetch))

    def rcs(self, az_angle, diffx, diffy):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """
        if self.use_lut:
            return self.rcs_lut(az_angle, diffx, diffy)
        evaluate = self.rcs_numba if self.numba else self.rcs_classic
        if self._tilt_covariance is None:
            return evaluate(az_angle, diffx, diffy)

        # The direct backend uses the same Gaussian expectation in slope
        # coordinates, evaluated with normal quadrature instead of a LUT.
        sigma = projected_slope_rms(self._tilt_covariance, az_angle)
        delta_x, delta_y = sigma*np.cos(az_angle), sigma*np.sin(az_angle)
        total = None
        for offset, weight in zip(_TILT_NODES, _TILT_WEIGHTS):
            powers = evaluate(az_angle, diffx + offset*delta_x, diffy + offset*delta_y)
            fields = powers if self.pol == 'DP' else (powers,)
            if total is None:
                total = [weight*field for field in fields]
            else:
                for accumulator, field in zip(total, fields):
                    accumulator += weight*field
        return tuple(total) if self.pol == 'DP' else total[0]

    def rcs_lut(self, az_angle, diffx, diffy):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """
        if self._tilt_covariance is not None:
            cos_az, sin_az = np.cos(az_angle), np.sin(az_angle)
            diffx, diffy = cos_az*diffx + sin_az*diffy, -sin_az*diffx + cos_az*diffy
        az_ind = (np.round((az_angle - self.lut_az.min()) / (self.lut_az[1,0,0] - self.lut_az[0,0,0]))).astype(int)
        diffy_ind = (np.round((diffy - self.lut_Diffy[0,0,0])/(self.lut_Diffy[0,1,0]- self.lut_Diffy[0,0,0]))).astype(int)
        diffx_ind = (np.round((diffx - self.lut_Diffx[0,0,0])/(self.lut_Diffx[0,0,1]- self.lut_Diffx[0,0,0]))).astype(int)
        diffy_ind = np.where(diffy_ind > 0, diffy_ind, 0)
        diffx_ind = np.where(diffx_ind > 0, diffx_ind, 0)
        diffy_ind = np.where(diffy_ind < self.lut_Diffy.shape[1], diffy_ind, self.lut_Diffy.shape[1]-1)
        diffx_ind = np.where(diffx_ind < self.lut_Diffx.shape[2], diffx_ind, self.lut_Diffx.shape[2]-1)

        def lookup(lut):
            return lut[:, az_ind, diffy_ind, diffx_ind]

        def interpolate(lut_min, lut_max):
            rcs_min = lookup(lut_min)
            if lut_max is lut_min:
                return rcs_min
            return (rcs_min + self.lut_inc_weight *
                    (lookup(lut_max) - rcs_min))

        if self.pol == 'DP':
            return (interpolate(self.lut_rcs_min[0],
                                self.lut_rcs_max[0]),
                    interpolate(self.lut_rcs_min[1],
                                self.lut_rcs_max[1]))
        else:
            return interpolate(self.lut_rcs_min, self.lut_rcs_max)

    def rcs_classic(self, az_angle, diffx, diffy):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """

        # Parallel (s_p) and orthogonal (s_t) slopes
        cos_az = np.cos(az_angle)
        sin_az = np.sin(az_angle)
        # s_p = np.arctan(cos_az * diffx + sin_az * diffy)
        # s_t = np.arctan(-sin_az * diffx + cos_az * diffy)
        s_p = ne.evaluate("arctan(cos_az * diffx + sin_az * diffy)")
        s_t = ne.evaluate("arctan(-sin_az * diffx + cos_az * diffy)")

        # Effective local incidence angle (6)
        cos_s_t = np.cos(s_t)
        cos_s_t_2 = cos_s_t**2
        sin_s_t_2 = 1 - cos_s_t_2
        sin_inc_anglep = np.sin(self.inc_angle - s_p)
        cos_inc_anglep = np.cos(self.inc_angle - s_p)
        cos_inc_anglep_2 = cos_inc_anglep**2
        sin_inc_anglep_2 = sin_inc_anglep**2
        cos_theta_i = cos_inc_anglep * cos_s_t
        sin_theta_i_2 = 1 - cos_theta_i**2
        #theta_i = np.arccos(np.cos(self.inc_angle - s_p) * np.cos(s_t))

        # Complex scattering coefficient (3a, 3b)
        b_hh = const.epsilon_sw / (cos_theta_i + np.sqrt(const.epsilon_sw))**2.
        b_vv = (((const.epsilon_sw**2.) * (1. + sin_theta_i_2)) /
                ((const.epsilon_sw * cos_theta_i + np.sqrt(const.epsilon_sw))**2.))

        # Weighting function (10) & Dimensions to mace RCS (not NRCS)
        w = cos_inc_anglep/(np.cos(self.inc_angle) * np.cos(s_p))
        # T(s_p, s_n) (5)
        sin_s_t_2_over_sin_theta_i_2 = sin_s_t_2 / sin_theta_i_2
        sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 = sin_inc_anglep_2 * cos_s_t_2 / sin_theta_i_2
        F0 = 8 * np.pi * (self.k0 * cos_theta_i)**4
        if self.pol == 'vv' or self.pol == 'DP':
            T_vv = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_vv) + (sin_s_t_2_over_sin_theta_i_2 * b_hh))**2.)
            T_vv = w * T_vv
        else:
            T_vv = 0
        if self.pol == 'hh' or self.pol == 'DP':
            T_hh = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_hh) + (sin_s_t_2_over_sin_theta_i_2 * b_vv))**2.)
            T_hh = w * T_hh
        else:
            T_hh = 0

        # T = T*w

        # Bragg wave number magnitude and direction (7) (8)
        k_b = 2.*self.k0*np.sqrt(sin_inc_anglep_2 + (cos_inc_anglep_2*sin_s_t_2))
        k_b = np.where(k_b > (2 * self.k0), 0, k_b)
        phi_b = az_angle + np.arctan((cos_inc_anglep * np.sin(-s_t)) / np.sin(self.inc_angle - s_p))

        # Retain the two progressive Bragg directions for Doppler.
        theta_inp = np.angle(np.exp(1j * (np.array([phi_b, phi_b + np.pi]) - self.wind_dir)))
        spectrum = self._bragg_spectrum(k_b, theta_inp)

        # Calculate RCS & Filter result
        # tan_inc_angle_md = np.tan(self.inc_angle - self.d/2.)
        # tan_inc_angle_pd = np.tan(self.inc_angle + self.d/2.)
        # bad_ones = np.where(np.logical_or(s_p < tan_inc_angle_md, s_p > tan_inc_angle_pd))
        bad_ones = np.where(4 * sin_inc_anglep_2 < (self.d**2))
        if self.pol == 'vv':
            rcs = T_vv * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        elif self.pol == 'hh':
            rcs = T_hh * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        else:
            rcs_vv = T_vv * spectrum * self.dx * self.dy
            # rcs_vv[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[0])
            # rcs_vv[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[1])
            rcs_vv[0][bad_ones] = 0
            rcs_vv[1][bad_ones] = 0
            rcs_hh = T_hh * spectrum * self.dx * self.dy
            # rcs_hh[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[0])
            # rcs_hh[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[1])
            # rcs_hh[0][bad_ones] = 0
            rcs_hh[1][bad_ones] = 0
            return (rcs_hh, rcs_vv)

    @staticmethod
    @njit(parallel=True)
    def _rcs_numba(inc_angle, az_angle, diffx, diffy, k0, pol, wind_dir, d):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """

        # Parallel (s_p) and orthogonal (s_t) slopes
        cos_az = np.cos(az_angle)
        sin_az = np.sin(az_angle)
        s_p = np.arctan(cos_az * diffx + sin_az * diffy)
        s_t = np.arctan(-sin_az * diffx + cos_az * diffy)
        # s_p = ne.evaluate("arctan(cos_az * diffx + sin_az * diffy)")
        # s_t = ne.evaluate("arctan(-sin_az * diffx + cos_az * diffy)")

        # Effective local incidence angle (6)
        cos_s_t = np.cos(s_t)
        cos_s_t_2 = cos_s_t**2
        sin_s_t_2 = 1 - cos_s_t_2
        sin_inc_anglep = np.sin(inc_angle - s_p)
        cos_inc_anglep = np.cos(inc_angle - s_p)
        cos_inc_anglep_2 = cos_inc_anglep**2
        sin_inc_anglep_2 = sin_inc_anglep**2
        cos_theta_i = cos_inc_anglep * cos_s_t
        sin_theta_i_2 = 1 - cos_theta_i**2
        #theta_i = np.arccos(np.cos(self.inc_angle - s_p) * np.cos(s_t))

        # Complex scattering coefficient (3a, 3b)
        b_hh = const.epsilon_sw / (cos_theta_i + np.sqrt(const.epsilon_sw))**2.
        b_vv = (((const.epsilon_sw**2.) * (1. + sin_theta_i_2)) /
                ((const.epsilon_sw * cos_theta_i + np.sqrt(const.epsilon_sw))**2.))

        # Weighting function (10) & Dimensions to mace RCS (not NRCS)
        w = cos_inc_anglep/(np.cos(inc_angle) * np.cos(s_p))
        # T(s_p, s_n) (5)
        sin_s_t_2_over_sin_theta_i_2 = sin_s_t_2 / sin_theta_i_2
        sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 = sin_inc_anglep_2 * cos_s_t_2 / sin_theta_i_2
        F0 = 8 * np.pi * (k0 * cos_theta_i)**4
        #T_vv = None
        #T_hh = None
        if pol == 'vv' or pol == 'DP':
            T_vv = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_vv) + (sin_s_t_2_over_sin_theta_i_2 * b_hh))**2.)
            T_vv = w * T_vv

        if pol == 'hh' or pol == 'DP':
            T_hh = (F0 *
                    np.abs((sin_inc_anglep_2_x_cos_s_t_2_over_sin_theta_i_2 * b_hh) + (sin_s_t_2_over_sin_theta_i_2 * b_vv))**2.)
            T_hh = w * T_hh


        # Bragg wave number magnitude and direction (7) (8)
        k_b = 2 * k0 * np.sqrt(sin_inc_anglep_2 + (cos_inc_anglep_2*sin_s_t_2))
        k_b = np.where(k_b > (2 * k0), 0, k_b)
        phi_b = az_angle + np.arctan((cos_inc_anglep * np.sin(-s_t)) / np.sin(inc_angle - s_p))
        theta_inp = np.empty((2,) + phi_b.shape)
        theta_inp[0] = phi_b - wind_dir
        theta_inp[1] = phi_b + np.pi - wind_dir
        # theta_inp = np.array([phi_b, phi_b + np.pi]) - wind_dir
        theta_inp = np.angle(np.exp(1j * theta_inp))
        bad_ones = np.where(4 * sin_inc_anglep_2 < (d**2))
        # Ugly return, but it is necessary with Numba. Numba does not like to to have a particular
        # variable, e.g. T_hh, have dimensions that depend on an if statement.
        if pol == 'hh':
            return k_b, theta_inp, T_hh, T_hh, bad_ones
        elif pol == 'vv':
            return k_b, theta_inp, T_vv, T_vv, bad_ones
        else:
            return k_b, theta_inp, T_hh, T_vv, bad_ones

    def rcs_numba(self, az_angle, diffx, diffy):
        """ Returns RCS map of a surface given its geometry

            :param az_angle: Azimuth angle
            :param diffx: Surface X slope
            :param diffy: Surface Y slope
        """
        if type(az_angle) is np.ndarray:
            az_angle_ = ne.evaluate("az_angle * ones_like(diffx)")
        else:
            az_angle_ = az_angle
        if type(self.inc_angle) is np.ndarray:
            inc_angle_ = self.inc_angle
            inc_angle_ = ne.evaluate("inc_angle_ * ones_like(diffx)")
        else:
            inc_angle_ = self.inc_angle
        k_b, theta_inp, T_hh, T_vv, bad_ones = self._rcs_numba(inc_angle_, az_angle_, diffx, diffy, self.k0, self.pol, self.wind_dir, self.d)
        spectrum = self._bragg_spectrum(k_b, theta_inp)

        # Calculate RCS & Filter result
        # tan_inc_angle_md = np.tan(self.inc_angle - self.d/2.)
        # tan_inc_angle_pd = np.tan(self.inc_angle + self.d/2.)
        # bad_ones = np.where(np.logical_or(s_p < tan_inc_angle_md, s_p > tan_inc_angle_pd))

        if self.pol == 'vv':
            rcs = T_vv * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        elif self.pol == 'hh':
            rcs = T_hh * spectrum * self.dx * self.dy
            # rcs[0] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[0])
            # rcs[1] = np.where(((s_p > tan_inc_angle_md) &
            #                    (s_p < tan_inc_angle_pd)), 0., rcs[1])
            rcs[0][bad_ones] = 0
            rcs[1][bad_ones] = 0
            return rcs
        else:
            rcs_vv = T_vv * spectrum * self.dx * self.dy
            # rcs_vv[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[0])
            # rcs_vv[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_vv[1])
            rcs_vv[0][bad_ones] = 0
            rcs_vv[1][bad_ones] = 0
            rcs_hh = T_hh * spectrum * self.dx * self.dy
            # rcs_hh[0] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[0])
            # rcs_hh[1] = np.where(((s_p > tan_inc_angle_md) &
            #                       (s_p < tan_inc_angle_pd)), 0., rcs_hh[1])
            # rcs_hh[0][bad_ones] = 0
            rcs_hh[1][bad_ones] = 0
            return (rcs_hh, rcs_vv)


if __name__ == '__main__':
    from matplotlib import pyplot as plt
    print("Testing")
    rrcs = RCSRomeiser97(2*np.pi*5.4e9/const.c, np.radians(40), 'DP', 1, 1, 10, 10, 1e5, 'elfouhaily', 'elfouhaily', 0.125)
    kb = (2*np.pi*5.4e9/const.c
          * np.sin(np.linspace(np.radians(30), np.radians(50))))
    plt.figure()
    plt.plot(kb, rrcs.spec_interpolator(kb))
    slopex = 0.05 * np.random.randn(2048,2048)
    slopey = 0.05 * np.random.randn(2048,2048)
    sh, sv = rrcs.rcs(0,slopex, slopey)
    print(sv.mean())
    shn, svn = rrcs.rcs_classic(0,slopex, slopey)
    print(svn.mean())
    # %timeit sh, sv = rrcs.rcs(0,slopex, slopey)
    # %timeit sh, sv = rrcs.rcs_classic(0,slopex, slopey)
    # kk = np.arange(10)
    # type(kk) is np.ndarray
