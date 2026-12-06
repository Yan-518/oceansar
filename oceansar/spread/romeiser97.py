""" Spreading function of Romeiser 97 model

    Reference:
        "An improved composite surface model for the radar backscattering cross
        section of the ocean surface", R. Romeiser and W. Alpers (1997)
"""

import numpy as np


def romeiser97(k, theta, U_10, fetch):
    # Equations (43) and (44), with zero power at zero wavenumber.
    k = np.asarray(k)
    positive = k > 0.
    safe_k = np.where(positive, k, 1.)
    width = (.14 + .5*(1 - np.exp(-safe_k*U_10/400.))
             + 5*np.exp(2.5 - 2.6*np.log(U_10) - 1.3*np.log(safe_k)))
    return np.where(positive, np.exp(-theta**2*width)/np.sqrt(np.pi/width), 0.)
