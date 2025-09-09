import numpy as np

def bell(x, m, s):
    """
    A bell-shaped function (Gaussian).

    Args:
        x (np.array): Input array.
        m (float): Mean of the Gaussian.
        s (float): Standard deviation of the Gaussian.

    Returns:
        np.array: The calculated bell-shaped curve.
    """
    return np.exp(-((x - m) / s)**2 / 2)

def create_kernel(size, R, kernel_type='ring'):
    """
    Creates a convolution kernel.

    Args:
        size (int): The size of the kernel grid.
        R (int): The radius of the kernel.
        kernel_type (str): The type of kernel to use ('ring' or 'rectangle').

    Returns:
        np.array: The generated kernel.
    """
    mid = size // 2
    y, x = np.ogrid[-mid:mid, -mid:mid]
    D = np.sqrt(x*x + y*y) / R

    if kernel_type == 'ring':
        K = (D < 1) * bell(D, 0.5, 0.15)
        return K
    else:  # Default to rectangular kernel
        K = np.ones((2 * R + 1, 2 * R + 1))
        # Pad to full size
        pad_width = ((size - K.shape[0]) // 2)
        K = np.pad(K, pad_width, mode='constant')
        return K

def growth(U, m, s, growth_type='bell'):
    """
    Calculates the growth value based on the neighbor sum.

    Args:
        U (np.array): The neighbor sum array.
        m (float): The mean of the growth function (mu).
        s (float): The standard deviation of the growth function (sigma).
        growth_type (str): The type of growth function to use ('bell' or 'step').

    Returns:
        np.array: The calculated growth values.
    """
    if growth_type == 'bell':
        return bell(U, m, s) * 2 - 1
    else:  # Default to step function
        return ((U >= m - s) & (U <= m + s)) * 1.0
