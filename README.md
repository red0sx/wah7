# Lenia Math Library

This project provides a Python library of mathematical functions for creating simulations based on the Lenia continuous cellular automaton. It is designed to provide the core building blocks for experimenting with Lenia-like systems, focusing on the mathematical and algorithmic aspects rather than visualization.

This library was created to fulfill a request to "create and research on fastest decent(and other basic natural physics) algorithm that aims to build a universe from a single instruction set(s)". The Lenia system provides a framework for this, where the "instruction set" is the set of parameters for the kernel and growth functions, and the evolution of the system can be seen as a form of gradient ascent/descent on a potential landscape.

## `lenia_math.py` Library (API Usage)

This file contains the core mathematical functions for the Lenia system. You can import and use these functions in your own Python scripts.

**Example API Usage:**

```python
import numpy as np
from lenia_math import create_kernel, growth

# 1. Define parameters
size = 128
R = 10
m = 0.14
s = 0.04

# 2. Create a kernel
kernel = create_kernel(size, R)
normalized_kernel = kernel / np.sum(kernel)
fft_kernel = np.fft.fft2(np.fft.fftshift(normalized_kernel))

# 3. Create a world state (e.g., random)
world = np.random.rand(size, size)

# 4. Run a simulation step
neighbor_sum = np.real(np.fft.ifft2(fft_kernel * np.fft.fft2(world)))
growth_values = growth(neighbor_sum, m, s)
world = np.clip(world + 0.1 * growth_values, 0, 1) # dt = 0.1

print("Simulation step complete. New world mass:", np.sum(world))
```

### `bell(x, m, s)`

A bell-shaped (Gaussian) function.

-   **Args:**
    -   `x` (np.array): Input array.
    -   `m` (float): Mean of the Gaussian.
    -   `s` (float): Standard deviation of the Gaussian.
-   **Returns:**
    -   `np.array`: The calculated bell-shaped curve.

### `create_kernel(size, R, kernel_type='ring')`

Creates a convolution kernel.

-   **Args:**
    -   `size` (int): The size of the kernel grid.
    -   `R` (int): The radius of the kernel.
    -   `kernel_type` (str): The type of kernel to use ('ring' or 'rectangle').
-   **Returns:**
    -   `np.array`: The generated kernel.

### `growth(U, m, s, growth_type='bell')`

Calculates the growth value based on the neighbor sum.

-   **Args:**
    -   `U` (np.array): The neighbor sum array.
    -   `m` (float): The mean of the growth function (mu).
    -   `s` (float): The standard deviation of the growth function (sigma).
    -   `growth_type` (str): The type of growth function to use ('bell' or 'step').
-   **Returns:**
    -   `np.array`: The calculated growth values.

## The "Instruction Set" and "Fastest Descent"

The "universe" in this context is a Lenia simulation, and its behavior is determined by a set of parameters that can be considered the "instruction set". These parameters are primarily the arguments to the functions in `lenia_math.py`:

-   **Kernel Parameters:** `size`, `R`, and `kernel_type` in `create_kernel`. These define the neighborhood and the weights of the neighbors.
-   **Growth Parameters:** `m` and `s` in the `growth` function. These define the "physics" of the universe, i.e., how cells grow or decay based on their neighbor sum.

The concept of "fastest descent" is embodied in the update rule of the simulation. The `growth` function calculates a "growth" value `G` for each cell. The world `A` is then updated by `A = A + dt * G`. This is a form of **gradient ascent**, where the system evolves to maximize the growth potential.

To achieve **fastest descent**, one could simply flip the sign of the growth: `A = A - dt * G`. This would cause the system to evolve towards a state of minimum growth potential. The `growth` function itself defines the landscape, and the update rule determines whether the system ascends or descends on this landscape.

## `universe.py` Example (CLI Usage)

This script provides a simple example of how to use the `lenia_math.py` library to run a simulation. It is intended as a demonstration and can be run from the command line.

### How to Run

To run the example, simply execute the script from your terminal:

```bash
# Ensure you have numpy and scipy installed
# pip install numpy scipy

python universe.py
```

### How to Modify Parameters

The script is not a true command-line tool with arguments. To experiment with different "instruction sets", you can modify the parameters directly in the `if __name__ == '__main__':` block of the `universe.py` script.

```python
if __name__ == '__main__':
    # --- Parameters (The "Instruction Set") ---
    SIM_SIZE = 128  # Size of the universe grid
    SIM_R = 10      # Radius of the kernel
    SIM_T = 10      # Time scaling factor
    SIM_M = 0.14    # Growth function mean (mu)
    SIM_S = 0.04    # Growth function std (sigma)

    # ... rest of the script
```

### What it Does

The script will:
1.  Initialize a Lenia simulation with a random initial state using the parameters you set.
2.  Run the simulation for a set number of steps (default is 100).
3.  At each step, it will print summary statistics of the universe to the console:
    -   **Mass:** The sum of all cell states.
    -   **Mean:** The average cell state.
    -   **Std:** The standard deviation of cell states.
4.  After the simulation is complete, it will save two files:
    -   `universe_final_state.npy`: A NumPy file containing the final state of the universe grid. This can be loaded with `np.load('universe_final_state.npy')` for further analysis.
    -   `universe_stats.txt`: A text file containing the summary statistics for each step.
