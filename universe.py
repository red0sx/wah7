import numpy as np
from lenia_math import bell, create_kernel, growth

class Lenia:
    """
    A class to implement the Lenia continuous cellular automaton.
    This class uses the functions from the lenia_math library.
    """

    def __init__(self, size=256, R=13, T=10, m=0.15, s=0.015, kernel_type='ring', growth_type='bell'):
        """
        Initializes the Lenia simulation.
        """
        self.size = size
        self.R = R
        self.T = T
        self.m = m
        self.s = s

        self.A = np.random.rand(self.size, self.size)

        self.kernel_type = kernel_type
        self.growth_type = growth_type

        self.K = create_kernel(self.size, self.R, self.kernel_type)
        self.fK = np.fft.fft2(np.fft.fftshift(self.K / np.sum(self.K)))

        self.stats = []

    def step(self):
        """
        Performs one step of the Lenia simulation.
        """
        U = np.real(np.fft.ifft2(self.fK * np.fft.fft2(self.A)))
        G = growth(U, self.m, self.s, self.growth_type)
        self.A = np.clip(self.A + (1 / self.T) * G, 0, 1)

        mass = np.sum(self.A)
        mean = np.mean(self.A)
        std = np.std(self.A)
        self.stats.append({'mass': mass, 'mean': mean, 'std': std})

if __name__ == '__main__':
    # Example of how to use the Lenia class and lenia_math library

    # --- Parameters (The "Instruction Set") ---
    SIM_SIZE = 128
    SIM_R = 10
    SIM_T = 10
    SIM_M = 0.14
    SIM_S = 0.04

    # --- Simulation ---
    lenia_sim = Lenia(
        size=SIM_SIZE,
        R=SIM_R,
        T=SIM_T,
        m=SIM_M,
        s=SIM_S
    )

    # --- Run and Output ---
    num_steps = 100
    print(f"Running Lenia simulation for {num_steps} steps...")
    for i in range(num_steps):
        lenia_sim.step()
        stats = lenia_sim.stats[-1]
        print(f"Step {i+1}/{num_steps}: Mass={stats['mass']:.2f}, Mean={stats['mean']:.4f}, Std={stats['std']:.4f}")

    np.save('universe_final_state.npy', lenia_sim.A)
    with open('universe_stats.txt', 'w') as f:
        for i, stats in enumerate(lenia_sim.stats):
            f.write(f"Step {i+1}: Mass={stats['mass']:.2f}, Mean={stats['mean']:.4f}, Std={stats['std']:.4f}\n")

    print("\nSimulation complete.")
    print("Final universe state saved to 'universe_final_state.npy'")
    print("Statistics saved to 'universe_stats.txt'")
