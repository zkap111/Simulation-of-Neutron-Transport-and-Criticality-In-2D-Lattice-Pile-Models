import numpy as np
import matplotlib.pyplot as plt
import random
import time
from matplotlib.colors import ListedColormap

GRID_SIZE = 101
MODERATOR_MOD_PROB = 0.15
FUEL_MOD_PROB = 0.0
ABSORB_PROB = 0.01
FISSION_NEUTRONS = 2.5

MOVES = [(dx, dy) for dx in [-1,0,1]
                     for dy in [-1,0,1]
                     if not (dx==0 and dy==0)]

def build_chessboard():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            grid[x, y] = 0 if (x + y) % 2 == 0 else 1
    return grid

#SIMULATION
def run_sim(n_steps, start_neutrons, slow_fission_prob, lattice):

    print(slow_fission_prob)

    neutrons = [(GRID_SIZE//2, GRID_SIZE//2, 'fast')
                for _ in range(start_neutrons)]

    fast_counts, slow_counts, total_counts, mean_dist = [], [], [], []
    moderated = absorbed = barrier = fissions = 0

    for step in range(n_steps):

        if len(neutrons) > 2 * start_neutrons:
            break

        new_neutrons = []
        distances = []

        for x, y, state in neutrons:
            dx, dy = random.choice(MOVES)
            nx, ny = x + dx, y + dy

            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                barrier += 1
                continue

            cell = lattice[nx, ny]

            if random.random() < ABSORB_PROB:
                absorbed += 1
                continue

            #Fission
            if state == 'slow' and cell == 0:
                if random.random() < slow_fission_prob:
                    fissions += 1
                    for _ in range(int(round(FISSION_NEUTRONS))):
                        new_neutrons.append((nx, ny, 'fast'))
                    continue

            #Moderation
            if state == 'fast':
                mod_prob = MODERATOR_MOD_PROB if cell == 1 else FUEL_MOD_PROB
                if random.random() < mod_prob:
                    state = 'slow'
                    moderated += 1

            new_neutrons.append((nx, ny, state))
            distances.append(np.sqrt((nx-GRID_SIZE//2)**2 + (ny-GRID_SIZE//2)**2))

        neutrons = new_neutrons

        fast_counts.append(sum(n[2]=='fast' for n in neutrons))
        slow_counts.append(sum(n[2]=='slow' for n in neutrons))
        total_counts.append(len(neutrons))
        mean_dist.append(np.mean(distances) if distances else np.nan)

    return fast_counts, slow_counts, total_counts, mean_dist, moderated, absorbed, barrier, fissions

#LOG-SLOPE
def compute_log_slope(total_counts):

    total_counts = np.array(total_counts)
    total_counts = total_counts[total_counts > 0]

    if len(total_counts) < 20:
        return -1

    start_index = int(0.3 * len(total_counts))
    trimmed = total_counts[start_index:]

    logN = np.log(trimmed)
    t = np.arange(len(logN))
    slope, _ = np.polyfit(t, logN, 1)
    return slope

#CRITICALITY SEARCH

def find_true_critical_probability(lattice, sims, steps, start_neutrons):

    low, high = 0.0, 0.2
    best_prob = None
    best_abs_slope = float('inf')

    while high - low > 1e-6:
        mid = (low + high) / 2
        slopes = []

        for _ in range(sims):
            _, _, total, _, _, _, _, _ = run_sim(
                steps, start_neutrons, mid, lattice
            )
            slopes.append(compute_log_slope(total))

        avg_slope = np.mean(slopes)

        if abs(avg_slope) < best_abs_slope:
            best_abs_slope = abs(avg_slope)
            best_prob = mid

        if avg_slope > 0:
            high = mid
        else:
            low = mid

    return best_prob

def pad_and_average(series_list):
    max_len = max(len(s) for s in series_list)
    padded = []
    for s in series_list:
        arr = np.full(max_len, np.nan)
        arr[:len(s)] = s
        padded.append(arr)
    return np.nanmean(padded, axis=0), padded

#MAIN LOOP

while True:

    sims = int(input("Simulations per test: "))
    steps = int(input("Timesteps: "))
    start_neutrons = int(input("Starting neutrons: "))

    lattice = build_chessboard()

    pastel = ListedColormap(["#ffb347", "#87cefa"])  #orange, blue
    plt.figure()
    plt.imshow(lattice, cmap=pastel, origin='lower')
    plt.title("Lattice Configuration")
    plt.axis('off')
    plt.show()

    print("\nSearching for TRUE critical probability...")
    t0 = time.time()

    best_prob = find_true_critical_probability(
        lattice, sims, steps, start_neutrons
    )

    print(f"\nTrue critical probability ≈ {best_prob}")
    print(f"Search runtime: {time.time() - t0:.2f}s")

    #FINAL RUNS AT CRITICALITY
    all_fast, all_slow, all_total, all_dist, all_slopes = [], [], [], [], []
    stats = []

    for _ in range(sims):
        f, s, t, d, m, a, b, fi = run_sim(
            steps, start_neutrons, best_prob, lattice
        )
        all_fast.append(f)
        all_slow.append(s)
        all_total.append(t)
        all_dist.append(d)
        stats.append((m,a,b,fi))
        all_slopes.append(compute_log_slope(t))

    avg_fast, fast_pad = pad_and_average(all_fast)
    avg_slow, slow_pad = pad_and_average(all_slow)
    avg_total, total_pad = pad_and_average(all_total)
    avg_dist, dist_pad = pad_and_average(all_dist)

    #MEAN DISTANCE
    t_axis = np.arange(len(avg_dist))
    sqrt_ref = np.sqrt(t_axis)

    #Lin-lin
    plt.figure()
    for d in dist_pad:
        plt.plot(d, color='gray', alpha=0.2)
    plt.plot(avg_dist, linewidth=2, label='Average')
    plt.plot(sqrt_ref, '--', label='√n')
    plt.title("Mean Distance vs Time (Lin-Lin)")
    plt.legend()
    plt.show()

    #Log-lin
    plt.figure()
    for d in dist_pad:
        plt.semilogy(d, color='gray', alpha=0.2)
    plt.semilogy(avg_dist, linewidth=2, label='Average')
    plt.semilogy(sqrt_ref, '--', label='√n')
    plt.title("Mean Distance vs Time (Log-Lin)")
    plt.legend()
    plt.show()

    #TOTAL NEUTRONS
    plt.figure()
    for tot in total_pad:
        plt.plot(tot, color='black', alpha=0.2)
    plt.plot(avg_total, color='black', linewidth=2)
    plt.title("Total Neutron Count vs Time")
    plt.show()

    #FAST / SLOW
    plt.figure()
    for f in fast_pad:
        plt.plot(f, color='red', alpha=0.2)
    for s in slow_pad:
        plt.plot(s, color='blue', alpha=0.2)
    plt.plot(avg_fast, color='red', linewidth=2)
    plt.plot(avg_slow, color='blue', linewidth=2)
    plt.title("Fast (red) and Slow (blue) Neutrons")
    plt.show()

    #LOG-SLOPE
    plt.figure()
    plt.axhline(0, linestyle='--')
    plt.plot(all_slopes, 'o')
    plt.title("Log-Slope per Simulation (≈0 at Criticality)")
    plt.ylabel("Log-slope")
    plt.xlabel("Simulation index")
    plt.show()

    #STATS

    avg_stats = np.mean(stats, axis=0)
    print("\nAverage stats at criticality:")
    print(f"Moderated: {avg_stats[0]:.1f}")
    print(f"Absorbed: {avg_stats[1]:.1f}")
    print(f"Barrier: {avg_stats[2]:.1f}")
    print(f"Fissions: {avg_stats[3]:.1f}")

    if input("\nRun another criticality search? (y/n): ").lower() != 'y':
        break
