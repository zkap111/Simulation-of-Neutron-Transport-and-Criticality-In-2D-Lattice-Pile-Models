import numpy as np
import matplotlib.pyplot as plt
import random
import time

GRID_SIZE = 21
MODERATOR_MOD_PROB = 0.15
FUEL_MOD_PROB = 0.0
ABSORB_PROB = 0.01
FAST_FISSION_PROB = 0.0
FISSION_NEUTRONS = 2.5

MOVES = [(dx, dy) for dx in [-1,0,1] for dy in [-1,0,1] if not (dx==0 and dy==0)]

def build_alternating_rows():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            grid[x, y] = 0 if y % 2 == 0 else 1  #fuel / moderator
    return grid

def show_lattice(grid):
    pastel = np.zeros((GRID_SIZE, GRID_SIZE, 3))
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            pastel[x, y] = [1.0, 0.85, 0.85] if grid[x, y] == 0 else [0.85, 0.9, 1.0]
    plt.figure(figsize=(6,6))
    plt.imshow(pastel, interpolation='none')
    plt.title("Alternating Rows Lattice")
    plt.axis('off')
    plt.show()


#SIMULATION

def run_sim(n_steps, start_neutrons, slow_fission_prob, lattice):
    neutrons = [(GRID_SIZE//2, GRID_SIZE//2, 'fast') for _ in range(start_neutrons)]
    start_count = start_neutrons

    print(slow_fission_prob)

    fast_counts, slow_counts, mean_dist = [], [], []
    moderated = absorbed = barrier = fissions = 0

    for step in range(n_steps):
        new_neutrons = []
        distances = []

        if len(neutrons) > 2 * start_count:
            break

        for x, y, state in neutrons:
            dx, dy = random.choice(MOVES)
            nx, ny = x + dx, y + dy

            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                barrier += 1
                continue

            cell = lattice[nx, ny]

            # Absorption
            if random.random() < ABSORB_PROB:
                absorbed += 1
                continue

            # Fission
            if state == 'slow' and cell == 0:
                if random.random() < slow_fission_prob:
                    fissions += 1
                    for _ in range(int(round(FISSION_NEUTRONS))):
                        new_neutrons.append((nx, ny, 'fast'))
                    continue

            # Moderation
            if state == 'fast':
                mod_prob = MODERATOR_MOD_PROB if cell == 1 else FUEL_MOD_PROB
                if random.random() < mod_prob:
                    state = 'slow'
                    moderated += 1

            new_neutrons.append((nx, ny, state))
            distances.append(np.sqrt((nx - GRID_SIZE//2)**2 + (ny - GRID_SIZE//2)**2))

        neutrons = new_neutrons

        fast_counts.append(sum(1 for n in neutrons if n[2] == 'fast'))
        slow_counts.append(sum(1 for n in neutrons if n[2] == 'slow'))
        mean_dist.append(np.mean(distances) if distances else np.nan)

    return fast_counts, slow_counts, mean_dist, moderated, absorbed, barrier, fissions, len(neutrons)

def pad_and_average(series_list):
    max_len = max(len(s) for s in series_list)
    padded = []
    for s in series_list:
        arr = np.full(max_len, np.nan)
        arr[:len(s)] = s
        padded.append(arr)
    return np.nanmean(padded, axis=0), padded

#CRITICALITY SEARCH

def find_critical_prob(sims, steps, start_neutrons, lattice):
    low, high = 0.0, 1.0
    tol = 1e-5

    while high - low > tol:
        mid = (low + high) / 2
        survivors = []

        for _ in range(sims):
            *_, final_count = run_sim(steps, start_neutrons, mid, lattice)
            survivors.append(final_count)

        avg_final = np.mean(survivors)

        if avg_final > start_neutrons:
            high = mid
        else:
            low = mid

    return round((low + high) / 2, 5)

#MAIN LOOP

while True:
    sims = int(input("Simulations per test: "))
    steps = int(input("Timesteps: "))
    start_neutrons = int(input("Starting neutrons: "))

    lattice = build_alternating_rows()
    show_lattice(lattice)

    print("\nSearching for critical probability...")
    t0 = time.time()

    crit_prob = find_critical_prob(sims, steps, start_neutrons, lattice)

    runtime = time.time() - t0
    print(f"\nCritical slow fission probability ≈ {crit_prob:.5f}")
    print(f"Search runtime: {runtime:.2f} s")

    #Run final visual simulation at criticality
    all_fast, all_slow, all_dist = [], [], []
    stats = []

    for _ in range(sims):
        f, s, d, m, a, b, fi, _ = run_sim(steps, start_neutrons, crit_prob, lattice)
        all_fast.append(f)
        all_slow.append(s)
        all_dist.append(d)
        stats.append((m, a, b, fi))

    avg_fast, fast_padded = pad_and_average(all_fast)
    avg_slow, slow_padded = pad_and_average(all_slow)
    avg_dist, dist_padded = pad_and_average(all_dist)

    #root n reference
    t = np.arange(len(avg_dist))
    sqrt_ref = np.sqrt(t)

    #Mean distance plots
    plt.figure()
    for d in dist_padded:
        plt.plot(d, color='gray', alpha=0.2, linewidth=1)
    plt.plot(avg_dist, linewidth=2, label='Average')
    plt.plot(sqrt_ref, linestyle='--', label='√n reference')
    plt.title("Mean Distance (Lin-Lin)")
    plt.legend()
    plt.show()

    plt.figure()
    for d in dist_padded:
        plt.semilogy(d, color='gray', alpha=0.2, linewidth=1)
    plt.semilogy(avg_dist, linewidth=2, label='Average')
    plt.semilogy(sqrt_ref, linestyle='--', label='√n reference')
    plt.title("Mean Distance (Log-Lin)")
    plt.legend()
    plt.show()

    #Neutron counts
    plt.figure()
    for f in fast_padded:
        plt.plot(f, color='red', alpha=0.2, linewidth=1)
    for s in slow_padded:
        plt.plot(s, color='blue', alpha=0.2, linewidth=1)
    plt.plot(avg_fast, color='red', linewidth=2, label='Fast avg')
    plt.plot(avg_slow, color='blue', linewidth=2, label='Slow avg')
    plt.title("Neutron Counts")
    plt.legend()
    plt.show()

    #Stats
    print("\nSimulation Results:")
    for i, (m,a,b,fi) in enumerate(stats):
        print(f"Run {i+1}: moderated={m}, absorbed={a}, barrier={b}, fissions={fi}")

    avg_stats = np.mean(stats, axis=0)
    print("\nAverages:")
    print(f"Moderated: {avg_stats[0]:.1f}")
    print(f"Absorbed: {avg_stats[1]:.1f}")
    print(f"Barrier: {avg_stats[2]:.1f}")
    print(f"Fissions: {avg_stats[3]:.1f}")

    if input("\nRun another simulation? (y/n): ").lower() != 'y':
        break
