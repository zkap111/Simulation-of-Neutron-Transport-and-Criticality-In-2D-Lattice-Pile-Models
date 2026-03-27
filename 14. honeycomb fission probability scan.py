import numpy as np
import matplotlib.pyplot as plt
import random
import time

GRID = 51

P_MOD_MOD = 0.15
P_MOD_FUEL = 0.0

P_ABS_MOD = 0.01
P_ABS_FUEL = 0.01

FISSION_YIELD = 2.5

MOVES = [(dx, dy) for dx in [-1,0,1]
                     for dy in [-1,0,1]
                     if not (dx == 0 and dy == 0)]

def build_honeycomb():
    lattice = np.ones((GRID, GRID), dtype=int)

    for i in range(GRID):
        for j in range(GRID):
            if (i % 4 == 0 and j % 4 == 0) or \
               (i % 4 == 2 and j % 4 == 2):
                lattice[i, j] = 0

    return lattice

def show_lattice(lattice):
    img = np.zeros((GRID, GRID, 3))
    for i in range(GRID):
        for j in range(GRID):
            img[i,j] = [1.0, 0.85, 0.85] if lattice[i,j]==0 else [0.85,0.9,1.0]

    plt.figure(figsize=(6,6))
    plt.imshow(img, interpolation='none')
    plt.title("Honeycomb Fuel Lattice")
    plt.axis('off')
    plt.show()

def pad_and_average(series_list):
    max_len = max(len(s) for s in series_list)
    padded = []
    for s in series_list:
        arr = np.full(max_len, np.nan)
        arr[:len(s)] = s
        padded.append(arr)
    return np.nanmean(padded, axis=0), padded

#SIMULATION

def run_simulation(steps, start_neutrons, fission_prob, lattice):

    print(fission_prob)

    centre = (GRID//2, GRID//2)
    neutrons = [(centre[0], centre[1], "fast")
                for _ in range(start_neutrons)]

    fast_counts, slow_counts, mean_dist = [], [], []
    moderated = absorbed = barrier = fissions = 0

    for step in range(steps):

        if len(neutrons) > 2 * start_neutrons:
            break

        new_neutrons = []
        distances = []

        for x, y, state in neutrons:

            dx, dy = random.choice(MOVES)
            nx, ny = x + dx, y + dy

            if not (0 <= nx < GRID and 0 <= ny < GRID):
                barrier += 1
                continue

            cell = lattice[nx, ny]

            #Absorption
            if cell == 1 and random.random() < P_ABS_MOD:
                absorbed += 1
                continue
            if cell == 0 and random.random() < P_ABS_FUEL:
                absorbed += 1
                continue

            #Fission
            if state == "slow" and cell == 0:
                if random.random() < fission_prob:
                    fissions += 1
                    for _ in range(int(round(FISSION_YIELD))):
                        new_neutrons.append((nx, ny, "fast"))
                    continue

            #Moderation
            if state == "fast":
                if cell == 1 and random.random() < P_MOD_MOD:
                    state = "slow"
                    moderated += 1
                elif cell == 0 and random.random() < P_MOD_FUEL:
                    state = "slow"
                    moderated += 1

            new_neutrons.append((nx, ny, state))

            dx0 = nx - centre[0]
            dy0 = ny - centre[1]
            distances.append(np.sqrt(dx0**2 + dy0**2))

        neutrons = new_neutrons

        fast_counts.append(sum(n[2]=="fast" for n in neutrons))
        slow_counts.append(sum(n[2]=="slow" for n in neutrons))
        mean_dist.append(np.mean(distances) if distances else np.nan)

    return fast_counts, slow_counts, mean_dist, \
           moderated, absorbed, barrier, fissions, len(neutrons)

#CRITICALITY SEARCH

def find_critical_prob(runs, steps, start_neutrons, lattice):
    low, high = 0.0, 1.0
    tol = 1e-5

    while high - low > tol:
        mid = (low + high) / 2
        survivors = []

        for _ in range(runs):
            *_, surv = run_simulation(steps, start_neutrons, mid, lattice)
            survivors.append(surv)

        avg_surv = np.mean(survivors)

        if avg_surv > start_neutrons:
            high = mid
        else:
            low = mid

    return round((low + high) / 2, 5)

#MAIN LOOP

while True:

    runs = int(input("Simulations per test: "))
    steps = int(input("Timesteps: "))
    start_neutrons = int(input("Starting neutrons: "))

    lattice = build_honeycomb()
    show_lattice(lattice)

    print("\nSearching for critical probability...")
    t0 = time.time()

    crit_prob = find_critical_prob(runs, steps, start_neutrons, lattice)

    search_runtime = time.time() - t0
    print(f"\nCritical slow fission probability ≈ {crit_prob:.5f}")
    print(f"Search runtime: {search_runtime:.2f}s")

    #Run final sims at criticality
    all_fast, all_slow, all_dist = [], [], []
    stats = []

    for _ in range(runs):
        f,s,d,m,a,b,fi,surv = run_simulation(
            steps, start_neutrons, crit_prob, lattice
        )
        all_fast.append(f)
        all_slow.append(s)
        all_dist.append(d)
        stats.append((surv, m, a, b, fi))

    avg_fast, fast_pad = pad_and_average(all_fast)
    avg_slow, slow_pad = pad_and_average(all_slow)
    avg_dist, dist_pad = pad_and_average(all_dist)

    avg_stats = np.mean(stats, axis=0)

    print("\n=== AVERAGES AT CRITICALITY ===")
    print(f"Survivors: {avg_stats[0]:.2f}")
    print(f"Moderated: {avg_stats[1]:.2f}")
    print(f"Absorbed: {avg_stats[2]:.2f}")
    print(f"Barrier: {avg_stats[3]:.2f}")
    print(f"Fissions: {avg_stats[4]:.2f}")

    #PLOTS

    t = np.arange(len(avg_dist))
    sqrt_ref = np.sqrt(t)

    plt.figure()
    for d in dist_pad:
        plt.plot(d, color='gray', alpha=0.25, linewidth=0.6)
    plt.plot(avg_dist, linewidth=2, label="Average")
    plt.plot(sqrt_ref, '--', label="√n reference")
    plt.title("Mean Distance (Lin-Lin)")
    plt.legend()
    plt.show()

    plt.figure()
    for d in dist_pad:
        plt.semilogy(d, color='gray', alpha=0.25, linewidth=0.6)
    plt.semilogy(avg_dist, linewidth=2, label="Average")
    plt.semilogy(sqrt_ref, '--', label="√n reference")
    plt.title("Mean Distance (Log-Lin)")
    plt.legend()
    plt.show()

    plt.figure()
    for f in fast_pad:
        plt.plot(f, color='red', alpha=0.25, linewidth=0.6)
    for s in slow_pad:
        plt.plot(s, color='blue', alpha=0.25, linewidth=0.6)

    plt.plot(avg_fast, color='red', linewidth=2, label="Avg fast")
    plt.plot(avg_slow, color='blue', linewidth=2, label="Avg slow")
    plt.title("Neutron Counts")
    plt.legend()
    plt.show()

    if input("\nRun another simulation? (y/n): ").lower() != 'y':
        break
