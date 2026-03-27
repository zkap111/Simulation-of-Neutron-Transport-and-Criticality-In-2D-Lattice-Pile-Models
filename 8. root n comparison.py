import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import random
import time

#LATTICE CONFIGURATIONS

def build_lattice(r, c, cfg):
    mat = np.zeros((r+2, c+2), int)
    mat[0,:] = mat[-1,:] = mat[:,0] = mat[:,-1] = -1

    if cfg == 1:
        for i in range(1,r+1):
            for j in range(1,c+1):
                mat[i,j] = 1 if (i+j)%4==0 else 2

    elif cfg == 2:
        for i in range(1,r+1):
            mat[i,1:-1] = 1 if i%3==0 else 2

    elif cfg == 3:
        for i in range(1,r+1):
            for j in range(1,c+1):
                if (i % 2 == 0 and j % 3 == 0) or (i % 2 == 1 and j % 3 == 2):
                    mat[i,j] = 1
                else:
                    mat[i,j] = 2
    return mat

#MAIN LOOP

while True:

    rows = int(input("Interior rows: "))
    cols = int(input("Interior cols: "))
    num_neutrons = int(input("Neutrons (from centre): "))
    steps = int(input("Time steps: "))
    config = int(input("Configuration (1=chess, 2=rows, 3=honeycomb): "))

    p_mod_mod = float(input("Moderator moderation probability: "))
    p_mod_fuel = float(input("Fuel moderation probability: "))
    p_abs_mod = float(input("Moderator absorption probability: "))
    p_abs_fuel = float(input("Fuel absorption probability: "))

    runs = 10
    total_start_time = time.time()

    material = build_lattice(rows, cols, config)

    neighbors = [(-1,0),(1,0),(0,-1),(0,1),
                 (-1,-1),(-1,1),(1,-1),(1,1)]

    all_fast, all_slow, all_dist = [], [], []
    stats = []

    for run in range(runs):

        centre = (rows//2+1, cols//2+1)

        neutrons = [{
            "pos": centre,
            "alive": True,
            "slow": False,
            "start": centre
        } for _ in range(num_neutrons)]

        fast_count, slow_count, mean_dist = [], [], []

        for t in range(steps):

            fast_alive = slow_alive = 0
            dists = []

            for n in neutrons:
                if not n["alive"]:
                    continue

                r,c = n["pos"]
                dr,dc = random.choice(neighbors)
                nr,nc = r+dr,c+dc
                cell = material[nr,nc]

                #Barrier
                if cell == -1:
                    n["alive"] = False
                    continue

                #Absorption
                if cell == 2 and random.random() < p_abs_mod:
                    n["alive"] = False
                    continue
                if cell == 1 and random.random() < p_abs_fuel:
                    n["alive"] = False
                    continue

                n["pos"] = (nr,nc)

                #Moderation
                if not n["slow"]:
                    if cell == 2 and random.random() < p_mod_mod:
                        n["slow"] = True
                    elif cell == 1 and random.random() < p_mod_fuel:
                        n["slow"] = True

                if n["slow"]:
                    slow_alive += 1
                else:
                    fast_alive += 1

                sr,sc = n["start"]
                dists.append(np.sqrt((nr-sr)**2 + (nc-sc)**2))

            fast_count.append(fast_alive)
            slow_count.append(slow_alive)
            mean_dist.append(np.mean(dists) if dists else 0)

        all_fast.append(fast_count)
        all_slow.append(slow_count)
        all_dist.append(mean_dist)

    #AVERAGES
    avg_fast = np.mean(all_fast, axis=0)
    avg_slow = np.mean(all_slow, axis=0)
    avg_dist = np.mean(all_dist, axis=0)

    total_runtime = time.time() - total_start_time
    print(f"\nTotal runtime: {total_runtime:.2f}s")

    #Mean distance + sqrt(n)
    plt.figure()

    #Individual runs
    for run in all_dist:
        plt.plot(run, linewidth=0.6, alpha=0.3)

    #Average
    plt.plot(avg_dist, linewidth=2, label="Average distance")

    #sqrt(n) reference
    n_vals = np.arange(1, steps+1)
    sqrt_ref = np.sqrt(n_vals)

    #Scale sqrt(n) to match final value
    if avg_dist[-1] > 0:
        sqrt_ref *= avg_dist[-1] / sqrt_ref[-1]

    plt.plot(n_vals, sqrt_ref, linestyle="--", linewidth=2,
             label="√n reference")

    plt.xlabel("Time step")
    plt.ylabel("Mean distance")
    plt.title("Mean distance vs time (with √n reference)")
    plt.legend()
    plt.show()

    #LOG-LIN
    plt.figure()

    #Individual runs
    for run in all_dist:
        plt.plot(run, linewidth=0.6, alpha=0.3)

    plt.plot(avg_dist, linewidth=2, label="Average distance")

    plt.plot(n_vals, sqrt_ref, linestyle="--", linewidth=2,
             label="√n reference")

    plt.yscale("log")  #log-lin plot
    plt.xlabel("Time step (linear)")
    plt.ylabel("Mean distance (log scale)")
    plt.title("Log-Lin Mean Distance Plot")
    plt.legend()
    plt.show()

    # Neutron counts plot
    plt.figure()
    for run in all_fast:
        plt.plot(run, color="red", linewidth=0.6, alpha=0.3)
    for run in all_slow:
        plt.plot(run, color="blue", linewidth=0.6, alpha=0.3)

    plt.plot(avg_fast, color="red", linewidth=1.5, label="Avg fast")
    plt.plot(avg_slow, color="blue", linewidth=1.5, label="Avg slow")

    plt.xlabel("Time step")
    plt.ylabel("Neutron count")
    plt.legend()
    plt.show()

    again = input("\nRun another simulation? (y/n): ").strip().lower()
    if again != 'y':
        print("Simulation ended.")
        break
