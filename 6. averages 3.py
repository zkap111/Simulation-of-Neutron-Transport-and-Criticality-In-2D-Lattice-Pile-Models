import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import random
import time

def build_lattice(r, c, cfg):
    mat = np.zeros((r+2, c+2), int)
    mat[0,:] = mat[-1,:] = mat[:,0] = mat[:,-1] = -1

    if cfg == 1:  #Chessboard (fuel rare)
        for i in range(1,r+1):
            for j in range(1,c+1):
                mat[i,j] = 1 if (i+j)%4==0 else 2

    elif cfg == 2:  #Alternating rows
        for i in range(1,r+1):
            mat[i,1:-1] = 1 if i%3==0 else 2

    elif cfg == 3:  #Honeycomb
        for i in range(1,r+1):
            for j in range(1,c+1):
                if (i % 2 == 0 and j % 3 == 0) or (i % 2 == 1 and j % 3 == 2):
                    mat[i,j] = 1  # fuel
                else:
                    mat[i,j] = 2  #moderator
    return mat

colors = {-1:"#bbbbbb", 1:"#ffcccb", 2:"#cce5ff"}

def plot_lattice(mat, fast_paths, slow_paths, term, mod_sites,
                 rows, cols, title):

    img = np.zeros((*mat.shape,3))
    for k,v in colors.items():
        img[mat==k] = mcolors.to_rgb(v)

    plt.figure(figsize=(7,7))
    plt.imshow(img, origin="lower")
    plt.xticks(np.arange(-0.5, cols+2, 1))
    plt.yticks(np.arange(-0.5, rows+2, 1))
    plt.grid(True)
    plt.tick_params(labelbottom=False,labelleft=False)

    for path in fast_paths:
        for (r1,c1),(r2,c2) in zip(path[:-1], path[1:]):
            plt.arrow(c1,r1,c2-c1,r2-r1,color="red",alpha=0.6,linewidth=0.6)

    for path in slow_paths:
        for (r1,c1),(r2,c2) in zip(path[:-1], path[1:]):
            plt.arrow(c1,r1,c2-c1,r2-r1,color="blue",alpha=0.6,linewidth=0.6)

    for (r,c) in term:
        plt.plot(c,r,'ko',markersize=4)

    for (r,c) in mod_sites:
        plt.plot(c,r,'wo',markersize=4)

    plt.title(title)
    plt.show()

#MAIN
while True:

    #USER INPUT
    rows = int(input("Interior rows: "))
    cols = int(input("Interior cols: "))
    num_neutrons = int(input("Neutrons (from centre): "))
    steps = int(input("Time steps: "))
    config = int(input("Configuration (1=chess, 2=rows, 3=honeycomb): "))

    #Moderation probabilities
    p_mod_mod = float(input("Moderator moderation probability: "))
    p_mod_fuel = float(input("Fuel moderation probability: "))

    #Absorption probabilities
    p_abs_mod = float(input("Moderator absorption probability: "))
    p_abs_fuel = float(input("Fuel absorption probability: "))

    runs = 10

    #Start timer
    total_start_time = time.time()

    material = build_lattice(rows, cols, config)

    neighbors = [(-1,0),(1,0),(0,-1),(0,1),
                 (-1,-1),(-1,1),(1,-1),(1,1)]

    all_fast, all_slow, all_dist = [], [], []
    stats = []

    for run in range(runs):

        run_start = time.time()
        centre = (rows//2+1, cols//2+1)

        neutrons = [{
            "pos": centre,
            "alive": True,
            "slow": False,
            "start": centre
        } for _ in range(num_neutrons)]

        fast_paths = [[] for _ in neutrons]
        slow_paths = [[] for _ in neutrons]
        terminations = []
        mod_sites = []

        fast_count, slow_count, mean_dist = [], [], []

        absorbed = 0
        barrier = 0
        moderated = 0

        for t in range(steps):

            fast_alive = slow_alive = 0
            dists = []

            for i,n in enumerate(neutrons):
                if not n["alive"]:
                    continue

                r,c = n["pos"]
                dr,dc = random.choice(neighbors)
                nr,nc = r+dr,c+dc
                cell = material[nr,nc]

                #Barrier
                if cell == -1:
                    n["alive"] = False
                    barrier += 1
                    terminations.append((nr,nc))
                    continue

                #Absorption
                if cell == 2 and random.random() < p_abs_mod:
                    n["alive"] = False
                    absorbed += 1
                    terminations.append((nr,nc))
                    continue

                if cell == 1 and random.random() < p_abs_fuel:
                    n["alive"] = False
                    absorbed += 1
                    terminations.append((nr,nc))
                    continue

                #Move
                n["pos"] = (nr,nc)

                #Moderation
                if not n["slow"]:
                    if cell == 2 and random.random() < p_mod_mod:
                        n["slow"] = True
                        moderated += 1
                        mod_sites.append((nr,nc))
                    elif cell == 1 and random.random() < p_mod_fuel:
                        n["slow"] = True
                        moderated += 1
                        mod_sites.append((nr,nc))

                if n["slow"]:
                    slow_paths[i].append((nr,nc))
                    slow_alive += 1
                else:
                    fast_paths[i].append((nr,nc))
                    fast_alive += 1

                sr,sc = n["start"]
                dists.append(np.sqrt((nr-sr)**2 + (nc-sc)**2))

            fast_count.append(fast_alive)
            slow_count.append(slow_alive)
            mean_dist.append(np.mean(dists) if dists else 0)

        survivors = sum(n["alive"] for n in neutrons)
        run_time = time.time() - run_start

        stats.append((run_time, survivors, moderated, absorbed, barrier))

        all_fast.append(fast_count)
        all_slow.append(slow_count)
        all_dist.append(mean_dist)

        print(f"\n--- Simulation {run+1} ---")
        print(f"Runtime: {run_time:.2f}s")
        print(f"Survivors: {survivors}")
        print(f"Moderated: {moderated}")
        print(f"Absorbed: {absorbed}")
        print(f"Barrier terminations: {barrier}")

    #AVERAGES
    avg_fast = np.mean(all_fast, axis=0)
    avg_slow = np.mean(all_slow, axis=0)
    avg_dist = np.mean(all_dist, axis=0)
    avg_stats = np.mean(stats, axis=0)

    print("\n=== AVERAGES OVER 10 RUNS ===")
    print(f"Average runtime: {avg_stats[0]:.2f}s")
    print(f"Average survivors: {avg_stats[1]:.2f}")
    print(f"Average moderated: {avg_stats[2]:.2f}")
    print(f"Average absorbed: {avg_stats[3]:.2f}")
    print(f"Average barrier terminations: {avg_stats[4]:.2f}")

    total_runtime = time.time() - total_start_time
    print(f"\nTotal program runtime: {total_runtime:.2f}s")

    #PLOTS
    plt.figure()
    for run in all_dist:
        plt.plot(run, linewidth=0.6, alpha=0.3)
    plt.plot(avg_dist, linewidth=1.5, label="Average")
    plt.xlabel("Time step")
    plt.ylabel("Mean distance")
    plt.legend()
    plt.show()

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
