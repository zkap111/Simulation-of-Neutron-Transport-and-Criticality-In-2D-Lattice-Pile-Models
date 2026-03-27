import numpy as np
import matplotlib.pyplot as plt
import random

rows = int(input("Interior rows: "))
cols = int(input("Interior cols: "))
num_neutrons = int(input("Neutrons (from centre): "))
steps = int(input("Time steps: "))
config = int(input("Configuration (1=chess, 2=rows, 3=honeycomb): "))

runs = 10

#LATTICE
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

material = build_lattice(rows, cols, config)

neighbors = [(-1,0),(1,0),(0,-1),(0,1),
             (-1,-1),(-1,1),(1,-1),(1,1)]

centre = (rows//2+1, cols//2+1)

#SIMULATION

def run_sim(p_mod_mod, p_mod_fuel, p_abs_mod, p_abs_fuel):

    all_fast, all_slow, all_dist = [], [], []

    for _ in range(runs):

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

                #Move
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

    avg_fast = np.mean(all_fast, axis=0)
    avg_slow = np.mean(all_slow, axis=0)
    avg_dist = np.mean(all_dist, axis=0)

    return avg_fast, avg_slow, avg_dist

probs = [0.01,0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50]

#absorption = 0
mod_results = []

print("\nRunning moderation sweep...")
for p in probs:
    fast, slow, dist = run_sim(
        p_mod_mod=p,
        p_mod_fuel=p,
        p_abs_mod=0.0,
        p_abs_fuel=0.0
    )
    mod_results.append((fast, slow, dist))

#mean distance
plt.figure()
for (fast, slow, dist), p in zip(mod_results, probs):
    plt.plot(dist, label=f"{int(p*100)}%")
plt.title("Mean distance vs time (Moderation sweep)")
plt.xlabel("Time step")
plt.ylabel("Mean distance")
plt.legend(title="Moderation probability")
plt.show()

#fast/slow counts
plt.figure()
for (fast, slow, _), p in zip(mod_results, probs):
    plt.plot(fast, linestyle="--", alpha=0.8, label=f"Fast {int(p*100)}%")
    plt.plot(slow, linestyle="-", alpha=0.8, label=f"Slow {int(p*100)}%")
plt.title("Fast vs Slow neutrons (Moderation sweep)")
plt.xlabel("Time step")
plt.ylabel("Neutron count")
plt.legend(ncol=2, fontsize=8)
plt.show()

#moderation = 0
abs_results = []

print("\nRunning absorption sweep...")
for p in probs:
    fast, slow, dist = run_sim(
        p_mod_mod=0.0,
        p_mod_fuel=0.0,
        p_abs_mod=p,
        p_abs_fuel=p
    )
    abs_results.append((fast, slow, dist))

#mean distance
plt.figure()
for (fast, slow, dist), p in zip(abs_results, probs):
    plt.plot(dist, label=f"{int(p*100)}%")
plt.title("Mean distance vs time (Absorption sweep)")
plt.xlabel("Time step")
plt.ylabel("Mean distance")
plt.legend(title="Absorption probability")
plt.show()

#total neutron count
plt.figure()
for (fast, slow, _), p in zip(abs_results, probs):
    total = fast + slow
    plt.plot(total, label=f"{int(p*100)}%")
plt.title("Total neutron count vs time (Absorption sweep)")
plt.xlabel("Time step")
plt.ylabel("Total neutrons alive")
plt.legend(title="Absorption probability")
plt.show()
