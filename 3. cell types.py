import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import random
from matplotlib.patches import Patch

# =============================
# CELL TYPES
# =============================
BARRIER = -1
FUEL = 1
MODERATOR = 2

CELL_COLOURS = {
    BARRIER: "#555555",
    FUEL: "#ffd6cc",
    MODERATOR: "#ccf2ff",
}

def generate_chessboard(material, rows, cols):
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            if (r + c) % 5 == 0:
                material[r, c] = FUEL
            else:
                material[r, c] = MODERATOR


def generate_alternating_rows(material, rows, cols):
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            if r % 5 == 0 and c % 4 == 0:
                material[r, c] = FUEL
            else:
                material[r, c] = MODERATOR


def generate_honeycomb(material, rows, cols):
    """
    True hexagonal (brick-wall) honeycomb projection.
    Fuel occupies hex vertices.
    """
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):

            offset = r % 2

            if r % 4 == 1 and (c + offset) % 4 == 1:
                material[r, c] = FUEL

            else:
                material[r, c] = MODERATOR

# PLOTTING
def plot_lattice(material, paths_fast, paths_slow,
                 termination_sites, moderation_sites,
                 rows, cols, title):

    plt.figure(figsize=(7, 7))

    colour_map = np.zeros((*material.shape, 3))
    for key, col in CELL_COLOURS.items():
        colour_map[material == key] = mcolors.to_rgb(col)

    plt.imshow(colour_map, origin="lower")

    plt.xticks(np.arange(-0.5, cols + 2, 1))
    plt.yticks(np.arange(-0.5, rows + 2, 1))
    plt.grid(True)
    plt.tick_params(labelbottom=False, labelleft=False)

    for path in paths_fast:
        for (r1, c1), (r2, c2) in zip(path[:-1], path[1:]):
            plt.arrow(c1, r1, c2-c1, r2-r1,
                      color="red", head_width=0.2, alpha=0.8)

    for path in paths_slow:
        for (r1, c1), (r2, c2) in zip(path[:-1], path[1:]):
            plt.arrow(c1, r1, c2-c1, r2-r1,
                      color="blue", head_width=0.2, alpha=0.8)

    for r, c in termination_sites:
        plt.plot(c, r, "ko", markersize=5)

    for r, c in moderation_sites:
        plt.plot(c, r, "wo", markersize=6)

    legend = [
        Patch(facecolor=CELL_COLOURS[FUEL], label="Fuel"),
        Patch(facecolor=CELL_COLOURS[MODERATOR], label="Moderator"),
        Patch(facecolor=CELL_COLOURS[CONTROL], label="Control rod"),
        Patch(facecolor=CELL_COLOURS[BARRIER], label="Barrier"),
        Patch(facecolor="red", label="Fast neutron"),
        Patch(facecolor="blue", label="Slow neutron"),
        Patch(facecolor="white", label="Moderation event"),
        Patch(facecolor="black", label="Termination")
    ]

    plt.legend(handles=legend, fontsize=8)
    plt.title(title)
    plt.show()

#MAIN LOOP
while True:

    rows = int(input("\nInterior rows: "))
    cols = int(input("Interior cols: "))
    neutrons_per_fuel = int(input("Neutrons per fuel cell: "))
    time_steps = int(input("Time steps: "))
    p_moderate = float(input("Probability of moderation: "))
    p_absorb = float(input("Probability of control absorption: "))

    print("\nConfiguration:")
    print("1 - Chessboard")
    print("2 - Alternating rows")
    print("3 - Honeycomb")
    choice = input("Choice: ")

    material = np.full((rows+2, cols+2), MODERATOR)
    material[0,:] = material[-1,:] = material[:,0] = material[:,-1] = BARRIER

    if choice == "1":
        generate_chessboard(material, rows, cols)
    elif choice == "2":
        generate_alternating_rows(material, rows, cols)
    else:
        generate_honeycomb(material, rows, cols)

    neutrons, paths = [], []

    for r in range(1, rows+1):
        for c in range(1, cols+1):
            if material[r,c] == FUEL:
                for _ in range(neutrons_per_fuel):
                    neutrons.append({
                        "pos": (r,c),
                        "start": (r,c),
                        "type": "fast",
                        "alive": True,
                        "moderated": False,
                        "moderation_step": None,
                        "termination": None,
                        "steps": 0
                    })
                    paths.append([(r,c)])

    neighbours = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    fast_counts, slow_counts, mean_dist = [], [], []
    termination_sites, moderation_sites = [], []

    for t in range(time_steps):
        fast, slow = 0, 0
        dists = []

        for neutron, path in zip(neutrons, paths):
            if not neutron["alive"]:
                continue

            r,c = neutron["pos"]
            dr,dc = random.choice(neighbours)
            nr,nc = r+dr, c+dc
            path.append((nr,nc))
            neutron["steps"] += 1

            if material[nr,nc] == BARRIER:
                neutron["alive"] = False
                neutron["termination"] = "barrier"
                termination_sites.append((nr,nc))
                continue

            if material[nr,nc] == CONTROL and random.random() < p_absorb:
                neutron["alive"] = False
                neutron["termination"] = "control"
                termination_sites.append((nr,nc))
                continue

            if neutron["type"] == "fast" and material[nr,nc] == MODERATOR:
                if random.random() < p_moderate:
                    neutron["type"] = "slow"
                    neutron["moderated"] = True
                    neutron["moderation_step"] = t
                    moderation_sites.append((nr,nc))

            neutron["pos"] = (nr,nc)

            sr,sc = neutron["start"]
            dists.append(np.hypot(nr-sr, nc-sc))

            if neutron["type"] == "fast":
                fast += 1
            else:
                slow += 1

        fast_counts.append(fast)
        slow_counts.append(slow)
        mean_dist.append(np.mean(dists) if dists else 0)

    # OUTPUTS
    survivors = 0
    terminated = 0

    for i,n in enumerate(neutrons):
        print(f"\nNeutron {i+1}")
        print("Path:", paths[i])
        print("Final type:", n["type"])
        if n["moderated"]:
            print("Moderated at step:", n["moderation_step"])
        if n["alive"]:
            print("Status: survived")
            survivors += 1
        else:
            print("Status: terminated by", n["termination"])
            terminated += 1
        print("Steps survived:", n["steps"])

    print("\nSUMMARY")
    print("Total neutrons:", len(neutrons))
    print("Survived:", survivors)
    print("Terminated:", terminated)

    paths_fast = [p for p,n in zip(paths,neutrons) if n["type"]=="fast"]
    paths_slow = [p for p,n in zip(paths,neutrons) if n["type"]=="slow"]

    plot_lattice(material, paths_fast, paths_slow,
                 termination_sites, moderation_sites,
                 rows, cols,
                 "Neutron paths with moderation and termination")

    plt.figure()
    plt.plot(mean_dist, label="Mean distance")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(fast_counts, label="Fast")
    plt.plot(slow_counts, label="Slow")
    plt.legend()
    plt.grid(True)
    plt.show()

    if input("\nRun again? (y/n): ").lower() != "y":
        break
