import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import random
from matplotlib.patches import Patch

BARRIER = -1
FUEL = 1
MODERATOR = 2

CELL_COLOURS = {
    BARRIER: "#9e9e9e",
    FUEL: "#ffd9cc",
    MODERATOR: "#d6f0ff"
}

#CONFIGURATIONS
def generate_chessboard(material, rows, cols):
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            if (r + c) % 2 == 0:
                material[r, c] = FUEL
            else:
                material[r, c] = MODERATOR


def generate_alternating_rows(material, rows, cols):
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            if r % 2 == 0:
                material[r, c] = FUEL
            else:
                material[r, c] = MODERATOR


def generate_honeycomb(material, rows, cols):
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):

            if r % 2 == 0:
                fuel = (c % 4 == 2)
            else:
                fuel = (c % 4 == 0)

            if fuel:
                material[r, c] = FUEL
            else:
                material[r, c] = MODERATOR

#LATTICE PLOT
def plot_lattice(material, paths_fast, paths_slow,
                 term_sites, mod_sites,
                 rows, cols, title):

    plt.figure(figsize=(7,7))

    rgb = np.zeros((rows+2, cols+2, 3))
    for k, col in CELL_COLOURS.items():
        rgb[material == k] = mcolors.to_rgb(col)

    plt.imshow(rgb, origin="lower")
    plt.grid(True, color="white", linewidth=0.5)

    for path in paths_fast:
        for (r1,c1),(r2,c2) in zip(path[:-1], path[1:]):
            plt.arrow(c1+0.5,r1+0.5,c2-c1,r2-r1,
                      color="red", head_width=0.2, alpha=0.7)

    for path in paths_slow:
        for (r1,c1),(r2,c2) in zip(path[:-1], path[1:]):
            plt.arrow(c1+0.5,r1+0.5,c2-c1,r2-r1,
                      color="blue", head_width=0.2, alpha=0.7)

    for r,c in term_sites:
        plt.plot(c+0.5,r+0.5,"ko",markersize=5)

    for r,c in mod_sites:
        plt.plot(c+0.5,r+0.5,"wo",markersize=6)

    legend = [
        Patch(facecolor=CELL_COLOURS[FUEL], label="Fuel"),
        Patch(facecolor=CELL_COLOURS[MODERATOR], label="Moderator"),
        Patch(facecolor=CELL_COLOURS[BARRIER], label="Barrier"),
        Patch(facecolor="red", label="Fast neutron"),
        Patch(facecolor="blue", label="Slow neutron"),
        Patch(facecolor="white", label="Moderation"),
        Patch(facecolor="black", label="Termination")
    ]
    plt.legend(handles=legend, fontsize=8)
    plt.title(title)
    plt.show()

def run_single(material, rows, cols, neutrons_initial,
               time_steps,
               p_mod_fuel, p_mod_mod,
               p_abs_fuel, p_abs_mod):

    centre = (rows//2+1, cols//2+1)

    neutrons = []
    paths = []

    for _ in range(neutrons_initial):
        neutrons.append({
            "pos": centre,
            "start": centre,
            "type": "fast",
            "alive": True,
            "moderated": False,
            "moderation_step": None,
            "termination": None,
            "steps": 0
        })
        paths.append([centre])

    neighbours=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    fast_counts, slow_counts, mean_dist = [], [], []
    term_sites, mod_sites = [], []

    for t in range(time_steps):
        fast=slow=0
        dists=[]

        for neutron,path in zip(neutrons,paths):
            if not neutron["alive"]:
                continue

            r,c = neutron["pos"]
            dr,dc = random.choice(neighbours)
            nr,nc = r+dr,c+dc
            path.append((nr,nc))
            neutron["steps"] += 1

            cell = material[nr,nc]

            #Barrier
            if cell == BARRIER:
                neutron["alive"]=False
                neutron["termination"]="barrier"
                term_sites.append((nr,nc))
                continue

            #Absorption
            p_abs = p_abs_fuel if cell==FUEL else p_abs_mod
            if random.random() < p_abs:
                neutron["alive"]=False
                neutron["termination"]="absorption"
                term_sites.append((nr,nc))
                continue

            #Moderation
            if neutron["type"] == "fast":
                p_mod = p_mod_fuel if cell==FUEL else p_mod_mod
                if random.random() < p_mod:
                    neutron["type"]="slow"
                    neutron["moderated"]=True
                    neutron["moderation_step"]=t
                    mod_sites.append((nr,nc))

            neutron["pos"]=(nr,nc)

            sr,sc = neutron["start"]
            dists.append(np.hypot(nr-sr,nc-sc))

            if neutron["type"]=="fast": fast+=1
            else: slow+=1

        fast_counts.append(fast)
        slow_counts.append(slow)
        mean_dist.append(np.mean(dists) if dists else 0)

    return neutrons, paths, fast_counts, slow_counts, mean_dist, term_sites, mod_sites

#MAIN LOOP
while True:

    rows=int(input("Rows: "))
    cols=int(input("Cols: "))
    neutrons_initial=int(input("Neutrons from centre: "))
    time_steps=int(input("Time steps: "))

    print("\nProbabilities (0–1)")
    p_mod_fuel=float(input("Moderation in fuel: "))
    p_mod_mod=float(input("Moderation in moderator: "))
    p_abs_fuel=float(input("Absorption in fuel: "))
    p_abs_mod=float(input("Absorption in moderator: "))

    print("\nConfiguration:")
    print("1 Chessboard")
    print("2 Alternating rows")
    print("3 Honeycomb")
    choice=input("Choice: ")

    material=np.full((rows+2,cols+2),MODERATOR)
    material[0,:]=material[-1,:]=material[:,0]=material[:,-1]=BARRIER

    if choice=="1":
        generate_chessboard(material,rows,cols)
    elif choice=="2":
        generate_alternating_rows(material,rows,cols)
    else:
        generate_honeycomb(material,rows,cols)

    runs=10
    all_fast,all_slow,all_dist=[],[],[]

    for run in range(runs):
        results = run_single(material,rows,cols,neutrons_initial,time_steps,
                             p_mod_fuel,p_mod_mod,p_abs_fuel,p_abs_mod)

        neutrons,paths,fast,slow,dist,term,mod = results

        all_fast.append(fast)
        all_slow.append(slow)
        all_dist.append(dist)

        print(f"\n===== RUN {run+1} =====")
        survivors=terminated=0

        for i,n in enumerate(neutrons):
            print(f"\nNeutron {i+1}")
            print("Path:",paths[i])

            if n["moderated"]:
                print("Moderated at step:",n["moderation_step"])

            if n["alive"]:
                survivors+=1
                print("Status: survived")
            else:
                terminated+=1
                print("Terminated by:",n["termination"])

            print("Steps:",n["steps"])

        print("Survivors:",survivors,"Terminated:",terminated)

    avg_fast=np.mean(all_fast,axis=0)
    avg_slow=np.mean(all_slow,axis=0)
    avg_dist=np.mean(all_dist,axis=0)

    paths_fast=[p for p,n in zip(paths,neutrons) if n["type"]=="fast"]
    paths_slow=[p for p,n in zip(paths,neutrons) if n["type"]=="slow"]

    plot_lattice(material,paths_fast,paths_slow,term,mod,rows,cols,
                 "Neutron paths (last run)")

    plt.figure()
    plt.plot(avg_dist,label="Mean distance")
    plt.legend(); plt.grid(); plt.show()

    plt.figure()
    plt.plot(avg_fast,label="Fast")
    plt.plot(avg_slow,label="Slow")
    plt.legend(); plt.grid(); plt.show()

    if input("\nRun again? (y/n): ").lower()!="y":
        break
