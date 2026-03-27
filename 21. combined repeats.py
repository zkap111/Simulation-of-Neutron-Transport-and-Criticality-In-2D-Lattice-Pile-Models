import numpy as np
import matplotlib.pyplot as plt
import random
import time
from matplotlib.colors import ListedColormap
from matplotlib.cm import get_cmap

#PHYSICS CONSTANTS

MODERATOR_MOD_PROB = 0.15
FUEL_MOD_PROB = 0.0
ABSORB_PROB = 0.01
FISSION_NEUTRONS = 2.5

MOVES = [(dx, dy) for dx in [-1,0,1]
                     for dy in [-1,0,1]
                     if not (dx==0 and dy==0)]

#LATTICE BUILDERS

def build_chessboard(N):
    return np.fromfunction(lambda i,j:(i+j)%2,(N,N)).astype(int)

def build_rows(N):
    grid=np.zeros((N,N))
    for j in range(N):
        grid[:,j]=j%2
    return grid.astype(int)

def build_honeycomb(N):
    grid=np.ones((N,N))
    for i in range(N):
        for j in range(N):
            if (i%4==0 and j%4==0) or (i%4==2 and j%4==2):
                grid[i,j]=0
    return grid.astype(int)

configs = {
    1: ("Chessboard", build_chessboard),
    2: ("Alternating Rows", build_rows),
    3: ("Honeycomb", build_honeycomb)
}

#SIMULATION

def run_sim(N, steps, start_n, fission_prob, lattice, kill_factor=10):
    centre=N//2
    neutrons=[(centre,centre,'fast') for _ in range(start_n)]

    fast, slow, total = [], [], []
    moderated=absorbed=leaked=fissions=0

    for step in range(steps):

        if len(neutrons)>kill_factor*start_n:
            break

        new=[]

        for x,y,state in neutrons:

            dx,dy=random.choice(MOVES)
            nx,ny=x+dx,y+dy

            if not (0<=nx<N and 0<=ny<N):
                leaked+=1
                continue

            cell=lattice[nx,ny]

            if random.random()<ABSORB_PROB:
                absorbed+=1
                continue

            if state=='slow' and cell==0:
                if random.random()<fission_prob:
                    fissions+=1
                    for _ in range(int(round(FISSION_NEUTRONS))):
                        new.append((nx,ny,'fast'))
                    continue

            if state=='fast':
                mod_prob=MODERATOR_MOD_PROB if cell==1 else FUEL_MOD_PROB
                if random.random()<mod_prob:
                    state='slow'
                    moderated+=1

            new.append((nx,ny,state))

        neutrons=new

        fast.append(sum(n[2]=='fast' for n in neutrons))
        slow.append(sum(n[2]=='slow' for n in neutrons))
        total.append(len(neutrons))

    k=total[-1]/start_n if total else 0

    return fast, slow, total, moderated, absorbed, leaked, fissions, k

#HELPERS

def pad_and_stack(series_list):
    max_len = max(len(s) for s in series_list)
    stacked = []
    for s in series_list:
        arr = np.full(max_len, np.nan)
        arr[:len(s)] = s
        stacked.append(arr)
    return np.array(stacked)

def compute_k(total):
    total=np.array(total,dtype=float)
    if len(total)<20: return 1.0
    start=int(0.2*len(total))
    t=np.arange(len(total))[start:]
    N=total[start:]
    mask=N>0
    if np.sum(mask)<10: return 1.0
    slope,_=np.polyfit(t[mask],np.log(N[mask]),1)
    return np.exp(slope)

#CRITICAL SEARCH

def find_critical(lattice, N, sims, steps, start_n, repeats=3):

    results = []

    for r in range(repeats):

        low, high = 0, 0.3

        while high - low > 1e-5:
            mid = (low + high) / 2
            ks = []

            for _ in range(sims):
                _, _, total, *_ = run_sim(N, steps, start_n, mid, lattice)
                ks.append(compute_k(total))

            if np.mean(ks) > 1:
                high = mid
            else:
                low = mid

        results.append(mid)
        print(f"  Critical search repeat {r+1}: {mid}")

    return np.mean(results), np.std(results)

#PLOTTING

def plot_fast_slow(fast_list, slow_list, label):
    fast_stack = pad_and_stack(fast_list)
    slow_stack = pad_and_stack(slow_list)

    mean_fast = np.nanmean(fast_stack, axis=0)
    std_fast = np.nanstd(fast_stack, axis=0)

    mean_slow = np.nanmean(slow_stack, axis=0)
    std_slow = np.nanstd(slow_stack, axis=0)

    t = np.arange(len(mean_fast))

    plt.figure()
    plt.plot(t, mean_fast, color='red', label='Fast')
    plt.fill_between(t, mean_fast-std_fast, mean_fast+std_fast, color='red', alpha=0.2)

    plt.plot(t, mean_slow, color='blue', label='Slow')
    plt.fill_between(t, mean_slow-std_slow, mean_slow+std_slow, color='blue', alpha=0.2)

    plt.title(label)
    plt.xlabel("Time")
    plt.ylabel("Neutrons")
    plt.legend()
    plt.show()

def plot_total(total_list, label):
    stack = pad_and_stack(total_list)
    mean = np.nanmean(stack, axis=0)
    std = np.nanstd(stack, axis=0)

    t = np.arange(len(mean))

    plt.figure()
    plt.plot(t, mean, color='black')
    plt.fill_between(t, mean-std, mean+std, color='black', alpha=0.2)

    plt.title(label)
    plt.xlabel("Time")
    plt.ylabel("Total neutrons")
    plt.show()

#MAIN

sizes=[11,15,21,31,41,51,61,71,81,91,101]

sims=int(input("Simulations per probability: "))
steps=int(input("Timesteps: "))
start_n=int(input("Starting fast neutrons: "))

for config_id,(name,builder) in configs.items():

    print("\n=== Configuration:",name,"===")

    critical_probs=[]
    critical_errs=[]
    all_totals={}

    for size in sizes:

        print("\n-- Size:",size,"--")

        lattice=builder(size)

        if size==sizes[0]:
            cmap=ListedColormap(["#ffcc99","#99ccff"])
            plt.imshow(lattice,cmap=cmap,origin='lower')
            plt.title(name)
            plt.axis('off')
            plt.show()

        pcrit, perr = find_critical(lattice,size,sims,steps,start_n)

        print("Critical probability:",pcrit)
        print("Uncertainty:",perr)

        critical_probs.append(pcrit)
        critical_errs.append(perr)

        fast_runs=[]
        slow_runs=[]
        total_runs=[]

        for i in range(sims):
            print(" Simulation:",i+1)

            f,s,t,m,a,l,fi,k=run_sim(size,steps,start_n,pcrit,lattice)

            fast_runs.append(f)
            slow_runs.append(s)
            total_runs.append(t)

        all_totals[size]=total_runs

        plot_fast_slow(fast_runs,slow_runs,f"{name} Size {size}")
        plot_total(total_runs,f"{name} Size {size}")

#CRITICAL PROBABILITY VS SIZE

    plt.figure()
    plt.errorbar(sizes,critical_probs,yerr=critical_errs,
                 fmt='o-',capsize=5)
    plt.xlabel("Pile size")
    plt.ylabel("Critical probability")
    plt.title(f"Critical Probability vs Size ({name})")
    plt.grid(True)
    plt.show()

#TOTAL NEUTRONS VS TIME

    plt.figure()
    cmap=get_cmap("coolwarm")

    for i,size in enumerate(sizes):
        stack=pad_and_stack(all_totals[size])
        mean=np.nanmean(stack,axis=0)

        color=cmap(i/(len(sizes)-1))
        plt.plot(mean,color=color,label=str(size))

    plt.xlabel("Time")
    plt.ylabel("Total neutrons")
    plt.title(f"Total Neutrons vs Time ({name})")
    plt.legend(title="Size")
    plt.show()
#this is the final version of the code used. To see all of the code used, go to https://github.com/zkap111/Simulation-of-Neutron-Transport-and-Criticality-In-2D-Lattice-Pile-Models
