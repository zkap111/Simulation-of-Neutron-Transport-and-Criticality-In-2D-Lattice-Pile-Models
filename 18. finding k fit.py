import numpy as np
import matplotlib.pyplot as plt
import random
from matplotlib.colors import ListedColormap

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

builders = {
    1: build_chessboard,
    2: build_rows,
    3: build_honeycomb,
}

#SIMULATION

def run_sim(N, steps, start_n, fission_prob, lattice,
            kill_factor=10):

    centre=N//2
    neutrons=[(centre,centre,'fast') for _ in range(start_n)]

    total=[]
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
        total.append(len(neutrons))

    return total,moderated,absorbed,leaked,fissions

#IMPROVED EXPONENTIAL FIT

def compute_k_full_fit(total):

    total=np.array(total,dtype=float)

    if len(total)<20:
        return 1.0,0.0

    start=int(0.2*len(total))
    t=np.arange(len(total))[start:]
    N=total[start:]

    mask=N>0

    if np.sum(mask)<10:
        return 1.0,0.0

    t=t[mask]
    logN=np.log(N[mask])

    slope,intercept=np.polyfit(t,logN,1)

    k_est=np.exp(slope)

    return k_est,intercept

#CRITICAL SEARCH

def find_critical(lattice,N,sims,steps,start_n):

    low,high=0,0.3

    while high-low>1e-5:

        mid=(low+high)/2
        ks=[]

        for _ in range(sims):
            total,_,_,_,_=run_sim(
                N,steps,start_n,mid,lattice
            )
            k_est,_=compute_k_full_fit(total)
            ks.append(k_est)

        k_mean=np.mean(ks)

        if k_mean>1:
            high=mid
        else:
            low=mid

    return mid

#MAIN

N=int(input("Base lattice size for critical search: "))
sims=int(input("Simulations per size: "))
steps=int(input("Timesteps: "))
start_n=int(input("Starting fast neutrons: "))

sizes=[11,15,21,31,41,51,61,71,81,91,101]

for config in [1,2,3]:

    print("\n================================")
    print("Configuration:",config)
    print("================================")

    lattice=builders[config](N)

    cmap=ListedColormap(["#ffcc99","#99ccff"])
    plt.imshow(lattice,cmap=cmap,origin='lower')
    plt.title(f"Configuration {config}")
    plt.axis('off')
    plt.show()

    pcrit=find_critical(lattice,N,sims,steps,start_n)
    print("Critical probability:",pcrit)

    k_vs_size={}

    for size in sizes:

        print("\nRunning size:",size)

        lattice=builders[config](size)

        all_totals=[]
        k_runs=[]

        for i in range(sims):

            total,mod,absorb,leak,fi=run_sim(
                size,steps,start_n,pcrit,lattice
            )

            k_est,_=compute_k_full_fit(total)

            print("Simulation:",i+1,"k:",k_est)

            all_totals.append(np.array(total,dtype=float))
            k_runs.append(k_est)

        k_mean=np.mean(k_runs)
        k_std = np.std(k_runs)
        k_vs_size[size] = (k_mean, k_std)

        max_len=max(len(t) for t in all_totals)
        padded=[np.pad(t,(0,max_len-len(t)),
                       constant_values=np.nan)
                for t in all_totals]

        avg_total=np.nanmean(np.array(padded),axis=0)

        k_avg,intercept_avg=compute_k_full_fit(avg_total)

        t_vals=np.arange(len(avg_total))
        slope=np.log(k_avg)
        fit=np.exp(intercept_avg + slope*t_vals)

        plt.figure()
        plt.plot(avg_total,label="Average")
        plt.title(f"Neutron Count (Size {size})")
        plt.legend()
        plt.show()

        plt.figure()
        plt.plot(avg_total,label="Average")
        plt.plot(fit,label="Exponential fit")
        plt.title(f"Neutron Count (Size {size})")
        plt.legend()
        plt.show()

    plt.figure()
    sizes_list = list(k_vs_size.keys())
    k_means = [k_vs_size[s][0] for s in sizes_list]
    k_stds  = [k_vs_size[s][1] for s in sizes_list]

    plt.errorbar(sizes_list, k_means, yerr=k_stds, fmt='o', capsize=5)
    plt.axhline(1,color='black',linestyle='--')
    plt.title(f"k vs Pile Size (Configuration {config})")
    plt.xlabel("Pile Size")
    plt.ylabel("k")
    plt.show()
