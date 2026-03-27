import numpy as np
import matplotlib.pyplot as plt
import random
import time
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
    grid = np.zeros((N,N), dtype=int)
    for x in range(N):
        for y in range(N):
            grid[x,y] = 0 if (x+y)%2==0 else 1
    return grid

def build_rows(N):
    grid = np.zeros((N,N), dtype=int)
    for y in range(N):
        grid[:,y] = 0 if y%2==0 else 1
    return grid

def build_honeycomb(N):
    grid = np.ones((N,N), dtype=int)
    for i in range(N):
        for j in range(N):
            if (i%4==0 and j%4==0) or (i%4==2 and j%4==2):
                grid[i,j]=0
    return grid

#SIMULATION CORE

def run_sim(N, steps, start_n, fission_prob, lattice, force_full=False):

    centre = N//2
    neutrons = [(centre, centre, 'fast') for _ in range(start_n)]

    fast, slow, total, dist = [], [], [], []
    moderated = absorbed = leaked = fissions = 0

    for step in range(steps):

        if not force_full and len(neutrons) > 2*start_n:
            break

        new = []
        distances = []

        for x,y,state in neutrons:
            dx,dy = random.choice(MOVES)
            nx,ny = x+dx, y+dy

            if not (0<=nx<N and 0<=ny<N):
                leaked += 1
                continue

            cell = lattice[nx,ny]

            if random.random() < ABSORB_PROB:
                absorbed += 1
                continue

            # fission
            if state=='slow' and cell==0:
                if random.random()<fission_prob:
                    fissions += 1
                    for _ in range(int(round(FISSION_NEUTRONS))):
                        new.append((nx,ny,'fast'))
                    continue

            # moderation
            if state=='fast':
                mod_prob = MODERATOR_MOD_PROB if cell==1 else FUEL_MOD_PROB
                if random.random()<mod_prob:
                    state='slow'
                    moderated += 1

            new.append((nx,ny,state))
            distances.append(np.hypot(nx-centre, ny-centre))

        neutrons=new

        fast.append(sum(n[2]=='fast' for n in neutrons))
        slow.append(sum(n[2]=='slow' for n in neutrons))
        total.append(len(neutrons))
        dist.append(np.mean(distances) if distances else np.nan)

    k = total[-1]/start_n if total else 0

    return fast, slow, total, dist, moderated, absorbed, leaked, fissions, k

def pad_and_avg(series):
    L=max(len(s) for s in series)
    pads=[]
    for s in series:
        arr=np.full(L,np.nan)
        arr[:len(s)]=s
        pads.append(arr)
    return np.nanmean(pads,axis=0), pads

def log_slope(total):
    total=np.array(total)
    total=total[total>0]
    if len(total)<20: return 1
    total=total[int(len(total)*0.3):]
    logN=np.log(total)
    t=np.arange(len(logN))
    m,_=np.polyfit(t,logN,1)
    return m

#CRITICALITY SEARCH

def find_critical(lattice, N, sims, steps, start_n):

    low, high = 0.0, 0.2
    best=None
    best_slope=1e9

    while high-low>1e-6:
        mid=(low+high)/2
        slopes=[]
        for i in range(sims):
            print("Testing fission probability:", mid)
            _,_,tot,_,*_=run_sim(N,steps,start_n,mid,lattice)
            slopes.append(log_slope(tot))

        s=np.mean(slopes)
        if abs(s)<best_slope:
            best_slope=abs(s)
            best=mid

        if s>0: high=mid
        else: low=mid

    return best

#PLOTTING

def make_plots(label, prob, fast_pad, slow_pad, total_pad, dist_pad):

    avg_fast,_=pad_and_avg(fast_pad)
    avg_slow,_=pad_and_avg(slow_pad)
    avg_total,_=pad_and_avg(total_pad)
    avg_dist,_=pad_and_avg(dist_pad)

    t=np.arange(len(avg_dist))
    sqrt_ref=np.sqrt(t)

    #mean distance lin
    plt.figure()
    for d in dist_pad: plt.plot(d,color='gray',alpha=0.2)
    plt.plot(avg_dist,lw=2)
    plt.plot(sqrt_ref,'--')
    plt.title(f"{label} Mean Distance (p={prob})")
    plt.show()

    #log-lin
    plt.figure()
    for d in dist_pad: plt.semilogy(d,color='gray',alpha=0.2)
    plt.semilogy(avg_dist,lw=2)
    plt.semilogy(sqrt_ref,'--')
    plt.title(f"{label} Mean Distance Log (p={prob})")
    plt.show()

    #total
    plt.figure()
    for tseries in total_pad: plt.plot(tseries,color='black',alpha=0.2)
    plt.plot(avg_total,color='black',lw=2)
    plt.title(f"{label} Total Neutrons (p={prob})")
    plt.show()

    #fast slow
    plt.figure()
    for f in fast_pad: plt.plot(f,color='red',alpha=0.2)
    for s in slow_pad: plt.plot(s,color='blue',alpha=0.2)
    plt.plot(avg_fast,color='red',lw=2)
    plt.plot(avg_slow,color='blue',lw=2)
    plt.title(f"{label} Fast/Slow (p={prob})")
    plt.show()

#MAIN

while True:

    N=int(input("Lattice size: "))
    config=int(input("Configuration (1 chessboard, 2 rows, 3 honeycomb): "))
    sims=int(input("Simulations per probability: "))
    steps=int(input("Timesteps: "))
    start_n=int(input("Starting fast neutrons: "))

    if config==1: lattice=build_chessboard(N)
    elif config==2: lattice=build_rows(N)
    else: lattice=build_honeycomb(N)

    cmap=ListedColormap(["#ffb347","#87cefa"])
    plt.imshow(lattice,cmap=cmap,origin='lower')
    plt.title("Lattice Preview")
    plt.axis('off')
    plt.show()

    loop_start=time.time()

    crit_start=time.time()
    pcrit=find_critical(lattice,N,sims,steps,start_n)
    crit_runtime=time.time()-crit_start

    print("\nCritical probability =",pcrit)
    print("Critical search runtime =",crit_runtime)

    regimes={
        "Subcritical": pcrit*0.9,
        "Critical": pcrit,
        "Supercritical": pcrit*1.1
    }

    for name,p in regimes.items():

        fast_runs=[]
        slow_runs=[]
        total_runs=[]
        dist_runs=[]
        stats=[]

        for i in range(sims):
            print(f"{name} run, fission probability:",p)

            f,s,t,d,m,a,l,fi,k=run_sim(
                N,steps,start_n,p,lattice,
                force_full=(name=="Supercritical")
            )

            fast_runs.append(f)
            slow_runs.append(s)
            total_runs.append(t)
            dist_runs.append(d)
            stats.append((m,a,l,fi,k))

        make_plots(name,p,fast_runs,slow_runs,total_runs,dist_runs)

        avg=np.mean(stats,axis=0)
        print(f"\n{name} averages:")
        print("Moderated:",avg[0])
        print("Absorbed:",avg[1])
        print("Leaked:",avg[2])
        print("Fissions:",avg[3])
        print("k-effective:",avg[4])

    print("\nTotal iteration runtime:",time.time()-loop_start)

    if input("\nRun again? (y/n): ").lower()!='y':
        break
