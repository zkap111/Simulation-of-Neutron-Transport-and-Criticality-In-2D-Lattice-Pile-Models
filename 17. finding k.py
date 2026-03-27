import numpy as np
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

#SIMULATION

def run_sim(N, steps, start_n, fission_prob, lattice,
            kill_factor=2, force_full=False):

    centre=N//2
    neutrons=[(centre,centre,'fast') for _ in range(start_n)]

    fast,slow,total,dist=[],[],[],[]
    moderated=absorbed=leaked=fissions=0

    for step in range(steps):

        if not force_full and len(neutrons)>kill_factor*start_n:
            break

        new=[]
        distances=[]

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
            distances.append(np.hypot(nx-centre,ny-centre))

        neutrons=new

        fast.append(sum(n[2]=='fast' for n in neutrons))
        slow.append(sum(n[2]=='slow' for n in neutrons))
        total.append(len(neutrons))
        dist.append(np.mean(distances) if distances else np.nan)

    k=total[-1]/start_n if total else 0

    return fast,slow,total,dist,moderated,absorbed,leaked,fissions,k

#HELPERS

def pad_and_avg(series):
    L=max(len(s) for s in series)
    padded=[]
    for s in series:
        arr=np.full(L,np.nan)
        arr[:len(s)]=s
        padded.append(arr)
    return np.nanmean(padded,axis=0),padded

def log_slope(total):
    total=np.array(total)
    total=total[total>0]
    if len(total)<20:return 1
    total=total[int(len(total)*0.3):]
    logN=np.log(total)
    t=np.arange(len(logN))
    m,_=np.polyfit(t,logN,1)
    return m

def find_critical(lattice,N,sims,steps,start_n):

    low,high=0,0.2
    best=None
    best_slope=1e9

    search_start=time.time()

    while high-low>1e-6:
        mid=(low+high)/2
        slopes=[]

        for i in range(sims):
            print("Testing fission probability:",mid)
            _,_,tot,_,*_=run_sim(N,steps,start_n,mid,lattice)
            slopes.append(log_slope(tot))

        s=np.mean(slopes)

        if abs(s)<best_slope:
            best_slope=abs(s)
            best=mid

        if s>0: high=mid
        else: low=mid

    print("Critical search runtime:",time.time()-search_start)
    return best

#MAIN

while True:

    N=int(input("Lattice size: "))
    config=int(input(
    "Configuration:\n"
    "1 Chessboard (1x1)\n"
    "2 Alternating Rows\n"
    "3 Honeycomb\n"
    "Choice: "
))

    sims=int(input("Simulations per probability: "))
    steps=int(input("Timesteps: "))
    start_n=int(input("Starting fast neutrons: "))

    builders = {
        1: build_chessboard,
        2: build_rows,
        3: build_honeycomb,
    }

    lattice=builders[config](N)
    cmap=ListedColormap(["#ffcc99","#99ccff"])
    plt.imshow(lattice,cmap=cmap,origin='lower')
    plt.axis('off')
    plt.title("Lattice Preview")
    plt.show()

    total_loop_start=time.time()

    pcrit=find_critical(lattice,N,sims,steps,start_n)
    print("Critical probability:",pcrit)

    sizes=[11,15,21,31,41,51,61,71,81,91,101]

    cmap=get_cmap("coolwarm")
    size_totals={}

    for idx,size in enumerate(sizes):

        print("Running size:",size)

        lattice=builders[config](size)

        f,s,t,_,m,a,l,fi,k=run_sim(
            size,steps,start_n,pcrit,lattice,
            kill_factor=10
        )

        print("Size:",size)
        print("Fissions:",fi)
        print("Absorbed:",a)
        print("Leaked:",l)
        print("Moderated:",m)
        print("Surviving:",t[-1] if t else 0)
        print("k:",k)

        size_totals[size]=t

    #SIZE COMPARISON

    plt.figure()
    for i,size in enumerate(sizes):
        color=cmap(i/(len(sizes)-1))
        plt.plot(size_totals[size],
                 color=color,
                 label=str(size))
    plt.title("Pile Size Comparison (lin-lin)")
    plt.legend()
    plt.show()

    plt.figure()
    for i,size in enumerate(sizes):
        color=cmap(i/(len(sizes)-1))
        plt.plot(size_totals[size],
                 color=color,
                 label=str(size))
    plt.yscale('log')
    plt.title("Pile Size Comparison (log-lin)")
    plt.legend()
    plt.show()

    print("Total runtime:",time.time()-total_loop_start)

    if input("Run again? (y/n): ").lower()!='y':
        break
