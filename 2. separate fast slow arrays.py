import numpy as np
import matplotlib.pyplot as plt
import random

def plot_fast_slow_paths(barrier_array, fast_paths, slow_paths, rows, cols):
    plt.figure(figsize=(7, 7))

    plt.imshow(barrier_array != -1, cmap="gray", origin="lower")

    plt.xticks(np.arange(-0.5, cols + 2, 1))
    plt.yticks(np.arange(-0.5, rows + 2, 1))
    plt.grid(True)
    plt.tick_params(labelbottom=False, labelleft=False)

    for r in range(rows + 2):
        for c in range(cols + 2):
            cell_colour = "red" if barrier_array[r, c] == -1 else "black"
            plt.text(
                c, r, f"({r},{c})",
                ha="center", va="center",
                fontsize=6,
                color=cell_colour,
                alpha=0.5
            )

    for path in fast_paths:
        for i in range(len(path) - 1):
            (r1, c1), (r2, c2) = path[i], path[i + 1]

            if barrier_array[r2, c2] == -1:
                plt.plot(c2, r2, 'o', color="blue")
                break

            plt.arrow(
                c1, r1,
                c2 - c1, r2 - r1,
                head_width=0.2,
                length_includes_head=True,
                color="blue",
                alpha=0.7
            )

    for path in slow_paths:
        for i in range(len(path) - 1):
            (r1, c1), (r2, c2) = path[i], path[i + 1]

            if barrier_array[r2, c2] == -1:
                plt.plot(c2, r2, 'o', color="orange")
                break

            plt.arrow(
                c1, r1,
                c2 - c1, r2 - r1,
                head_width=0.2,
                length_includes_head=True,
                color="orange",
                alpha=0.7
            )

    plt.title("Fast (blue) and Slow (orange) Neutron Paths")
    plt.show()

# MAIN
while True:
    rows = int(input("\nEnter number of interior rows: "))
    cols = int(input("Enter number of interior columns: "))
    num_neutrons = int(input("Enter number of neutrons: "))
    time_steps = int(input("Enter number of time steps: "))
    p_moderate = float(input("Probability per step of fast → slow: "))

    fast_array = np.zeros((rows + 2, cols + 2), dtype=int)
    slow_array = np.zeros_like(fast_array)

    fast_array[0, :] = -1
    fast_array[-1, :] = -1
    fast_array[:, 0] = -1
    fast_array[:, -1] = -1

    slow_array[:] = fast_array

    centre = (rows // 2 + 1, cols // 2 + 1)

    neutrons = []
    paths = []

    for _ in range(num_neutrons):
        neutrons.append({
            "pos": centre,
            "alive": True,
            "type": "fast"
        })
        paths.append([centre])

    fast_array[centre] = num_neutrons

    neighbours = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    alive_counts = []
    fast_counts = []
    slow_counts = []

    mean_distances = []
    rms_distances = []

    barrier_terminations = 0

    for t in range(time_steps):

        fast_next = fast_array.copy()
        slow_next = slow_array.copy()

        fast_next[fast_next > 0] = 0
        slow_next[slow_next > 0] = 0

        for i, neutron in enumerate(neutrons):
            if not neutron["alive"]:
                continue

            #Moderation
            if neutron["type"] == "fast" and random.random() < p_moderate:
                neutron["type"] = "slow"

            r, c = neutron["pos"]
            dr, dc = random.choice(neighbours)
            new_r, new_c = r + dr, c + dc

            paths[i].append((new_r, new_c))

            if fast_array[new_r, new_c] == -1:
                neutron["alive"] = False
                barrier_terminations += 1
                continue

            neutron["pos"] = (new_r, new_c)

            if neutron["type"] == "fast":
                fast_next[new_r, new_c] += 1
            else:
                slow_next[new_r, new_c] += 1

        fast_array[:] = fast_next
        slow_array[:] = slow_next

        alive_neutrons = [n for n in neutrons if n["alive"]]

        alive_counts.append(len(alive_neutrons))
        fast_counts.append(sum(1 for n in alive_neutrons if n["type"] == "fast"))
        slow_counts.append(sum(1 for n in alive_neutrons if n["type"] == "slow"))

        if alive_neutrons:
            distances = [
                np.sqrt((n["pos"][0] - centre[0])**2 +
                        (n["pos"][1] - centre[1])**2)
                for n in alive_neutrons
            ]
            mean_distances.append(np.mean(distances))
            rms_distances.append(np.sqrt(np.mean(np.square(distances))))
        else:
            mean_distances.append(0.0)
            rms_distances.append(0.0)

    fast_paths = []
    slow_paths = []

    for neutron, path in zip(neutrons, paths):
        if neutron["type"] == "fast":
            fast_paths.append(path)
        else:
            slow_paths.append(path)

    #VISUALS
    plot_fast_slow_paths(
        fast_array,
        fast_paths,
        slow_paths,
        rows,
        cols
    )

    plt.figure()
    plt.plot(alive_counts, label="Total")
    plt.plot(fast_counts, label="Fast")
    plt.plot(slow_counts, label="Slow")
    plt.xlabel("Time step")
    plt.ylabel("Neutron count")
    plt.title("Neutron Populations vs Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(mean_distances, label="Mean distance")
    plt.plot(rms_distances, label="RMS distance")
    plt.xlabel("Time step")
    plt.ylabel("Distance from start")
    plt.title("Mean and RMS Distance vs Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    rerun = input("\nRun another simulation? (y/n): ").strip().lower()
    if rerun != "y":
        break
