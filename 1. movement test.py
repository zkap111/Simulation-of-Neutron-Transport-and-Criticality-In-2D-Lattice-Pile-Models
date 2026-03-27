import numpy as np
import matplotlib.pyplot as plt
import random

def plot_lattice_with_paths(array1, paths_to_plot, rows, cols, title, colours, label_steps=False):
    plt.figure(figsize=(7, 7))

    plt.imshow(array1 != -1, cmap="gray", origin="lower")

    plt.xticks(np.arange(-0.5, cols + 2, 1))
    plt.yticks(np.arange(-0.5, rows + 2, 1))
    plt.grid(True)
    plt.tick_params(labelbottom=False, labelleft=False)

    for r in range(rows + 2):
        for c in range(cols + 2):
            cell_colour = "red" if array1[r, c] == -1 else "black"
            plt.text(
                c, r, f"({r},{c})",
                ha="center", va="center",
                fontsize=6,
                color=cell_colour,
                alpha=0.6
            )

    for i, path in enumerate(paths_to_plot):
        colour = colours[i % len(colours)]

        for j in range(len(path) - 1):
            (r1, c1), (r2, c2) = path[j], path[j + 1]

            if array1[r2, c2] == -1:
                plt.plot(c2, r2, 'o', color=colour)
                break

            plt.arrow(
                c1, r1,
                c2 - c1, r2 - r1,
                head_width=0.2,
                length_includes_head=True,
                color=colour,
                alpha=0.8
            )

            if label_steps:
                mid_x = (c1 + c2) / 2
                mid_y = (r1 + r2) / 2
                plt.text(
                    mid_x, mid_y,
                    str(j + 1),
                    fontsize=8,
                    color=colour,
                    ha="center",
                    va="center",
                    bbox=dict(
                        facecolor="white",
                        alpha=0.7,
                        edgecolor="none",
                        pad=0.4
                    )
                )

    plt.title(title)
    plt.show()

while True:

    rows = int(input("\nEnter number of interior rows: "))
    cols = int(input("Enter number of interior columns: "))
    num_neutrons = int(input("Enter number of neutrons: "))
    time_steps = int(input("Enter number of time steps: "))

    array1 = np.zeros((rows + 2, cols + 2), dtype=int)
    array2 = np.zeros_like(array1)

    array1[0, :] = -1
    array1[-1, :] = -1
    array1[:, 0] = -1
    array1[:, -1] = -1

    centre = (rows // 2 + 1, cols // 2 + 1)

    neutrons = []
    paths = []

    for _ in range(num_neutrons):
        neutrons.append({"pos": centre, "alive": True})
        paths.append([centre])

    array1[centre] = num_neutrons

    neighbours = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    alive_counts = []
    mean_distances = []
    rms_distances = []

    barrier_terminations = 0

    for t in range(time_steps):
        array2[:] = array1
        array2[array2 > 0] = 0

        for i, neutron in enumerate(neutrons):
            if not neutron["alive"]:
                continue

            r, c = neutron["pos"]
            dr, dc = random.choice(neighbours)
            new_r, new_c = r + dr, c + dc

            paths[i].append((new_r, new_c))

            if array1[new_r, new_c] == -1:
                neutron["alive"] = False
                barrier_terminations += 1
            else:
                neutron["pos"] = (new_r, new_c)
                array2[new_r, new_c] += 1

        array1[:] = array2

        alive_positions = [
            neutron["pos"] for neutron in neutrons if neutron["alive"]
        ]

        alive_counts.append(len(alive_positions))

        if alive_positions:
            distances = [
                np.sqrt((r - centre[0])**2 + (c - centre[1])**2)
                for r, c in alive_positions
            ]
            mean_distances.append(np.mean(distances))
            rms_distances.append(np.sqrt(np.mean(np.square(distances))))
        else:
            mean_distances.append(0.0)
            rms_distances.append(0.0)

    for i, path in enumerate(paths):
        print(f"\nNeutron {i + 1}:")
        print("Path:", path)
        print("Terminated after", len(path) - 1, "time steps")

    print("\nInitial neutrons:", num_neutrons)
    print("Neutrons terminated by barrier:", barrier_terminations)
    print("Surviving neutrons:", num_neutrons - barrier_terminations)
    print("Final mean distance:", mean_distances[-1])
    print("Final RMS distance:", rms_distances[-1])

    colours = plt.cm.tab10.colors

    plot_lattice_with_paths(
        array1,
        paths,
        rows,
        cols,
        "All Neutron Paths",
        colours,
        label_steps=False
    )

    for i, path in enumerate(paths):
        plot_lattice_with_paths(
            array1,
            [path],
            rows,
            cols,
            f"Neutron {i + 1} Path (Arrow Labels = Time Step)",
            [colours[i % len(colours)]],
            label_steps=True
        )

    plt.figure()
    plt.plot(alive_counts, marker='o')
    plt.xlabel("Time step")
    plt.ylabel("Alive neutrons")
    plt.title("Alive Neutrons vs Time")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(mean_distances, marker='o', label="Mean distance")
    plt.plot(rms_distances, marker='s', label="RMS distance")
    plt.xlabel("Time step")
    plt.ylabel("Distance from start")
    plt.title("Mean and RMS Neutron Distance vs Time")
    plt.legend()
    plt.grid(True)
    plt.show()

    rerun = input("\nRun another simulation? (y/n): ").strip().lower()
    if rerun != "y":
        break
