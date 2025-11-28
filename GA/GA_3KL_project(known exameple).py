import random
import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# -----------------------------
# Parameters
num_cities = 15
generations = 200
elitism = True

# 15 Cities – coordinates مشابهة لأشهر مسائل TSP
cities = np.array([
    [60, 200],   # 0
    [180, 200],  # 1
    [80, 180],   # 2
    [140, 180],  # 3
    [20, 160],   # 4
    [100, 160],  # 5
    [200, 160],  # 6
    [140, 140],  # 7
    [40, 120],   # 8
    [100, 120],  # 9
    [180, 100],  # 10
    [60, 80],    # 11
    [120, 80],   # 12
    [180, 60],   # 13
    [20, 40]     # 14
])

# Known optimal route (approximate for illustration)
known_optimal_route = [0,2,5,9,11,14,8,4,7,3,6,1,10,13,12]

# -----------------------------
# GA functions
def route_length(route):
    dist = 0
    for i in range(len(route)):
        start = cities[route[i]]
        end = cities[route[(i+1)%num_cities]]
        dist += np.linalg.norm(start - end)
    return dist

def fitness(route):
    return 1 / route_length(route)

def create_population(pop_size):
    population = []
    for _ in range(pop_size):
        route = list(range(num_cities))
        random.shuffle(route)
        population.append(route)
    return population

def select(pop, fitnesses):
    total = sum(fitnesses)
    probs = [f/total for f in fitnesses]
    return random.choices(pop, probs)[0]

def crossover(p1, p2):
    start, end = sorted(random.sample(range(num_cities), 2))
    child = [None]*num_cities
    child[start:end+1] = p1[start:end+1]
    fill = [city for city in p2 if city not in child]
    idx = 0
    for i in range(num_cities):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    return child

def mutate(route, mutation_rate):
    if random.random() < mutation_rate:
        i, j = sorted(random.sample(range(num_cities), 2))
        route[i:j] = reversed(route[i:j])
    return route

# -----------------------------
# GUI Setup
root = tk.Tk()
root.title("3KL (3.321) TSP GA Ultimate Deluxe – 15 Cities + Known Optimal 💥")

# Canvas
frame = tk.Frame(root)
frame.pack(side=tk.LEFT)
canvas = tk.Canvas(frame, width=1000, height=500, bg='white')
canvas.pack()

# Control frame
control_frame = tk.Frame(root)
control_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

# Sliders
tk.Label(control_frame, text="Population Size").pack()
pop_slider = tk.Scale(control_frame, from_=10, to=200, orient=tk.HORIZONTAL)
pop_slider.set(50)
pop_slider.pack(fill=tk.X)

tk.Label(control_frame, text="Mutation Rate %").pack()
mut_slider = tk.Scale(control_frame, from_=0, to=100, orient=tk.HORIZONTAL)
mut_slider.set(20)
mut_slider.pack(fill=tk.X)

# Buttons
start_btn = tk.Button(control_frame, text="Start GA")
start_btn.pack(fill=tk.X, pady=5)
stop_btn = tk.Button(control_frame, text="Stop GA")
stop_btn.pack(fill=tk.X, pady=5)
resume_btn = tk.Button(control_frame, text="Resume GA")
resume_btn.pack(fill=tk.X, pady=5)

# Plot Distance graph
fig, ax = plt.subplots(figsize=(5,4))
ax.set_title("Best Distance over Generations")
ax.set_xlabel("Generation")
ax.set_ylabel("Distance")
line_plot, = ax.plot([], [], 'r-o')
canvas_plot = FigureCanvasTkAgg(fig, master=control_frame)
canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

# Draw cities
for idx, (x, y) in enumerate(cities):
    canvas.create_oval(x-5, y-5, x+5, y+5, fill='red')
    canvas.create_text(x+10, y+10, text=str(idx), font=("Arial", 12, "bold"))

# Draw known optimal path
for i in range(num_cities):
    x1, y1 = cities[known_optimal_route[i]]
    x2, y2 = cities[known_optimal_route[(i+1)%num_cities]]
    canvas.create_line(x1, y1, x2, y2, fill='green', width=2, dash=(4,2))

# -----------------------------
# GA state
line_ids = []
running = False
paused = False
population = []
best_route = None
best_dist = float('inf')
best_dists_over_time = []
current_gen = 0

# -----------------------------
# GA Loop
def ga_step():
    global population, best_route, best_dist, best_dists_over_time, current_gen, running, paused

    if not running or paused:
        return

    pop_size = pop_slider.get()
    mutation_rate = mut_slider.get()/100

    # Initialize population if first step
    if current_gen == 0 and not population:
        population = create_population(pop_size)

    if current_gen >= generations:
        running = False
        canvas.create_text(500, 20, text=f"Final Best Distance = {best_dist:.2f}", font=("Arial", 16, "bold"), fill='blue')
        return

    # GA operations
    fitnesses = [fitness(r) for r in population]
    new_population = []

    if elitism:
        idx_best = fitnesses.index(max(fitnesses))
        best_individual = population[idx_best]
        new_population.append(best_individual)

    while len(new_population) < pop_size:
        p1 = select(population, fitnesses)
        p2 = select(population, fitnesses)
        child = crossover(p1, p2)
        child = mutate(child, mutation_rate)
        new_population.append(child)

    population = new_population

    # Update best
    for r in population:
        d = route_length(r)
        if d < best_dist:
            best_dist = d
            best_route = r

    best_dists_over_time.append(best_dist)

    # Update canvas (GA path)
    for lid in line_ids:
        if canvas.winfo_exists():
            canvas.delete(lid)
    line_ids.clear()
    for i in range(num_cities):
        x1, y1 = cities[best_route[i]]
        x2, y2 = cities[best_route[(i+1)%num_cities]]
        lid = canvas.create_line(x1, y1, x2, y2, fill='blue', width=2)
        line_ids.append(lid)
    canvas.update()

    # Update graph
    line_plot.set_data(range(len(best_dists_over_time)), best_dists_over_time)
    ax.relim()
    ax.autoscale_view()
    canvas_plot.draw()

    current_gen += 1
    root.after(50, ga_step)

# -----------------------------
# Button functions
def start_ga():
    global running, paused, best_route, best_dist, best_dists_over_time, current_gen, population, line_ids
    if running:
        return
    running = True
    paused = False
    best_route = None
    best_dist = float('inf')
    best_dists_over_time.clear()
    current_gen = 0
    population = []
    line_ids.clear()
    ga_step()

def stop_ga():
    global paused
    paused = True

def resume_ga():
    global paused, running
    if running and paused:
        paused = False
        ga_step()

start_btn.config(command=start_ga)
stop_btn.config(command=stop_ga)
resume_btn.config(command=resume_ga)

root.mainloop()
