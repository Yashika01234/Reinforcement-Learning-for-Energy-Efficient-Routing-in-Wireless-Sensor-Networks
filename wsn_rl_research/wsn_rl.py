import argparse
import heapq
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reproducible simulator based on the uploaded paper's stated system model.
N_NODES = 50
FIELD_SIZE = 100.0
SINK = np.array([50.0, 50.0])
RANGE = 30.0
E_INIT = 0.5
PACKET_BITS = 4000
E_ELEC = 50e-9
E_AMP = 100e-12
ALPHA = 0.2
GAMMA = 0.95
W1, W2, W3 = 3.0, 2.0, 0.1
TERMINAL_BONUS = 10.0
MAX_HOPS = 20
TRAIN_EPISODES = 600
MAX_ROUNDS = 600


def make_topology(seed):
    rng = np.random.default_rng(seed)
    while True:
        pos = rng.uniform(0, FIELD_SIZE, size=(N_NODES, 2))
        dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        adj = [list(np.where((dist[i] <= RANGE) & (np.arange(N_NODES) != i))[0])
               for i in range(N_NODES)]
        # Ensure every node has a path to the sink using graph connectivity.
        # Nodes within radio range of the sink are connected to the sink.
        reached = set(np.where(np.linalg.norm(pos - SINK, axis=1) <= RANGE)[0].tolist())
        stack = list(reached)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in reached:
                    reached.add(v)
                    stack.append(v)
        if len(reached) == N_NODES:
            return pos, dist, adj


# The sink is represented as a separate destination index.
SINK_NODE = N_NODES


def tx_energy(distance):
    return E_ELEC * PACKET_BITS + E_AMP * PACKET_BITS * distance**2


def rx_energy():
    return E_ELEC * PACKET_BITS


def link_cost(distance):
    return tx_energy(distance) + rx_energy()


class TabularAgent:
    def __init__(self, algorithm, n=N_NODES):
        self.algorithm = algorithm
        self.q = np.zeros((n, n + 1), dtype=float)
        self.q2 = np.zeros_like(self.q)

    def values(self, state):
        if self.algorithm == "Double Q-Learning":
            return self.q[state] + self.q2[state]
        return self.q[state]

    def choose(self, state, actions, epsilon, rng):
        if len(actions) == 0:
            return None
        if rng.random() < epsilon:
            return int(rng.choice(actions))
        vals = self.values(state)[actions]
        best = np.flatnonzero(vals == vals.max())
        return int(actions[int(rng.choice(best))])

    def update(self, s, a, reward, next_state, next_actions, done, rng, next_action=None):
        if self.algorithm == "Q-Learning":
            target = reward if done or len(next_actions) == 0 else reward + GAMMA * self.q[next_state, next_actions].max()
            self.q[s, a] += ALPHA * (target - self.q[s, a])
        elif self.algorithm == "SARSA":
            target = reward if done or len(next_actions) == 0 else reward + GAMMA * self.q[next_state, next_action]
            self.q[s, a] += ALPHA * (target - self.q[s, a])
        else:
            if rng.random() < 0.5:
                if done or len(next_actions) == 0:
                    target = reward
                else:
                    best = next_actions[np.argmax(self.q[next_state, next_actions])]
                    target = reward + GAMMA * self.q2[next_state, best]
                self.q[s, a] += ALPHA * (target - self.q[s, a])
            else:
                if done or len(next_actions) == 0:
                    target = reward
                else:
                    best = next_actions[np.argmax(self.q2[next_state, next_actions])]
                    target = reward + GAMMA * self.q[next_state, best]
                self.q2[s, a] += ALPHA * (target - self.q2[s, a])


def valid_actions(node, adj, alive, visited):
    return np.array([v for v in adj[node] if alive[v] and v not in visited], dtype=int)


def reward_for(s, a, dist, energy):
    # The sink has unlimited energy and is represented by index N_NODES.
    d = np.linalg.norm(SINK - POSITIONS[s]) if a == SINK_NODE else dist[s, a]
    residual = E_INIT if a == SINK_NODE else energy[a]
    max_cost = link_cost(RANGE)
    c = link_cost(d) / max_cost
    return -W1 * c + W2 * (residual / E_INIT) - W3


def train_agent(agent, adj, dist, seed):
    rng = np.random.default_rng(seed + 10000)
    positions = np.arange(N_NODES)
    for episode in range(TRAIN_EPISODES):
        epsilon = 0.30 - (0.25 * episode / max(1, TRAIN_EPISODES - 1))
        source = int(rng.choice(positions))
        node = source
        visited = {source}
        actions = valid_actions(node, adj, np.ones(N_NODES, dtype=bool), visited)
        if np.linalg.norm(SINK - POSITIONS[node]) <= RANGE:
            actions = np.append(actions, SINK_NODE)
        for _ in range(MAX_HOPS):
            action = agent.choose(node, actions, epsilon, rng)
            if action is None:
                break
            r = reward_for(node, action, dist, np.full(N_NODES, E_INIT))
            if action == SINK_NODE:
                agent.update(node, action, r + TERMINAL_BONUS, 0, np.array([], dtype=int), True, rng)
                break
            if action == SINK_NODE:
                agent.update(node, action, r + TERMINAL_BONUS, 0, np.array([], dtype=int), True, rng)
                break
            visited.add(action)
            next_actions = valid_actions(action, adj, np.ones(N_NODES, dtype=bool), visited)
            if np.linalg.norm(SINK - POSITIONS[action]) <= RANGE:
                next_actions = np.append(next_actions, SINK_NODE)
            next_action = agent.choose(action, next_actions, epsilon, rng) if len(next_actions) else None
            agent.update(node, action, r, action, next_actions, False, rng, next_action)
            node, actions = action, next_actions


def dijkstra_next(source, adj, dist, alive):
    # Edge weights are total transmit + receive energy.
    pq = [(0.0, source)]
    best = {source: 0.0}
    parent = {}
    while pq:
        cost, u = heapq.heappop(pq)
        if u == SINK_NODE:
            break
        if cost != best.get(u):
            continue
        neighbours = list(adj[u])
        if np.linalg.norm(SINK - POSITIONS[u]) <= RANGE:
            neighbours.append(SINK_NODE)
        for v in neighbours:
            if v != SINK_NODE and (not alive[v] or v == u):
                continue
            d = np.linalg.norm(SINK - POSITIONS[u]) if v == SINK_NODE else dist[u, v]
            new_cost = cost + link_cost(d)
            if new_cost < best.get(v, float("inf")):
                best[v] = new_cost
                parent[v] = u
                heapq.heappush(pq, (new_cost, v))
    if SINK_NODE not in parent:
        return None
    v = SINK_NODE
    while parent.get(v) != source:
        v = parent.get(v)
        if v is None:
            return None
    return v


def route_packet(source, algorithm, agent, adj, dist, energy, rng):
    alive = energy > 0
    node = source
    visited = {source}
    hops = 0
    total_spent = 0.0
    while hops < MAX_HOPS:
        if algorithm == "Dijkstra":
            nxt = dijkstra_next(node, adj, dist, alive)
        else:
            actions = valid_actions(node, adj, alive, visited)
            # Sink is an available action when it is within radio range.
            sink_dist = np.linalg.norm(SINK - POSITIONS[node])
            if sink_dist <= RANGE:
                actions = np.append(actions, SINK_NODE)
            nxt = agent.choose(node, actions, 0.05, rng) if len(actions) else None
        if nxt is None:
            return False, total_spent
        d = np.linalg.norm(SINK - POSITIONS[node]) if nxt == SINK_NODE else dist[node, nxt]
        tx = tx_energy(d)
        rx = 0.0 if nxt == SINK_NODE else rx_energy()
        if energy[node] < tx or (nxt != SINK_NODE and energy[nxt] < rx):
            # Mark exhausted node(s) as dead; packet is lost.
            energy[node] = max(0.0, energy[node] - min(energy[node], tx))
            if nxt != SINK_NODE:
                energy[nxt] = max(0.0, energy[nxt] - min(energy[nxt], rx))
            return False, total_spent
        energy[node] -= tx
        if nxt != SINK_NODE:
            energy[nxt] -= rx
        total_spent += tx + rx
        hops += 1
        if nxt == SINK_NODE:
            if algorithm != "Dijkstra":
                r = reward_for(node, nxt, dist, energy) + TERMINAL_BONUS
                agent.update(node, nxt, r, 0, np.array([], dtype=int), True, rng)
            return True, total_spent
        if algorithm != "Dijkstra":
            visited.add(nxt)
            next_actions = valid_actions(nxt, adj, energy > 0, visited)
            sink_dist2 = np.linalg.norm(SINK - POSITIONS[nxt])
            if sink_dist2 <= RANGE:
                next_actions = np.append(next_actions, SINK_NODE)
            next_action = agent.choose(nxt, next_actions, 0.05, rng) if len(next_actions) else None
            r = reward_for(node, nxt, dist, energy)
            agent.update(node, nxt, r, nxt, next_actions, False, rng, next_action)
        node = nxt
        alive = energy > 0
    return False, total_spent


def simulate(seed, algorithm):
    global POSITIONS
    POSITIONS, dist, adj = make_topology(seed)
    rng = np.random.default_rng(seed + 20000)
    agent = None
    if algorithm != "Dijkstra":
        agent = TabularAgent(algorithm)
        train_agent(agent, adj, dist, seed)
    energy = np.full(N_NODES, E_INIT, dtype=float)
    fnd = hnd = None
    generated = delivered = total_energy = 0.0
    lifetime = MAX_ROUNDS
    round_rows = []
    for rnd in range(1, MAX_ROUNDS + 1):
        alive_nodes = np.where(energy > 0)[0]
        if len(alive_nodes) == 0:
            lifetime = rnd - 1
            break
        round_delivered = 0
        round_generated = len(alive_nodes)
        for source in alive_nodes:
            if energy[source] <= 0:
                continue
            generated += 1
            ok, spent = route_packet(int(source), algorithm, agent, adj, dist, energy, rng)
            total_energy += spent
            if ok:
                delivered += 1
                round_delivered += 1
        dead = int(np.sum(energy <= 0))
        if fnd is None and dead >= 1:
            fnd = rnd
        if hnd is None and dead >= N_NODES / 2:
            hnd = rnd
        pdr_round = round_delivered / round_generated if round_generated else 0
        round_rows.append((rnd, int(np.sum(energy > 0)), round_generated, round_delivered, pdr_round))
        if pdr_round < 0.5:
            lifetime = rnd
            break
        if dead == N_NODES:
            lifetime = rnd
            break
    if fnd is None:
        fnd = MAX_ROUNDS
    if hnd is None:
        hnd = MAX_ROUNDS
    pdr = delivered / generated if generated else 0.0
    epp = (total_energy / delivered * 1000) if delivered else float("nan")
    return {
        "seed": seed, "model": algorithm, "FND_rounds": fnd,
        "HND_rounds": hnd, "L50_rounds": lifetime,
        "packets_generated": int(generated), "packets_delivered": int(delivered),
        "energy_per_delivered_packet_mJ": epp, "PDR": pdr
    }, round_rows


def main():
    global MAX_ROUNDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    args = parser.parse_args()
    MAX_ROUNDS = args.max_rounds
    algorithms = ["Dijkstra", "Q-Learning", "Double Q-Learning", "SARSA"]
    all_results, example_rounds = [], None
    for seed in range(args.seeds):
        print(f"Running topology {seed + 1}/{args.seeds}...")
        for model in algorithms:
            result, rounds = simulate(seed, model)
            all_results.append(result)
            if seed == 0 and model == "Q-Learning":
                example_rounds = pd.DataFrame(rounds, columns=[
                    "round", "alive_nodes", "packets_generated",
                    "packets_delivered", "round_PDR"])
    out = Path("results")
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(all_results)
    df.to_csv(out / "per_seed_results.csv", index=False)
    summary = df.groupby("model").agg(["mean", "std"])
    summary.to_csv(out / "summary_results.csv")
    print("\nMEAN RESULTS ACROSS SEEDS")
    print(df.groupby("model")[[
        "FND_rounds", "HND_rounds", "L50_rounds", "packets_delivered",
        "energy_per_delivered_packet_mJ", "PDR"]].mean().round(3).to_string())
    if example_rounds is not None:
        example_rounds.to_csv(out / "example_round_trace.csv", index=False)
        plt.figure()
        plt.plot(example_rounds["round"], example_rounds["alive_nodes"])
        plt.xlabel("Round")
        plt.ylabel("Alive sensor nodes")
        plt.title("Example topology: network survival (Q-Learning)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out / "graphs" / "alive_nodes_q_learning.png", dpi=200)
        plt.close()
    metrics = ["FND_rounds", "L50_rounds", "packets_delivered"]
    means = df.groupby("model")[metrics].mean()
    for metric in metrics:
        plt.figure()
        means[metric].plot(kind="bar")
        plt.ylabel(metric.replace("_", " "))
        plt.title(f"Mean {metric.replace('_', ' ')} across topologies")
        plt.tight_layout()
        plt.savefig(out / "graphs" / f"{metric}.png", dpi=200)
        plt.close()
    print(f"\nSaved results to: {out.resolve()}")
    print("NOTE: These are newly generated simulation results, not measured hardware data.")


if __name__ == "__main__":
    main()
