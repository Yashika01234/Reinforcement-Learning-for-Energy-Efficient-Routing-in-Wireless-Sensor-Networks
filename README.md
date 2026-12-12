&#x20;\<div align="center">

# 🌿 Reinforcement Learning for Energy-Efficient Routing

### Intelligent Routing Optimization in Wireless Sensor Networks

\<p>
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge\&logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Reinforcement-Learning-purple?style=for-the-badge](https://img.shields.io/badge/Reinforcement-Learning-purple?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/Domain-Wireless%20Sensor%20Networks-2ea44f?style=for-the-badge](https://img.shields.io/badge/Domain-Wireless%20Sensor%20Networks-2ea44f?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Research%20Project-orange?style=for-the-badge](https://img.shields.io/badge/Status-Research%20Project-orange?style=for-the-badge)" />
\</p>

**Exploring intelligent, energy-aware routing through classical algorithms and Reinforcement Learning.**

\<br/>

\</div>

---

## ✨ About the Project

Wireless Sensor Networks (WSNs) consist of interconnected sensor nodes that collect and transmit information to a central destination, known as the **Sink Node**.

Since these nodes operate with limited battery resources, efficient routing is essential to reduce energy consumption and improve network lifetime.

This project presents a simulation-based comparative study of classical routing and Reinforcement Learning algorithms to investigate energy-efficient packet transmission.

### 🎯 Project Objectives

- Minimize energy consumption during packet transmission.
- Explore intelligent routing using Reinforcement Learning.
- Compare different learning-based routing strategies.
- Evaluate network lifetime and packet delivery performance.
- Study the relationship between residual energy and routing decisions.

---

## 🧠 Algorithms Implemented

Four routing strategies are implemented and evaluated.

| Algorithm            | Approach                                  |
| :------------------- | :---------------------------------------- |
| 🔹 Dijkstra          | Minimum-energy path selection             |
| 🔹 Q-Learning        | Off-policy Reinforcement Learning         |
| 🔹 Double Q-Learning | Reduces overestimation using two Q-tables |
| 🔹 SARSA             | On-policy Reinforcement Learning          |

---

## ⚙️ System Architecture

The simulation represents a wireless sensor network in which randomly distributed sensor nodes communicate with neighbouring nodes and eventually forward packets to a central sink.

```text
       Wireless Sensor Network
       
    ○       ○        ○
       ○       ○
  ○        ○       ○
       ○       ○
          |
          ▼
   Neighbour Selection
          |
          ▼
    Routing Algorithm
          |
    ┌─────┴──────┐
    │            │
 Dijkstra    Reinforcement
             Learning
    │            │
    └─────┬──────┘
          |
          ▼
     Energy Model
          |
          ▼
      Sink Node
          |
          ▼
   Performance Analysis
```

---

## 🔋 Energy Consumption Model

The simulation uses a distance-dependent radio energy model.

**1. Transmission Energy**

[
E\_{TX}(k,d)=kE\_{elec}+kE\_{amp}d^2
]

**2. Reception Energy**

[
E\_{RX}(k)=kE\_{elec}
]

**3. Total Link Energy**

[
E\_{link}=E\_{TX}+E\_{RX}
]

Where:

- (k) = Packet size in bits
- (d) = Transmission distance
- (E\_{elec}) = Electronics energy coefficient
- (E\_{amp}) = Amplifier energy coefficient

This model helps evaluate the energy cost associated with communication between sensor nodes.

---

## 📊 Simulation Parameters

| Parameter              | Configuration   |
| :--------------------- | :-------------- |
| Number of sensor nodes | 50              |
| Network dimensions     | 100 × 100 units |
| Sink position          | (50, 50)        |
| Communication range    | 30 units        |
| Initial energy         | 0.5 J           |
| Packet size            | 4000 bits       |
| Learning rate (α)      | 0.2             |
| Discount factor (γ)    | 0.95            |
| Training episodes      | 600             |
| Maximum routing hops   | 20              |

---

## 📈 Performance Evaluation

The implemented algorithms are evaluated using the following metrics:

| Metric                      | Description                                                              |
| :-------------------------- | :----------------------------------------------------------------------- |
| First Node Dies (FND)       | Round when the first sensor node exhausts its energy                     |
| Half Nodes Dead (HND)       | Round when at least 50% of nodes die                                     |
| Network Lifetime (L50)      | Round when packet delivery performance falls below the defined threshold |
| Packet Delivery Ratio (PDR) | Successfully delivered packets / generated packets                       |
| Energy per Delivered Packet | Total energy consumed per successfully delivered packet                  |

### 📁 Generated Results

The simulation produces:

- `per_seed_results.csv` – Individual simulation results.
- `summary_results.csv` – Mean and standard deviation of metrics.
- `example_round_trace.csv` – Example round-wise network performance.
- `graphs/` – Performance visualization outputs.

---

## 🛠️ Tech Stack

\<p>
&#x20; \<img src="[https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white](https://img.shields.io/badge/Python-3776AB?style=flat-square\&logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white](https://img.shields.io/badge/NumPy-013243?style=flat-square\&logo=numpy\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white](https://img.shields.io/badge/Pandas-150458?style=flat-square\&logo=pandas\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Matplotlib-11557C?style=flat-square](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)" />
&#x20; \<img src="[https://img.shields.io/badge/Git-GitHub-black?style=flat-square&logo=github](https://img.shields.io/badge/Git-GitHub-black?style=flat-square\&logo=github)" />
\</p>

| Technology             | Purpose                       |
| :--------------------- | :---------------------------- |
| Python                 | Simulation and implementation |
| NumPy                  | Numerical computations        |
| Pandas                 | Data processing and analysis  |
| Matplotlib             | Performance visualization     |
| Reinforcement Learning | Adaptive routing decisions    |

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Yashika01234/Reinforcement-Learning-for-Energy-Efficient-Routing-in-Wireless-Sensor-Networks.git
```

### 2. Navigate to the Project

```bash
cd Reinforcement-Learning-for-Energy-Efficient-Routing-in-Wireless-Sensor-Networks/wsn_rl_research
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Simulation

```bash
python wsn_rl.py --seeds 10
```

For a quicker test:

```bash
python wsn_rl.py --seeds 2 --max-rounds 150
```

---

## 📂 Repository Structure

```text
Reinforcement-Learning-for-Energy-Efficient-Routing/
│
├── README.md
│
└── wsn_rl_research/
    │
    ├── README.md
    ├── wsn_rl.py
    ├── requirements.txt
    │
    └── results/
        ├── per_seed_results.csv
        ├── summary_results.csv
        ├── example_round_trace.csv
        │
        └── graphs/
            ├── FND_rounds.png
            ├── L50_rounds.png
            ├── packets_delivered.png
            └── alive_nodes_q_learning.png
```

---

## 🔬 Research Scope & Limitations

This is a **simulation-based research project**, not a physical hardware deployment.

- Network topologies are generated programmatically.
- Routing decisions are evaluated within the implemented simulation model.
- Energy consumption is calculated using the specified radio energy equations.
- Results are dependent on simulation assumptions, reward design and network configuration.

All numerical findings should be interpreted as simulation outputs rather than real-world hardware measurements.

---

## 🌱 Future Enhancements

- Adaptive reward-function optimization.
- Dynamic network topology modelling.
- More realistic wireless communication conditions.
- Evaluation of additional Reinforcement Learning algorithms.
- Hardware-based validation using sensor nodes.

---

## 👩‍💻 Author

\<div align="center">

### Yashika Nanda

Electronics & Communication Engineering



\</div>

---

\<div align="center">

**🌿 Learning • Optimizing • Building**

*Exploring intelligent routing for energy-efficient wireless communication.*

\</div>
