# CartPole Reinforcement Learning Project

![cartpole_gif](images/cartpole_episode.gif)


## Overview

This project implements a custom CartPole environment in Julia, inspired by the classic reinforcement learning benchmark from OpenAI Gym. The CartPole problem involves a cart on a frictionless track with a pole attached via a joint. The goal is to apply left or right forces to the cart to keep the pole balanced upright for as long as possible without it falling over or the cart moving too far off the track. The environment terminates if the pole tilts beyond a threshold, the cart exceeds position limits, or a maximum number of steps is reached.

Tabular Q-learning was used, a model-free reinforcement learning algorithm, to train an agent that learns an optimal policy for balancing the pole. The state space is discretized into bins to enable the use of a Q-table. The agent employs epsilon-greedy exploration with decay and off-policy updates. Training continues until the agent can consistently balance the pole for 1000 steps on average. The project includes visualization of the environment dynamics using Plots.jl, making it easy to observe the agent's behavior.

This implementation is done from scratch without external RL packages, focusing on core Julia features for simulation, matrix operations, and plotting. 

## Approach and Programming Techniques

The code is structured into modular files:
- **CartPoleEnv.jl**: Defines the environment with physics equations derived from Newtonian mechanics, using Euler integration for state updates. State is a vector [position, velocity, angle, angular velocity]. Actions are discrete (0: left, 1: right). Visualization overloads Plots.plot for rendering the cart, pole, and force arrow.
- **agent.jl**: Implements the QLearningAgent struct with a multi-dimensional array for the Q-table. Discretization maps continuous states to discrete bins. 
- **runAgent.jl**: A script to load the trained agent and run a single episode with visualization.
- **trainAgent.jl**: A script to tran the agent. The training loop uses a while loop to run episodes until a target reward is met, with periodic evaluations. Serialization saves the trained Q-table.

Key techniques:
- **Physics Simulation**: Custom derivation and correction of dynamics equations to ensure realistic behavior (e.g., sign fixes for force coupling).
- **Discretization**: Clamp and bin states to handle continuous spaces in tabular RL.
- **Q-Learning**: Standard update rule Q(s,a) ← Q(s,a) + α [r + γ maxQ(s',a') - Q(s,a)], with epsilon decay for exploration-exploitation balance.
- **Visualization**: Uses Plots.jl for real-time rendering during evaluation.
- **Challenges Overcome**: Initial physics bugs caused unrealistic balancing; fixed via cross-referencing standard derivations. Hyperparameter tuning (bins, alpha, epsilon decay) was iterative to achieve long-term stability. Memory usage for larger Q-tables was managed by adjusting bin counts. Euler integration is simple but can accumulate errors. Future work could use Runge-Kutta for accuracy.



## Setup and Dependencies

This project uses Julia 1.10+ and the following packages (specified in Project.toml and Manifest.toml):
- Random
- Plots
- Serialization

To set up:
1. Clone the repository.
2. In the project directory, run Julia with `julia --project=.`
3. In the REPL: `] instantiate` to install dependencies.

Test that no global packages are relied upon: In Julia REPL with `--project=.`, run `deleteat!(LOAD_PATH, 2)` and verify code runs.

## Running the Code

### Run the Trained Agent (Single Episode with Visualization)
Load and visualize one episode:
```
julia --project=. src/runAgent.jl
```
This renders the cart-pole animation step-by-step using Plots.jl.

For more episodes or no visualization, modify `evaluate` calls in the scripts.

### Train the Agent
Run training to learn and save a Q-table that balances for ~1000 steps:
```
julia --project=. -i src/trainAgent.jl
```
This loads the environment, trains until the target (adjustable), saves `q_table.jls`, and prints progress.


## Authors
- Kassym Mukhanbetiyar (3191202)