include("CartPoleEnv.jl")
include("agent.jl")

env = CartPoleEnv(max_steps=1000)
agent = QLearningAgent()

model_path = joinpath(@__DIR__, "..", "model", "q_table.jls")

if isfile(model_path)
    agent.q_table = deserialize(model_path)
    println("Loaded trained Q-table.")
else
    error("Trained Q-table not found. Please train the agent first.")
end

evaluate(agent, env; num_episodes=1, visualize=true)

println("Episode complete.")

