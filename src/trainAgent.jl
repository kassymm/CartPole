include(joinpath(@__DIR__, "CartPoleEnv.jl"))
include(joinpath(@__DIR__, "agent.jl"))

using Plots

env = CartPoleEnv(max_steps=1000)
agent = QLearningAgent()

rewards = train_until!(agent, env; target_reward=700.0, eval_every = 100, num_eval_ep=5, max_total_ep = 50000, vis=false)
println("Training is complete")
plot(rewards, title="Training Rewards", xlabel="Episode", ylabel="Reward", legend=false)
# To load (after training successfully):
model_path = joinpath(@__DIR__, "..", "model", "q_table.jls")
if isfile(model_path)
    println("Target is achived")
    agent.q_table = deserialize(model_path)
    println("Agent is loaded")
end