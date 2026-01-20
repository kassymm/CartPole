include(joinpath(@__DIR__, "CartPoleEnv.jl"))
include(joinpath(@__DIR__, "agent.jl"))  
env = CartPoleEnv(max_steps=1000)
agent = QLearningAgent()

model_path = joinpath(@__DIR__, "..", "model", "q_table.jls")


if isfile(model_path)
    agent.q_table = deserialize(model_path)
    println("Loaded trained Q-table.")
else
    error("Trained Q-table not found. Please train the agent first.")
end

function evaluate_and_save_gif(agent::QLearningAgent, env::CartPoleEnv; gif_filename=joinpath(@__DIR__, "..", "images", "cartpole_episode_3.gif"), fps=50)
    reset!(env)
    anim = @animate for _ in 1:env.params.max_steps
        if env.done
            break
        end
        state = copy(env.state)
        action = choose_action(agent, state; explore=false)
        _, reward, done = step!(env, action)
        plot(env)
    end every 1 
    
    gif(anim, gif_filename, fps=fps)
    println("Saved GIF to $gif_filename")
end

evaluate_and_save_gif(agent, env)

println("Episode complete.")