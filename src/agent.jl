include("CartPoleEnv.jl")

using Serialization

mutable struct QLearningAgent{T}
    q_table::Array{T,5}  # dims: num_bins[1] x num_bins[2] x num_bins[3] x num_bins[4] x 2 (actions 0->1, 1->2)
    alpha::T  # learning rate
    gamma::T  # discount factor
    epsilon::T 
    epsilon_min::T
    epsilon_decay::T
    num_bins::Vector{Int}
    bounds::Matrix{T}
    rng::AbstractRNG
end

function QLearningAgent(; T=Float64, alpha=0.2, gamma=0.99, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.999,
                        num_bins=[30, 30, 60, 30],
                        bounds=[-2.4 -4.0 -0.5 -4.0; 2.4 4.0 0.5 4.0]',
                        rng=Random.default_rng())
    q_table = zeros(T, num_bins..., 2)
    QLearningAgent{T}(q_table, alpha, gamma, epsilon, epsilon_min, epsilon_decay, num_bins, bounds, rng)
end


function choose_action(agent::QLearningAgent, state::Vector; explore=true)
    d_state = discretize(state; num_bins=agent.num_bins, bounds=agent.bounds)
    if explore && rand(agent.rng) < agent.epsilon
        return rand(agent.rng, 0:1)
    else
        q_values = agent.q_table[d_state..., :]
        return argmax(q_values) - 1  # 1->0, 2->1
    end
end


function update!(agent::QLearningAgent, state::Vector, action::Int, reward, next_state::Vector, done::Bool)
    d_state = discretize(state; num_bins=agent.num_bins, bounds=agent.bounds)
    d_next = discretize(next_state; num_bins=agent.num_bins, bounds=agent.bounds)
    q_sa = agent.q_table[d_state..., action + 1]
    if done
        target = reward
    else
        max_q = maximum(agent.q_table[d_next..., :])
        target = reward + agent.gamma * max_q
    end
    agent.q_table[d_state..., action + 1] = q_sa + agent.alpha * (target - q_sa)
    nothing
end


function decay_epsilon!(agent::QLearningAgent)
    agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
    nothing
end


function evaluate(agent::QLearningAgent, env::CartPoleEnv; num_episodes=10, visualize=false)
    total_rewards = 0.0
    for ep in 1:num_episodes
        reset!(env)
        total_reward = 0.0
        while !env.done
            state = copy(env.state)
            action = choose_action(agent, state; explore=false) 
            _, reward, done = step!(env, action)
            total_reward += reward
            if visualize
                display(plot(env))
                sleep(0.02)
            end
        end
        total_rewards += total_reward
    end
    avg_reward = total_rewards / num_episodes
    println("Average reward over $num_episodes episodes: $avg_reward")
    avg_reward
end


function train_until!(agent::QLearningAgent, env::CartPoleEnv; target_reward=1000.0, eval_every=500, num_eval_ep=10, max_total_ep=50000, vis = false)
    ep = 0
    rewards = Float64[]
    while ep < max_total_ep
        for _ in 1:eval_every
            ep += 1
            reset!(env)
            total_reward = 0.0
            while !env.done
                state = copy(env.state)
                action = choose_action(agent, state)
                next_state, reward, done = step!(env, action)
                update!(agent, state, action, reward, next_state, done)
                total_reward += reward
            end
            decay_epsilon!(agent)
            push!(rewards, total_reward)
            if ep % eval_every == 0
                println("Episode $ep: reward = $total_reward, epsilon = $(agent.epsilon)")
            end
        end

        avg = evaluate(agent, env; num_episodes=num_eval_ep, visualize=vis)
        if avg >= target_reward
            println("Achieved target reward $avg >= $target_reward. Saving model.")
            serialize("q_table.jls", agent.q_table)
            break
        end
    end
    return rewards
end
