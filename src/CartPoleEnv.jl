using Random
using Plots


struct CartPoleParams{T}
    gravity::T
    masscart::T
    masspole::T
    totalmass::T
    halflength::T  # Half the pole length (center of mass)
    polemasslength::T
    forcemag::T
    dt::T  # Time step for Euler integration
    thetathreshold::T  # In radians
    xthreshold::T
    max_steps::Int
end

function CartPoleParams(; T=Float64, gravity=9.8, masscart=1.0, masspole=0.1,
                        halflength=0.5, forcemag=10.0, dt=0.02,
                        thetathreshold=12.0 * π / 180, xthreshold=2.4,
                        max_steps=200)
    totalmass = masscart + masspole
    polemasslength = masspole * halflength
    CartPoleParams{T}(gravity, masscart, masspole, totalmass, halflength,
                      polemasslength, forcemag, dt, thetathreshold,
                      xthreshold, max_steps)
end


mutable struct CartPoleEnv{T}
    params::CartPoleParams{T}
    state::Vector{T}  # [x, x_dot, theta, theta_dot]
    done::Bool
    t::Int
    rng::AbstractRNG
    last_action::Union{Int, Nothing}  # To track last action for visualization
end

function CartPoleEnv(; T=Float64, rng=Random.default_rng(), kwargs...)
    params = CartPoleParams(; T=T, kwargs...)
    env = CartPoleEnv(params, zeros(T, 4), false, 0, rng, nothing)
    reset!(env)
    env
end

# Reset the environment with small random perturbations
function reset!(env::CartPoleEnv{T}) where {T}
    env.state[:] = T(0.1) * rand(env.rng, T, 4) .- T(0.05)  # Uniform [-0.05, 0.05] for each
    env.t = 0
    env.done = false
    env.last_action = nothing
    nothing
end

# Step function: update state using Euler integration, compute reward, check termination
# Assuming discrete actions: action = 0 (left) or 1 (right)
function step!(env::CartPoleEnv{T}, action::Int) where {T}
    @assert action in 0:1 "Action must be 0 or 1"
    if env.done
        error("Environment is terminated. Call reset!()")
    end
    
    env.last_action = action  
    
    force = (action == 1 ? 1 : -1) * env.params.forcemag
    x, xdot, theta, thetadot = env.state
    costheta = cos(theta)
    sintheta = sin(theta)
    
    tmp = (force + env.params.polemasslength * thetadot^2 * sintheta) / env.params.totalmass

    thetaacc = (env.params.gravity * sintheta + costheta * tmp) /
               (env.params.halflength * (4/3 - env.params.masspole * costheta^2 / env.params.totalmass))
               
    xacc = tmp + env.params.polemasslength * thetaacc * costheta / env.params.totalmass
    
    # Euler integration
    env.state[1] += env.params.dt * xdot
    env.state[2] += env.params.dt * xacc
    env.state[3] += env.params.dt * thetadot
    env.state[4] += env.params.dt * thetaacc
    
    env.t += 1
    
    # Check termination
    env.done = abs(env.state[1]) > env.params.xthreshold ||
               abs(env.state[3]) > env.params.thetathreshold ||
               env.t >= env.params.max_steps
    
    # Reward: +1 if not done, 0 if done
    reward = env.done ? zero(T) : one(T)
    
    return env.state, reward, env.done
end

# State space discretization into bins for tabular methods
function discretize(state::Vector{T}; num_bins::Vector{Int}=[10, 10, 10, 10],
                    bounds::Matrix{T}=[-2.4 -3.0 -0.2094 -3.0;  # Lower bounds (approx -12 deg = -0.209 rad)
                                      2.4  3.0  0.2094  3.0]') where {T}  # Upper bounds
    discrete_state = zeros(Int, 4)
    for i in 1:4
        low, high = bounds[i, 1], bounds[i, 2]
        val = clamp(state[i], low, high)  
        bin_size = (high - low) / num_bins[i]
        discrete_state[i] = floor(Int, (val - low) / bin_size) + 1
        discrete_state[i] = clamp(discrete_state[i], 1, num_bins[i])
    end
    return Tuple(discrete_state)
end

# Visualization using Plots.jl
# Overload plot for the environment
function Plots.plot(env::CartPoleEnv; size=(400, 300))
    x = env.state[1]
    theta = env.state[3]
    pole_length = 2 * env.params.halflength
    
    p = plot(xlim=(-3, 3), ylim=(-0.5, 2.5), aspect_ratio=1, legend=false,
             title="CartPole (t=$(env.t))", size=size)
    
    # Ground line
    plot!(p, [-3, 3], [0, 0], color=:black, linewidth=2)
    
    # Cart (rectangle)
    cart_width = 0.8
    cart_height = 0.4
    cart_shape = Shape([x - cart_width/2, x + cart_width/2, x + cart_width/2, x - cart_width/2],
                       [0, 0, cart_height, cart_height])
    plot!(p, cart_shape, color=:blue, fill=true)
    
    # Pole (line from cart top to pole end)
    pole_x_end = x - pole_length * sin(theta)
    pole_y_end = cart_height + pole_length * cos(theta)
    plot!(p, [x, pole_x_end], [cart_height, pole_y_end], color=:red, linewidth=5)
    
    # Force arrow (if last_action is set)
    if env.last_action !== nothing
        arrow_length = 0.5
        arrow_y = cart_height / 2
        if env.last_action == 1  # Right (positive force)
            plot!(p, [x, x + arrow_length], [arrow_y, arrow_y], arrow=:closed, color=:green, linewidth=3)
        elseif env.last_action == 0  # Left (negative force)
            plot!(p, [x, x - arrow_length], [arrow_y, arrow_y], arrow=:closed, color=:green, linewidth=3)
        end
    end
    
    return p
end

# # Example of a random force application:
# env = CartPoleEnv()
# reset!(env)
# for t in 1:200
#     action = rand(0:1)  # Random policy
#     state, reward, done = step!(env, action)
#     display(plot(env))
#     sleep(0.05)
#     if done
#         break
#     end
# end