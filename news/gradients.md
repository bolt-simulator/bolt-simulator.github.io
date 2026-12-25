---
title: Bolt meets gradients!
date: Dec 2026
summary: Just in time for the holidays, we've made Bolt's physics differentiable!
pr: https://github.com/willwng/bolt/pull/30
---

We recently added support for providing gradients to PyTorch; this feature is available in both the Warp and CUDA implementations of Bolt.

## Who needs gradients?

Training reinforcement learning policies with first-order gradients has been shown to improve both convergence rates and asymptotic performance (see [SuperMimic](https://supermimic.github.io), [DiffNeuSim](https://diffneusim.neumove.org), [NablaMimic](https://sailab.ai/nablamimic/), [Short-Horizon Actor-Critic](https://arxiv.org/abs/2204.07137), and [Adaptive Horizon Actor-Critic](https://adaptive-horizon-actor-critic.github.io), to name a few).

We've found gradient-based RL to be particularly performant for **motion imitation.** Here are a few motions (retargeted from [MuscleMimic](https://github.com/amathislab/musclemimic)) we trained one policy to imitate using SAPO, all in under an hour: 

<figure class="motion-comparison">
<div class="motion-row">
<div>
<strong>Air kick → 360° twist</strong>
<video width="840" height="540" style="--frame-width: 840; --frame-height: 436; --frame-y: 65%" muted loop playsinline preload="metadata" poster="../assets/imitation/kick.jpg" src="../assets/imitation/kick.mp4" aria-label="Air kick → 360° twist, reference and Policy"></video>
<div class="motion-labels"><span>Reference</span><span>Policy</span></div>
</div>
<div>
<strong>Dance → 180° turn</strong>
<video width="1008" height="540" style="--frame-width: 1008; --frame-height: 404; --frame-y: 74%" muted loop playsinline preload="metadata" poster="../assets/imitation/dance.jpg" src="../assets/imitation/dance.mp4" aria-label="Dance → 180° turn, reference and Policy"></video>
<div class="motion-labels"><span>Reference</span><span>Policy</span></div>
</div>
<div>
<strong>Jump twist → stand</strong>
<video width="840" height="540" style="--frame-width: 840; --frame-height: 460; --frame-y: 55%" muted loop playsinline preload="metadata" poster="../assets/imitation/jump.jpg" src="../assets/imitation/jump.mp4" aria-label="Jump twist → stand, reference and Policy"></video>
<div class="motion-labels"><span>Reference</span><span>Policy</span></div>
</div>
</div>
</figure>

<!-- Here's a comparison of training a model to imitate a 2.5s clip of 5 m/s running:

<figure>
<div style="display:flex;align-items:center;justify-content:center;gap:clamp(6px,2vw,20px)">
<img style="min-width:0;max-width:460px" src="../assets/imitation-samples.svg" alt="After 4.096 million transitions, SAPO scored 0.537, compared to 0.296 for PPO.">
<div style="display:grid;gap:10px;font-size:clamp(11px,2vw,15px);font-weight:500;flex:none">
<span style="display:flex;align-items:center;gap:7px;color:#6656ba"><svg width="28" height="10" aria-hidden="true"><path d="M0 5H28" stroke="currentColor" stroke-width="2.4" stroke-dasharray="9 3"/><circle cx="14" cy="5" r="3" fill="currentColor"/></svg>PPO</span>
<span style="display:flex;align-items:center;gap:7px;color:#047973"><svg width="28" height="10" aria-hidden="true"><path d="M0 5H28" stroke="currentColor" stroke-width="2.4" stroke-dasharray="none"/><circle cx="14" cy="5" r="3" fill="currentColor"/></svg>SAPO</span>
</div>
</div>
<figcaption style="font-size:14px;color:var(--muted);margin-top:12px">To compute the tracking score, we started the simulation from random possible starting frames and computed the mean reward for the rest of the clip. We then averaged these scores across all starts. For early terminations, we assigned a reward of zero to each remaining frame.</figcaption>
</figure> -->

Note that we haven't been able to use gradient-based RL to beat vanilla PPO on more "underspecified" tasks like the 100 m dash (yet!). *Perhaps the dense rewards from motion imitation provide more informative gradients?*  



## Differentiating through adaptive integration

A majority of physics simulators, especially many-world batch simulators, use a fixed-step integrator. This naturally keeps workloads balanced across worlds and allows us to know the number of substeps ahead of time.

Bolt uses error-controlled integration, so the number of substeps can vary drastically between worlds depending on the current dynamics. This makes computing gradients across "RL timesteps" (the time between policy queries) trickier.

To handle adaptive integration, our solution is to record the size of each accepted substep for each world during the forward pass. To save memory, we store the simulation state at each accepted substep and recompute the intermediate quantities as we replay the substeps in reverse order during the backward pass. We treat the substep sizes as constants and therefore don't need to differentiate through the error estimates or rejected trials.

## Example usage

Say we'd like to train a policy to match the joint positions in the next frame of a reference motion (`target_q`). For simplicity, we'll use the current joint positions as observations and the muscle excitations as actions. 

Here's how we'd normally advance the simulation by one RL timestep:

```python
import bolt

dt = 1 / 100
with torch.no_grad():
    q = bolt.joint_positions(d)

    action = policy(obs=q)

    bolt.muscle_excitations(d).copy_(action)
    bolt.increment_next_time(m, d, dt)
    bolt.step(m, d)
    bolt.check_integration(d)

    reward = -(q - target_q).square().mean()

# Continue RL training
```

Here's what we would change to backpropagate through the same timestep: we would use the new API to build a `Simulator` object and pass the action directly to `Simulator.step()`, which returns the updated state.

```python
import bolt.differentiable as dbolt

dt = 1 / 100
sim = dbolt.Simulator(m, d.nworld)

state = sim.state(d)
action = policy(obs=state.q)

state = sim.step(state, action, dt)
reward = -(state.q - target_q).square().mean()

optimizer.zero_grad()
(-reward).backward()
optimizer.step()
```

To train over multiple timesteps, we'd pass the returned `state` into the next call to `sim.step()` and accumulate the rewards before calling `backward()`. Bolt keeps track of the adaptive integrator's history in `state`.

## Validation against finite differences

To validate the analytical gradients, we compared them to central finite differences. The table below shows the relative error in the directional derivatives (the L2 norm of the difference divided by the L2 norm of the finite difference estimates).

<div style="width: fit-content; max-width: 100%; margin-inline: auto; overflow-x: auto;">

| Perturbed value | Warp | CUDA |
| :--- | ---: | ---: |
| Initial joint positions | 0.0119% | 0.0144% |
| Initial joint velocities | 0.0049% | 0.0065% |
| Joint torques | 0.0090% | 0.0365% |
| Muscle excitations without ground contact | 0.347% | 0.447% |
| Muscle excitations with ground contact | 0.126% | 0.498% |
| Joint torques (adaptive Euler) | 0.0025% | 0.0034% |
| Motor commands (adaptive Euler) | 0.0083% | 0.0044% |
| Muscle excitations (adaptive Euler) | 0.223% | 0.200% |

</div>
