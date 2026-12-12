---
title: CUDA code generation
date: Dec 2026
summary: Bolt can now generate optimized CUDA kernels for a 5-7x speedup!
pr: https://github.com/willwng/bolt/pull/29
---

Inspired by the [NablaEngine](https://github.com/sailab-ai/NablaEngine), which generates native CUDA for MuJoCo physics simulations, we now updated Bolt to generate native CUDA code.

*Note that this feature is not fully feature-complete (e.g, muscle wrapping is not implemented), but we will rapidly work to feature parity with Bolt's Warp implementation.*

## Why performance optimize in the first place?
A majority of the time spent in typical RL training loops was the simulation (up to 80%)! Even with a relatively large MLP policy, the simulation speed was still the bottleneck, so clearly we would get the biggest bang-for-buck by optimizing the simulator.

## Why generate native CUDA?

NVIDIA Warp makes it easy to write highly parallel code, but it doesn't give all the fine-level control over things like register usage, shared memory, and memory coalescing compared to hand-written CUDA. These optimizations often make the biggest difference between fast and blazingly fast GPU code. However, writing these optimizations is quite time-consuming and can lead to many bugs along the way.

At the same time, coding agents have become increasingly good at writing high-performance CUDA. Furthermore, *we already have a verifier* (i.e., the reference Warp implementation), so it becomes a much easier task to allow the coding agents to try out many performance optimizations. With a verified implementation, it's now worth seeing how much faster an optimized implementation could be.


## How to use the new CUDA implementation
It's as simple as setting `fused=True` when loading your OpenSim model:
```python
load_result = bolt.load_model(
    model_path=model_path,
    n_worlds=self.num_worlds,
    ...
    fused=True, # generate me CUDA code!
)
```

<!-- ## What kind of speedup can I expect?
Using the sprinter model used in our publication, you can expect around a 5-7x 
speedup over the Warp implementation.

<figure class="chart"><svg viewBox="0 0 640 330" role="img" aria-label="Simulation speed as a multiple of real time vs. number of worlds, for Warp and fused CUDA"><line class="grid" x1="56" x2="510" y1="278.0" y2="278.0"/><text class="tick" x="46" y="282.0" text-anchor="end">0×</text><line class="grid" x1="56" x2="510" y1="204.3" y2="204.3"/><text class="tick" x="46" y="208.3" text-anchor="end">400×</text><line class="grid" x1="56" x2="510" y1="130.6" y2="130.6"/><text class="tick" x="46" y="134.6" text-anchor="end">800×</text><line class="grid" x1="56" x2="510" y1="56.9" y2="56.9"/><text class="tick" x="46" y="60.9" text-anchor="end">1,200×</text><text class="tick" x="56.0" y="300" text-anchor="middle">256</text><text class="tick" x="146.8" y="300" text-anchor="middle">512</text><text class="tick" x="237.6" y="300" text-anchor="middle">1,024</text><text class="tick" x="328.4" y="300" text-anchor="middle">2,048</text><text class="tick" x="419.2" y="300" text-anchor="middle">4,096</text><text class="tick" x="510.0" y="300" text-anchor="middle">8,192</text><text class="axis" x="283.0" y="324" text-anchor="middle">Parallel worlds</text><polyline class="line warp" points="56.0,273.0 146.8,268.4 199.9,264.4 237.6,261.0 290.7,257.4 328.4,253.9 381.5,249.1 419.2,247.4 472.3,245.8 510.0,244.8"/><g class="pt warp"><title>Warp, 256 worlds: 27× real time</title><circle class="hit" cx="56.0" cy="273.0" r="12"/><circle cx="56.0" cy="273.0" r="4.5"/></g><g class="pt warp"><title>Warp, 512 worlds: 52× real time</title><circle class="hit" cx="146.8" cy="268.4" r="12"/><circle cx="146.8" cy="268.4" r="4.5"/></g><g class="pt warp"><title>Warp, 768 worlds: 74× real time</title><circle class="hit" cx="199.9" cy="264.4" r="12"/><circle cx="199.9" cy="264.4" r="4.5"/></g><g class="pt warp"><title>Warp, 1,024 worlds: 92× real time</title><circle class="hit" cx="237.6" cy="261.0" r="12"/><circle cx="237.6" cy="261.0" r="4.5"/></g><g class="pt warp"><title>Warp, 1,536 worlds: 112× real time</title><circle class="hit" cx="290.7" cy="257.4" r="12"/><circle cx="290.7" cy="257.4" r="4.5"/></g><g class="pt warp"><title>Warp, 2,048 worlds: 131× real time</title><circle class="hit" cx="328.4" cy="253.9" r="12"/><circle cx="328.4" cy="253.9" r="4.5"/></g><g class="pt warp"><title>Warp, 3,072 worlds: 157× real time</title><circle class="hit" cx="381.5" cy="249.1" r="12"/><circle cx="381.5" cy="249.1" r="4.5"/></g><g class="pt warp"><title>Warp, 4,096 worlds: 166× real time</title><circle class="hit" cx="419.2" cy="247.4" r="12"/><circle cx="419.2" cy="247.4" r="4.5"/></g><g class="pt warp"><title>Warp, 6,144 worlds: 175× real time</title><circle class="hit" cx="472.3" cy="245.8" r="12"/><circle cx="472.3" cy="245.8" r="4.5"/></g><g class="pt warp"><title>Warp, 8,192 worlds: 180× real time</title><circle class="hit" cx="510.0" cy="244.8" r="12"/><circle cx="510.0" cy="244.8" r="4.5"/></g><text class="label" x="522.0" y="249.8">Warp</text><polyline class="line fused" points="56.0,250.5 146.8,222.9 199.9,200.6 237.6,177.6 290.7,143.3 328.4,102.0 381.5,86.0 419.2,55.2 472.3,59.8 510.0,58.7"/><g class="pt fused"><title>Fused CUDA, 256 worlds: 149× real time</title><circle class="hit" cx="56.0" cy="250.5" r="12"/><circle cx="56.0" cy="250.5" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 512 worlds: 299× real time</title><circle class="hit" cx="146.8" cy="222.9" r="12"/><circle cx="146.8" cy="222.9" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 768 worlds: 420× real time</title><circle class="hit" cx="199.9" cy="200.6" r="12"/><circle cx="199.9" cy="200.6" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 1,024 worlds: 545× real time</title><circle class="hit" cx="237.6" cy="177.6" r="12"/><circle cx="237.6" cy="177.6" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 1,536 worlds: 731× real time</title><circle class="hit" cx="290.7" cy="143.3" r="12"/><circle cx="290.7" cy="143.3" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 2,048 worlds: 955× real time</title><circle class="hit" cx="328.4" cy="102.0" r="12"/><circle cx="328.4" cy="102.0" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 3,072 worlds: 1,042× real time</title><circle class="hit" cx="381.5" cy="86.0" r="12"/><circle cx="381.5" cy="86.0" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 4,096 worlds: 1,209× real time</title><circle class="hit" cx="419.2" cy="55.2" r="12"/><circle cx="419.2" cy="55.2" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 6,144 worlds: 1,184× real time</title><circle class="hit" cx="472.3" cy="59.8" r="12"/><circle cx="472.3" cy="59.8" r="4.5"/></g><g class="pt fused"><title>Fused CUDA, 8,192 worlds: 1,190× real time</title><circle class="hit" cx="510.0" cy="58.7" r="12"/><circle cx="510.0" cy="58.7" r="4.5"/></g><text class="label" x="522.0" y="63.7">Fused CUDA</text></svg></figure> -->