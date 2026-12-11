---
title: CUDA code generation
date: Dec 2026
summary: Bolt can now generate optimized CUDA kernels for a 5-7x speedup!
pr: https://github.com/willwng/bolt/pull/29
---

Inspired by the [NablaEngine](https://github.com/sailab-ai/NablaEngine), which generates native CUDA for MuJoCo physics simulations, we now updated Bolt to generate native CUDA code.

*This is, of course, an opt-in feature and we will continue to develop on Bolt's Warp implementation.*

## Why was the Nvidia Warp implementation holding us back? 
A majority of the time spent in typical RL training loops was spent on the simulation (up to 80%!). Even with a relatively large MLP policy, the simulation speed was the bottleneck. We would get the biggest bang-for-buck from optimizing the simulator.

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

## What kind of speedup can I expect?
Using the sprinter model used in our publication, you can expect around a 5-7x 
speedup over the Warp implementation.
<figure class="chart"><svg viewBox="0 0 640 330" role="img" aria-label="Speedup of fused CUDA over Warp vs. number of parallel worlds"><line class="grid" x1="64" x2="584" y1="278.0" y2="278.0"/><text class="tick" x="54" y="282.0" text-anchor="end">0×</text><line class="grid" x1="64" x2="584" y1="222.7" y2="222.7"/><text class="tick" x="54" y="226.7" text-anchor="end">2×</text><line class="grid" x1="64" x2="584" y1="167.4" y2="167.4"/><text class="tick" x="54" y="171.4" text-anchor="end">4×</text><line class="grid" x1="64" x2="584" y1="112.2" y2="112.2"/><text class="tick" x="54" y="116.2" text-anchor="end">6×</text><line class="grid" x1="64" x2="584" y1="56.9" y2="56.9"/><text class="tick" x="54" y="60.9" text-anchor="end">8×</text><text class="axis" x="18" y="167.4" text-anchor="middle" font-weight="bold" transform="rotate(-90 18 167.4)">Speedup</text><text class="tick" x="64.0" y="300" text-anchor="middle">256</text><text class="tick" x="168.0" y="300" text-anchor="middle">512</text><text class="tick" x="272.0" y="300" text-anchor="middle">1,024</text><text class="tick" x="376.0" y="300" text-anchor="middle">2,048</text><text class="tick" x="480.0" y="300" text-anchor="middle">4,096</text><text class="tick" x="584.0" y="300" text-anchor="middle">8,192</text><text class="axis" x="324.0" y="324" text-anchor="middle" font-weight="bold">Parallel worlds</text><polyline class="line fused" points="64.0,128.8 168.0,120.5 228.8,120.5 272.0,114.9 332.8,98.4 376.0,76.2 436.8,95.6 480.0,76.2 540.8,90.1 584.0,95.6"/><g class="pt fused"><title>256 worlds: 5.4× speedup over Warp</title><circle class="hit" cx="64.0" cy="128.8" r="12"/><circle cx="64.0" cy="128.8" r="4.5"/></g><g class="pt fused"><title>512 worlds: 5.7× speedup over Warp</title><circle class="hit" cx="168.0" cy="120.5" r="12"/><circle cx="168.0" cy="120.5" r="4.5"/></g><g class="pt fused"><title>768 worlds: 5.7× speedup over Warp</title><circle class="hit" cx="228.8" cy="120.5" r="12"/><circle cx="228.8" cy="120.5" r="4.5"/></g><g class="pt fused"><title>1,024 worlds: 5.9× speedup over Warp</title><circle class="hit" cx="272.0" cy="114.9" r="12"/><circle cx="272.0" cy="114.9" r="4.5"/></g><g class="pt fused"><title>1,536 worlds: 6.5× speedup over Warp</title><circle class="hit" cx="332.8" cy="98.4" r="12"/><circle cx="332.8" cy="98.4" r="4.5"/></g><g class="pt fused"><title>2,048 worlds: 7.3× speedup over Warp</title><circle class="hit" cx="376.0" cy="76.2" r="12"/><circle cx="376.0" cy="76.2" r="4.5"/></g><g class="pt fused"><title>3,072 worlds: 6.6× speedup over Warp</title><circle class="hit" cx="436.8" cy="95.6" r="12"/><circle cx="436.8" cy="95.6" r="4.5"/></g><g class="pt fused"><title>4,096 worlds: 7.3× speedup over Warp</title><circle class="hit" cx="480.0" cy="76.2" r="12"/><circle cx="480.0" cy="76.2" r="4.5"/></g><g class="pt fused"><title>6,144 worlds: 6.8× speedup over Warp</title><circle class="hit" cx="540.8" cy="90.1" r="12"/><circle cx="540.8" cy="90.1" r="4.5"/></g><g class="pt fused"><title>8,192 worlds: 6.6× speedup over Warp</title><circle class="hit" cx="584.0" cy="95.6" r="12"/><circle cx="584.0" cy="95.6" r="4.5"/></g></svg></figure>
