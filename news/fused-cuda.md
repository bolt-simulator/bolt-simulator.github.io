---
title: CUDA code generation
date: Dec 2026
summary: Bolt can now generate optimized CUDA kernels for a 5x speedup!
pr: https://github.com/willwng/bolt/pull/29
---

Inspired by the [NablaEngine](https://github.com/sailab-ai/NablaEngine), which generates native CUDA for MuJoCo physics simulations, we now updated Bolt to generate native CUDA code.

_Note that this feature is not fully feature-complete (e.g, muscle wrapping is not implemented), but we will rapidly work to feature parity with Bolt's Warp implementation._

## Why performance optimize in the first place?

A majority of the time spent in typical RL training loops was the simulation (up to 80%)! Even with a relatively large MLP policy, the simulation speed was still the bottleneck, so clearly we would get the biggest bang-for-buck by optimizing the simulator.

## Why generate native CUDA?

NVIDIA Warp makes it easy to write highly parallel code, but it doesn't give all the fine-level control over things like register usage, shared memory, and memory coalescing compared to hand-written CUDA. These optimizations often make the biggest difference between fast and blazingly fast GPU code. However, writing these optimizations is quite time-consuming and can lead to many bugs along the way.

At the same time, coding agents have become increasingly good at writing high-performance CUDA. Furthermore, _we already have a verifier_ (i.e., the reference Warp implementation), so it becomes a much easier task to allow the coding agents to try out many performance optimizations. With a verified implementation, it's now worth seeing how much faster an optimized implementation could be.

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

Using the example model provided in the repository, you can expect around a 5x
speedup over the Warp implementation.

<figure class="chart"><svg viewBox="0 0 640 330" role="img" aria-label="Real-time factor vs. number of parallel worlds, for Warp and fused CUDA"><line class="grid" x1="92" x2="520" y1="278.0" y2="278.0"/><text class="tick" x="82" y="282.0" text-anchor="end">0×</text><line class="grid" x1="92" x2="520" y1="149.0" y2="149.0"/><text class="tick" x="82" y="153.0" text-anchor="end">2,500×</text><line class="grid" x1="92" x2="520" y1="20.0" y2="20.0"/><text class="tick" x="82" y="24.0" text-anchor="end">5,000×</text><text class="tick" x="92.0" y="300" text-anchor="middle">256</text><text class="tick" x="177.6" y="300" text-anchor="middle">512</text><text class="tick" x="263.2" y="300" text-anchor="middle">1,024</text><text class="tick" x="348.8" y="300" text-anchor="middle">2,048</text><text class="tick" x="434.4" y="300" text-anchor="middle">4,096</text><text class="tick" x="520.0" y="300" text-anchor="middle">8,192</text><text class="axis" x="306.0" y="324" text-anchor="middle">Parallel worlds</text><text class="axis" transform="translate(16 149.0) rotate(-90)" text-anchor="middle">Real-time factor</text><polyline class="line warp" points="92.0,273.4 177.6,269.8 227.7,268.8 263.2,265.9 313.3,258.0 348.8,255.3 398.9,249.3 434.4,241.0 484.5,236.4 520.0,231.3"/><g class="pt warp"><title>Warp, 256 worlds: 89× real-time factor</title><circle class="hit" cx="92.0" cy="273.4" r="10"/><circle cx="92.0" cy="273.4" r="4"/></g><g class="pt warp"><title>Warp, 512 worlds: 158× real-time factor</title><circle class="hit" cx="177.6" cy="269.8" r="10"/><circle cx="177.6" cy="269.8" r="4"/></g><g class="pt warp"><title>Warp, 768 worlds: 178× real-time factor</title><circle class="hit" cx="227.7" cy="268.8" r="10"/><circle cx="227.7" cy="268.8" r="4"/></g><g class="pt warp"><title>Warp, 1,024 worlds: 234× real-time factor</title><circle class="hit" cx="263.2" cy="265.9" r="10"/><circle cx="263.2" cy="265.9" r="4"/></g><g class="pt warp"><title>Warp, 1,536 worlds: 387× real-time factor</title><circle class="hit" cx="313.3" cy="258.0" r="10"/><circle cx="313.3" cy="258.0" r="4"/></g><g class="pt warp"><title>Warp, 2,048 worlds: 439× real-time factor</title><circle class="hit" cx="348.8" cy="255.3" r="10"/><circle cx="348.8" cy="255.3" r="4"/></g><g class="pt warp"><title>Warp, 3,072 worlds: 556× real-time factor</title><circle class="hit" cx="398.9" cy="249.3" r="10"/><circle cx="398.9" cy="249.3" r="4"/></g><g class="pt warp"><title>Warp, 4,096 worlds: 718× real-time factor</title><circle class="hit" cx="434.4" cy="241.0" r="10"/><circle cx="434.4" cy="241.0" r="4"/></g><g class="pt warp"><title>Warp, 6,144 worlds: 807× real-time factor</title><circle class="hit" cx="484.5" cy="236.4" r="10"/><circle cx="484.5" cy="236.4" r="4"/></g><g class="pt warp"><title>Warp, 8,192 worlds: 906× real-time factor</title><circle class="hit" cx="520.0" cy="231.3" r="10"/><circle cx="520.0" cy="231.3" r="4"/></g><text class="label" x="532.0" y="236.3">Warp</text><polyline class="line fused" points="92.0,258.2 177.6,241.3 227.7,234.8 263.2,222.7 313.3,187.6 348.8,168.5 398.9,141.7 434.4,90.3 484.5,77.0 520.0,46.1"/><g class="pt fused"><title>Fused CUDA, 256 worlds: 383× real-time factor</title><circle class="hit" cx="92.0" cy="258.2" r="10"/><circle cx="92.0" cy="258.2" r="4"/></g><g class="pt fused"><title>Fused CUDA, 512 worlds: 712× real-time factor</title><circle class="hit" cx="177.6" cy="241.3" r="10"/><circle cx="177.6" cy="241.3" r="4"/></g><g class="pt fused"><title>Fused CUDA, 768 worlds: 838× real-time factor</title><circle class="hit" cx="227.7" cy="234.8" r="10"/><circle cx="227.7" cy="234.8" r="4"/></g><g class="pt fused"><title>Fused CUDA, 1,024 worlds: 1,071× real-time factor</title><circle class="hit" cx="263.2" cy="222.7" r="10"/><circle cx="263.2" cy="222.7" r="4"/></g><g class="pt fused"><title>Fused CUDA, 1,536 worlds: 1,751× real-time factor</title><circle class="hit" cx="313.3" cy="187.6" r="10"/><circle cx="313.3" cy="187.6" r="4"/></g><g class="pt fused"><title>Fused CUDA, 2,048 worlds: 2,122× real-time factor</title><circle class="hit" cx="348.8" cy="168.5" r="10"/><circle cx="348.8" cy="168.5" r="4"/></g><g class="pt fused"><title>Fused CUDA, 3,072 worlds: 2,641× real-time factor</title><circle class="hit" cx="398.9" cy="141.7" r="10"/><circle cx="398.9" cy="141.7" r="4"/></g><g class="pt fused"><title>Fused CUDA, 4,096 worlds: 3,638× real-time factor</title><circle class="hit" cx="434.4" cy="90.3" r="10"/><circle cx="434.4" cy="90.3" r="4"/></g><g class="pt fused"><title>Fused CUDA, 6,144 worlds: 3,896× real-time factor</title><circle class="hit" cx="484.5" cy="77.0" r="10"/><circle cx="484.5" cy="77.0" r="4"/></g><g class="pt fused"><title>Fused CUDA, 8,192 worlds: 4,494× real-time factor</title><circle class="hit" cx="520.0" cy="46.1" r="10"/><circle cx="520.0" cy="46.1" r="4"/></g><text class="label" x="532.0" y="51.1">Fused CUDA</text></svg><figcaption>Timed on an NVIDIA RTX PRO 6000</figcaption></figure>
