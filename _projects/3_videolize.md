---
layout: project
title: Videolize
description: Turns a script into a short video by interpolating in the latent space of Stable Diffusion. First place in GenAI, LOCUS Hack-A-Week 2023.
summary: Turns a written script into a short video by generating scene frames with Stable Diffusion and interpolating along the latent hypersphere.
importance: 3
category: Research
year: 2023
venue: 1st place, GenAI, LOCUS Hack-A-Week
tech:
  - PyTorch
  - Stable Diffusion
  - Gemini
github: https://github.com/mnjkhtri/slerp-diffusion
---

Videolize takes a written script and makes a short video from it.

It first generates the key scenes with Stable Diffusion. To move between scenes, it uses spherical linear interpolation (slerp) in the diffusion latent space, then FiLM to smooth the frames, aiming for 24 FPS. The audio is generated from text prompts and synced with the video at the end.

The code is in [mnjkhtri/slerp-diffusion](https://github.com/mnjkhtri/slerp-diffusion).

It won first place in the GenAI category at LOCUS Hack-A-Week 2023.
