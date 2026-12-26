---
layout: project
title: Procedural Terrain Generation
description: Perlin noise terrain in C++, drawn from scratch with clipping and a Z-buffer.
summary: Perlin-noise terrain in C++, rasterized from scratch (putpixel) with Bresenham lines, surface fill, 2D clipping, and a Z-buffer.
importance: 7
category: Engineering
year: 2022
tech:
  - C++
  - Perlin noise
  - SFML
github: https://github.com/avisekksarma/Procedural-Terrain-Generator
---

This program generates hills from Perlin noise in C++. I wrote the rasterizer from scratch instead of using a 3D engine, including Bresenham line drawing, surface fill, 2D clipping, and a Z-buffer. SFML handles the display.
