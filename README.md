<div align="center">

# ⚡ vie-eclair

### Conway's Game of Life, a billion cells wide.

**16 billion cells × 1 million generations in 3.5 seconds, on a desktop PC.**

![Rust](https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-0-2ea44f?style=for-the-badge)
![OpenCL](https://img.shields.io/badge/GPU-OpenCL-ed1c24?style=for-the-badge)
![AVX2](https://img.shields.io/badge/CPU-AVX2-0071c5?style=for-the-badge)

[Quick start](#-quick-start) · [Benchmarks](#-benchmarks) · [How it works](#-how-it-works) · [Limits](#-the-honest-part)

</div>

---

*Vie éclair* is French for "lightning life". Every result is **exact**: no approximation, no sampling.

- 🌍 **Huge grids**: a full torus 1,000,000,000 cells wide
- ⏩ **Huge time jumps**: up to 2^100 generations on an infinite plane
- 🎮 **GPU + CPU tag team**: the GPU handles the chaos, the CPU finishes the quiet part
- 📦 **Zero crates**: just Rust and one OpenCL kernel

## 🚀 Quick start

You need **Windows**, Rust and an AVX2 CPU. The GPU engine also needs an OpenCL driver.

```powershell
git clone https://github.com/TidyMaze/vie-eclair
cd vie-eclair
cargo build --release
```

```powershell
# A billion cells wide, a million generations
.\target\release\vie-eclair.exe dense --width 1e9 --height 16 --gens 1e6

# Send a glider 4 billion generations into the future, then look at it
.\target\release\vie-eclair.exe run motifs\planeur.rle --gens 4e9 --view 999999995,999999995
```

> The 1e9 × 16 run needs about 4 GB of RAM and as much video memory. Start smaller if you have less.

### Pick your engine

| Engine | Command | Best for |
|---|---|---|
| 🧠 Parallel HashLife | `run` | infinite plane, any pattern, up to 2^100 generations |
| 🔥 GPU, then CPU | `dense` | full torus, any duration, switches automatically |
| 🎮 GPU only | `dense --engine gpu` | full torus, a few thousand generations |
| 💻 CPU only | `dense --engine cpu` | no GPU around |

Options: `--threads N`, `--low` (low priority), `--out F.rle`, `--in F.rle` (dense), `--mem GiB` (run).
The command-line messages and code comments are in French.

## 📊 Benchmarks

Ryzen 7 5800XT + RX 9060 XT, 28 December 2026. **The machine was busy with other work** and the program ran at low
priority, with one or two runs per line. Read these as orders of magnitude.

### vs Golly 5.1

`bgolly` with its default settings and 6 GiB, whole process, identical final populations. **Bold** = fastest.

| Infinite plane | vie-eclair, 1 thread | vie-eclair, 16 threads | Golly HashLife | Golly QuickLife |
|---|---|---|---|---|
| 2000² soup, 1,000 gens | 0.39 s | **0.16 s** | | 0.45 s |
| 2000² soup, 16,384 gens | 0.91 s | **0.33 s** | 28.1 s | 1.00 s |
| 2000² soup, 1,000,000 gens | 0.92 s | **0.27 s** | 25.9 s | 14.2 s |
| acorn, 2^20 gens | **0.021 s** | 0.023 s | 0.051 s | |
| slide-breeder, 2^20 gens | **0.087 s** | 0.094 s | 0.22 s | |
| ordovician-radiation, 2^17 gens | 0.088 s | **0.087 s** | 0.25 s | |
| metapixel-galaxy, 2^20 gens | 1.04 s | **0.92 s** | 2.06 s | |
| Gosper gun, 2^60 gens | 0.018 s | 0.018 s | **0.016 s** | |

| Full torus | vie-eclair | Golly QuickLife |
|---|---|---|
| 4096², 960 gens | **0.60 s** | 6.7 s |
| 4096², 10,000 gens | **0.74 s** | 22.1 s |
| 1e6 × 16, 10,000 gens | **0.60 s** | > 280 s |
| 4096², 1,000,000 gens | **0.71 s** | > 280 s |

Golly is built for the infinite plane first, so the torus is probably a bad case for it.

### One million generations

Random start at 37.5 % density, automatic engine, whole process, best of two.

| Grid | Time |
|---|---|
| 1,000,000,000 × 16 | **3.52 s** |
| 1,000,000,000 × 32 | **10.5 s** |
| 65,536 × 65,536 | **5.97 s** |

The same numbers as charts: [`resultats/index.html`](resultats/index.html) (in French).

### Raw throughput

Step-by-step computation on different hardware. Published numbers come from
[binary-banter](https://binary-banter.github.io/game-of-life) (2023).

| | Hardware | Cells/s |
|---|---|---|
| Published, GPU | NVIDIA A40 (CUDA) | **11.7e12** |
| Published, GPU | RX 7900 XTX (OpenCL) | 8.9e12 |
| ⚡ vie-eclair, GPU | RX 9060 XT, shared with another job | 8.3e12 (5.8e12 on 65,536²) |
| ⚡ vie-eclair, CPU | Ryzen 7 5800XT, 8 cores, busy | 0.88e12 |
| Published, CPU | i9-11900K, 8 cores | 0.30e12 |

## 🧬 How it works

```mermaid
flowchart LR
    A[Random soup] --> B[GPU<br/>every tile]
    B -->|activity drops| C[GPU<br/>finer tiles, active only]
    C -->|almost quiet| D[CPU AVX2<br/>last active zones]
    D --> E[Exact result]
```

1. **Skip what doesn't change.** A tile that comes back to the same state two passes later, surroundings included, is
   not recomputed.
2. **Zoom in as things calm down.** The GPU moves to finer and finer tiles as activity drops.
3. **Wake only when needed.** A tile wakes its neighbour only if their shared edge changed.
4. **Retire oscillators.** An isolated periodic island leaves the computation, and comes back if anything approaches.

On the infinite plane, a parallel HashLife shares one lock-free table between all threads.

## 🔍 The honest part

- **"Fastest ever" is not proven.** The published A40 result has higher raw throughput.
- **The long-run speed relies on the soup settling down**, which random soups do. A pattern that stays chaotic
  everywhere runs at raw GPU speed.
- **A random billion × billion grid is impossible**: it would take 125 PB. HashLife can handle that size only if the
  pattern is sparse or regular.
- **Windows only** for now: the program calls Windows directly to load OpenCL.
- Dense grids need a width that is a multiple of 64, and `2 × width × height / 8` bytes of RAM. The GPU needs as much
  video memory.
- `run` reads RLE files in B3/S23 only, not Golly's macrocell format.

## ✅ Tests

```powershell
.\target\release\vie-eclair.exe test --gpu
```

Random grids against a naive version, tile skipping against full recomputation, islands retired and then hit,
HashLife against the dense engine, forced garbage collection, and patterns with known populations.

## 📄 License

[MIT](LICENSE)
