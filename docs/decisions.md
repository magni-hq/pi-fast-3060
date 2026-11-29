# Decision log

Short record of significant engineering decisions and why.

## 2026-11-28

- **An engine written for the RTX 3060 8 GB (GA106, SM86).** The kernels other π0.5 engines rely on (FP8 and NVFP4 MMA, TMA
  bulk copies) do not exist on SM86, and the card's balance is unusual: 240 GB/s DRAM, no FP8/FP4, f32-accumulate f16 MMA
  at half rate. Roofline and plan: `docs/design.md`.
- **Hardware: the 8 GB RTX 3060, not the 12 GB one** (i5-9600K host, driver 580.126). The 12 GB card has a 192-bit bus
  (360 GB/s) and would overstate every bandwidth-bound number, so no latency result uses it.
