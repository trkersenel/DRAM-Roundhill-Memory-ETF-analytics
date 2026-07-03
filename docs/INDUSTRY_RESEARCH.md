# Industry Research — How the Memory Business Works (and Why DRAM Moves)

*This document is the narrative backbone of the project: the causal chains that the
data pages quantify. Sources at the bottom; forward-looking statements carry the
confidence labels used in `data/research/industry_timeline.csv`.*

## 1. How AI demand affects memory prices

Large-model training and inference are **memory-bandwidth-bound**. An H100-class GPU
shipped with 80GB of HBM; Blackwell (2024) moved to 192GB; Blackwell Ultra (2025)
288GB; Rubin (2026) pairs HBM4 with still higher stack counts. Three consequences:

1. **Bit demand**: each accelerator generation carries 1.5-2.4x the memory of the
   last, and unit shipments are growing simultaneously — multiplicative demand.
2. **Capacity absorption**: an HBM wafer consumes roughly **3x the fab capacity** of
   a standard DRAM wafer (larger dies, TSV stacking, lower yields). Suppliers moving
   lines to HBM mechanically restrict conventional DRAM supply — which is why
   *commodity* DRAM prices surged in 2025 even as suppliers chased HBM.
3. **Pricing power**: HBM sells at multiples of commodity DRAM per bit and is
   contracted years ahead (Micron declared HBM "sold out" through 2025 in mid-2024).

## 2. Why HBM demand matters disproportionately to this ETF

SK Hynix (~25% of fund) derives the majority of its operating profit from HBM;
Micron's investment case is its HBM share ramp; Samsung's 2024-2025 discount to
peers was precisely its HBM qualification lag. The fund is, in effect, a **leveraged
bet on the HBM order book**.

## 3. Why data centers need DRAM (not just HBM)

Every AI server also carries 1-2TB of conventional server DRAM (plus CXL-attached
expansion later this decade), and storage tiers of NAND. TrendForce-style estimates
put AI-server DRAM content at **5-8x** a standard server. Data-center construction
is therefore a demand signal for the *whole* fund, not only the HBM names.

## 4. Supply mechanics: fabs, cycles, oversupply

Memory is the purest boom-bust industry in tech because supply arrives in
billion-dollar, multi-year lumps:

- **Shortage phase** (2024-2026): demand surprises upward; fabs run full; prices and
  margins explode (SK Hynix record profits 2025).
- **Investment phase** (now): high prices fund new fabs — see `fabs.csv`: Micron
  Boise 2027, SK Hynix Yongin 2027, Indiana packaging 2028, Samsung capacity 2026+.
- **Oversupply phase** (historical: 2019, 2022-23): capacity lands together just as
  demand digests; prices fall below cash cost; equities draw down 50-70%.
- The dashboard's monthly-return heatmap and drawdown chart show these regimes; the
  Future Fabs page maps when the next supply wave lands (2028-2030 is the watch
  window — Medium confidence).

**Company-specific transmission:**
- **Micron earnings** are the cycle's bellwether (reports a month early, US
  disclosure standards) — its >2.5σ days move the basket same-direction 98.7% of
  the time (computed in `src/analysis/events.py`).
- **Samsung** is the swing producer: its capex discipline (or price war, as in
  2018-19) historically decides cycle length.
- **SK Hynix** is the AI-infrastructure pure-play: NVIDIA qualification news and
  HBM roadmap execution reprice it — and thus a quarter of the fund — directly.

## 5. Policy layer

- **US export controls** (Oct-2022, Oct-2023, Dec-2024 HBM rules): cut China revenue
  but also curb China's CXMT from adding global supply — mixed sign for prices.
- **CHIPS Act**: Micron's $6.1B award underwrites the first new US DRAM fabs in two
  decades (Boise 2027, Clay NY ~2030).
- **Tariffs** (2025 cycle): raise costs across a Korea/Taiwan/Japan-centered supply
  chain; the Apr-2025 announcements produced a ~10% semi drawdown before exemptions.

## 6. Physical risk

Memory fabs cluster on fault lines (Taiwan, Japan) and run 24/7: the Apr-2024 Taiwan
M7.4 quake and the Kioxia 2022 contamination each *raised* memory prices by
destroying in-process supply — a peculiarity worth remembering: **moderate supply
shocks are often positive for memory equities.**

## 7. The 2026-2032 calendar (see Industry Timeline page for the full sourced list)

| Window | Event | Confidence |
|---|---|---|
| 2026 H1 | HBM4 mass production (SK Hynix, Samsung) | High (accelerated to Feb-2026 per Dec-2025 reporting) |
| 2026 H2 | NVIDIA Rubin launch; 16-Hi HBM4 orders | High |
| 2027 | Micron Boise ID1 first DRAM output; TSMC AZ Fab 2 production | High |
| 2027-28 | Rubin Ultra + HBM4E | Medium |
| 2028 | SK Hynix Indiana HBM packaging; PCIe Gen7 devices | High / Medium |
| 2028-29 | DDR6 server adoption; CXL memory pooling mainstream | Medium |
| 2030+ | Micron NY fabs; Samsung/SK Hynix Yongin mega-clusters | Medium/Low |

## Sources

- Company IR & newsrooms: Micron, SK Hynix, Samsung, TSMC, Intel, Kioxia, Roundhill
- NVIDIA GTC keynotes 2024/2025 (Blackwell, Rubin roadmaps)
- TrendForce price surveys & HBM market-share reports (2024-2026)
- Tom's Hardware — Micron NY/Idaho timeline reporting (Dec-2025)
- DigiTimes — HBM4 acceleration to early 2026 (Dec-2025)
- TweakTown — 16-Hi HBM4 supply competition (Jan-2026)
- DataCenterDynamics — Samsung/SK Hynix 2026 capacity expansion
- US Commerce Department — Dec-2024 HBM export rules; CHIPS for America awards
- Construction/fab trackers: Z2Data, Blackridge Research, SemiEngineering fab reports
