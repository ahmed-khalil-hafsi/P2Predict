# Case Study: Cloud Server Pricing (AWS, Azure, Google Cloud)

Cloud compute is the biggest line on many IT budgets that nobody benchmarks spec by spec. Teams compare providers, sign a commitment, and move on. But the provider is not where most of the price difference lives.

This case study prices **19,441 cloud servers**: 2,580 current-generation server types from AWS, Azure and Google Cloud, in nine cities all three serve. P2Predict learns what each spec is worth from the providers' own public list prices, then answers the questions an IT category manager or FinOps team actually asks: *What should this server cost? What am I paying for the city, the chip, the provider? Which servers charge more than their specs justify?*

Every number below was produced through P2Predict's MCP server, the same interface an AI agent uses, and then checked against a direct like-for-like comparison of the raw prices that uses no model at all.

## The Sourcing Question

Every cloud server is a bundle of the same few specs: how many processors (vCPUs), how much memory per processor, which chip maker (Intel, AMD or ARM), whether it has local SSD storage, whether it is a whole physical machine (bare metal), plus the provider and the city it runs in.

We trained a P2Predict model to answer:
1. What should a server with this spec cost per hour?
2. How much do the provider, the city and the chip maker each add?
3. Which server families are priced above what their specs justify?

---

## Part 1: Business Insights

### The Executive Summary

1. **The provider barely moves the price.** For an identical spec in the same city, Azure is priced the same as AWS (+0.1% median across 679 specs sold by all three) and Google Cloud is a few percent cheaper (−2.5%). Choosing a provider for price alone saves little.

2. **The city moves it a lot.** The same server costs **59% more in São Paulo** than in Virginia, 28% more in Tokyo, 25% in Sydney, 23% in Singapore, 19% in Frankfurt and 16% in London. Oregon costs the same as Virginia. Where latency and data-residency rules allow, the region is the biggest single lever on the bill.

   ![Same server, different city](assets/city_premium.png)

3. **The chip is a straight discount.** For the same spec on the same provider, **ARM servers (AWS Graviton, Azure Cobalt/Ampere, Google Axion) cost about 20% less than Intel**, and AMD about 10 to 13% less. P2Predict and the direct comparison agree almost exactly on ARM (−20.5% vs −19.8%).

   ![The chip moves the price; the provider barely does](assets/chip_and_provider.png)

4. **One server price in eight is more than 25% above what its specs justify, and almost all of them are specialist variants.** The families furthest above their spec-based price are each paying for something the eight specs don't capture: extra network bandwidth (AWS c7gn, c8gn, m8gn, r8gn; Google C4N), faster block storage (AWS m8gb, r8gb, m8ib), or high clock speed (AWS m8azn; Azure F-series AMD). That is **40 to 87% extra**. If the workload doesn't need that bandwidth or clock speed, it is money for nothing: the negotiation line, or the rightsizing line.

   ![Who charges more than the specs justify](assets/spec_premium.png)

5. **The best value sits on ARM and a few dense families.** Azure's ARM D-series (Dpls, Dplds) and AWS's Graviton storage and compute families (i4g, c6g) are about 20% below their spec-based price. Google's memory-dense M4 also prices low; treat that one as a lead to check, since very large memory sizes are thinly represented.

### Where to Trust the Model (and Where to Check)

P2Predict rates the model **trustworthy**: "Excellent accuracy and even-handed (it doesn't run systematically high or low)." A typical server is priced within about 12.5% of its list price, and that holds in every price band from under $0.20/hr to over $11/hr.

* **🟢 Trust the city and chip directions.** Every what-if on city, chip maker and provider comes back from P2Predict as *"the values you compared are common in the data, so the direction is solid. Treat the size as a guide."* The direct comparison backs that up: the model's sizes are close, and usually a little conservative (São Paulo +43% vs +59% measured).
* **🟢 Trust the spec-based benchmark for screening.** 86% of list prices sit within ±25% of what their specs justify, so the 12% that don't are a short, actionable list.
* **🔴 Don't use the model for the Mumbai premium.** It reads Mumbai/Pune 8% *cheaper* than Virginia; the direct comparison says 3% *dearer*. The direction is wrong here, so use the measured figure.
* **🔴 Don't quote the model's Google discount.** It says −9%; identical specs measure −2.5%. The direction agrees, the size doesn't.

### Worked Example: Pricing One Server

Take a mainstream server: **8 vCPUs, 32 GiB, Intel, on AWS in Virginia** (in AWS terms, an m7i.2xlarge, list price $0.4032/hr).

```text
  P2Predict's spec-based price:   $0.471 / hr
  90% likely range:               $0.348 – $0.637 / hr   (list price $0.403 sits inside it)
  P2Predict's read on the range:  "Moderate range — usable as a guide, but sanity-check it
                                   before you hold a supplier to it."
```

Because prices are modelled on a percentage scale, each spec's effect reads as a percentage on a typical server's price ($0.409/hr):

```text
  8 vCPUs (smaller than typical)       −63%
  Virginia                             −11%
  Intel                                +11%
  4 GiB per vCPU                        −8%
  No local SSD                          −6%
  Everything else                      within ±2%
```

### The What-If Questions

The same server, one change at a time, as an agent would ask P2Predict:

```text
  Switch to ARM                    saves 20.5%   $0.471 → $0.375 / hr
  Switch to AMD                    saves 13.4%   $0.471 → $0.408 / hr
  Run it in Frankfurt              adds  16.5%   $0.471 → $0.549 / hr
  Run it in São Paulo              adds  43.0%   $0.471 → $0.673 / hr
  Move it to Azure                 adds   0.4%   $0.471 → $0.473 / hr
  Double the memory (8 GiB/vCPU)   adds  27.5%   $0.471 → $0.600 / hr
  Add local SSD                    adds  16.5%   $0.471 → $0.549 / hr
```

And what an agent tells the user about the ARM switch, word for word from P2Predict:

> *"'cpu_vendor' moves the price less than the main specs, but the values you compared are common in the data, so the direction is solid. Treat the size as a guide and sanity-check it before you hold a supplier to it."*

---

## Part 2: Under the Hood

### Data

* **Source:** the open-source [ec2instances.info](https://github.com/vantage-sh/ec2instances.info) project (MIT license), which rebuilds each provider's public price list (AWS Price List API, Azure Retail Prices API, Google Cloud Billing Catalog) and joins it to the published server specs. Spot-checked against the providers' own pages: AWS m7i.large $0.1008/hr, Azure D2s v5 $0.096/hr, Google n2-standard-2 (us-east4) $0.1094/hr.
* **Price:** on-demand Linux list price, US$ per hour. Prices as of late November 2026.
* **Size:** 19,441 rows (AWS 8,688; Azure 6,554; Google Cloud 4,199), 2,580 server types.
* **Kept for a fair comparison:**
  * **Nine matched cities** where all three providers run a region: Virginia, Oregon/Washington, Frankfurt, London, Singapore, Tokyo, Mumbai/Pune, São Paulo, Sydney.
  * **Current generation only:** AWS "current", Azure v5 and newer, Google without the 2014-era N1.
  * **CPU servers only:** GPU, FPGA and AI-accelerator servers are excluded. Their price is mostly the accelerator model, which the Azure data does not name.
* **Specs (same meaning for every provider):** `vcpus`, `memory_per_vcpu`, `cpu_vendor` (Intel / AMD / ARM, plus "x86 (any)" for Google E2, where Google picks), `workload` (standard / burstable / storage-dense / hpc), `local_ssd`, `bare_metal`, `provider`, `metro`.
* **Why memory per vCPU, not "memory-optimized":** each provider labels its families differently (Google sells high-memory shapes as general purpose; AWS sells them as a memory-optimized family). The spec underneath is memory per vCPU, so that is what the model sees.

### Pipeline & Methodology

* **Interface:** trained and queried through P2Predict's MCP tools (`train`, `get_model_quality`, `explain`, `predict_interval`, `what_if`), the same calls an agent makes. See `_mcp.py`.
* **Target transformation:** `log_target="on"`. Cloud prices are multiplicative (a city or chip changes the price by a percentage at every size), so effects read as percentages and the likely ranges stay positive.
* **Algorithm selection:** cross-validated Ridge (R² 0.639), Random Forest (0.985) and **XGBoost (0.987, selected)**. Trees win here: price per vCPU is not constant across sizes and families, and 19,000 rows give trees plenty to learn from.
* **Outliers:** none removed. P2Predict flags 1,644 rows as price outliers (everything above $12.50/hr), but they are simply the largest legitimate servers. See the note in Limitations.
* **Intervals:** split-conformal, calibrated on held-back servers.

### Model Performance

| Metric | Result | What it means |
|---|---|---|
| **Holdout R²** | **0.977** | The eight specs explain almost all of the price variation. |
| **Typical error** | **12.5%** on 3,889 held-back servers | Stable across every price band (10 to 14%). |
| **MAE** | **$0.63/hr** | Average miss in dollars; large because prices run past $400/hr. |
| **Typical lean** | **−4.5%**, measurable to ±0.6% | Reads slightly low on a typical server, inside P2Predict's 5% materiality line. |
| **Verdict** | **trustworthy** | P2Predict's own judgment from the checks above. |

**What drives the price** (share of the model's attribution): vCPUs 71%, bare metal 13%, memory per vCPU 6%, workload 4%, chip maker 2.4%, local SSD 1.4%, city 0.9%, provider 0.7%.

Size dominates, which is exactly why this case study needed a fix in P2Predict's judgment layer (see below): the city and the chip are small shares of the *total* price variation, but they are large, reliable effects on any *given* server.

### What This Case Study Changed in P2Predict

Building it exposed two problems in `what_if`, fixed in [#50](https://github.com/ahmed-khalil-hafsi/P2Predict/pull/50):

1. **Well-supported findings were called "close to a guess".** P2Predict judged a what-if's reliability from the changed spec's share of overall importance. With vCPU count at 71%, every city, chip and provider swap read "barely represented in this data, so the direction here is close to a guess — get a real quote rather than negotiating on this move", although each value had thousands of servers behind it and the direct comparison confirmed the numbers. Reliability now checks how common the compared values actually are in the training data: rare values still get "get a quote"; common values get "direction solid, size a guide".
2. **A what-if on a true/false spec crashed** (adding local SSD). Fixed.

The quality report from training is in [`assets/model_quality_report.pdf`](assets/model_quality_report.pdf) (same data and specs, trained with `p2predict-train`).

---

## Part 3: Reproducing the Results

No account or API key needed.

```bash
pip install -e .            # from the repo root; the what-if fix (#50) is not on PyPI yet
cd case-studies/cloud-compute

python fetch_data.py         # ~370 MB from ec2instances.info
python prepare_data.py       # -> data/cloud_compute.csv (≈19,400 rows)
python train.py              # MCP train, a few minutes
python extract_insights.py   # MCP quality + what-ifs, direct comparisons -> data/insights.json
python generate_charts.py    # -> assets/*.png
```

The source refreshes continuously, so a later download gives slightly different prices and counts; the shape of the findings should hold.

## Limitations & Next Steps

* **List prices, not negotiated ones.** On-demand Linux only: no reserved instances, savings plans, spot, enterprise discounts or Windows licensing. The premiums here are what the list charges; a negotiated contract can move them.
* **Specs the model doesn't see.** Network bandwidth, clock speed and storage throughput are not among the eight specs, which is why specialist families show up as "above their spec-based price". Adding them would turn those premiums into priced specs, and is the obvious next step.
* **GPU servers are out.** A GPU comparison needs the GPU model, which the Azure data does not carry.
* **Two inferred specs.** Azure's chip maker is read from its size names (the "a" and "p" letters), and the workload labels are collapsed to capability differences.
* **Mumbai/Pune and the Google discount** are the two places the model and the direct comparison disagree; quote the measured figures there.
* **Price-outlier flag on log-scale data.** P2Predict tests price outliers in raw dollars even when it models on a percentage scale, so the largest servers get flagged as possible "rush orders or data-entry errors". They are not. Testing on the modelling scale is a candidate fix.
