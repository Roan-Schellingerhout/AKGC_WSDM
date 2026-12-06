# Automated Knowledge Graph Construction for Fair Job Recommendation
## By Roan Schellingerhout, Mesut Kaya, Toine Bogers, Francesco Barile, and Nava Tintarev

### Pipeline overview
![A visualization of the AKGC pipeline](https://github.com/Roan-Schellingerhout/AKGC_WSDM/blob/main/AKGC_pipeline.png)

### Structure
`/dataloaders`: contains the .pth dataloaders  
`/fairness`: contains the fairness evaluation code for all models  
`/kg_construction`: contains all the code related to building the full knowledge graph and the candidate-vacancy sub-graphs  
`/outputs`: location of all model outputs (all triples)  
`/pipeline`: contains the code to perform all the additional steps on triples (bridges, entity resolution, taxonomy linking, etc.)  
`/recommendation`: contains the code required for recommendation - dataloader creation and actual models  
`/triple_generation`: contains the code to prompt the LLMs to generate triples from the source texts  

## Graph overview without bridges

| Model | Prompt | Valid Paths | Avg Path Len (hops) | Avg Nodes | Avg Edges | Avg Density | Avg Clustering |
|---|---|---|---|---|---|---|---|
| qwen | structured |  66.04% | 2.90 | 43.2 | 41.6 | 0.0490 | 0.0030 |
| qwen | semi-structured | 69.22% | 2.89 | 45.5 | 43.8 | 0.0459 | 0.0028 |
| qwen | unstructured | 30.95% | 2.83 | 75.8 | 73.4 | 0.0308 | 0.0003 |
| gemma | structured | 44.18% | 2.72 | 43.5 | 40.5 | 0.0491 | 0.0020 |
| gemma | semi-structured | 61.70% | 2.86 | 53.0 | 50.4 | 0.0405 | 0.0027 |
| gemma | unstructured | 82.37% | 2.98 | 74.7 | 72.9 | 0.0296 | 0.0032 |
| llama | structured | 82.51% | 2.99 | 68.2 | 67.2 | 0.0338 | 0.0083 |
| llama | semi-structured | 80.17% | 3.04 | 67.5 | 66.5 | 0.0339 | 0.0092 |
| llama | unstructured | 23.53% | 3.24 | 74.8 | 73.3 | 0.0310 | 0.0157 |

### Graph Generation Metrics with Taxonomy Linking

Graph generation metrics after linking to the ISCO and ESCO taxonomies, comparing configurations with and without inference. Valid paths indicate the percentage of generated sub-graphs containing a path connecting the CV and vacancy nodes.

| Model | Prompt | Valid Paths (NI) | Path Length (NI) | Nodes (NI) | Edges (NI) | Density (NI) | Clustering (NI) | Valid Paths (WI) | Path Length (WI) | Nodes (WI) | Edges (WI) | Density (WI) | Clustering (WI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | Structured | 95.61% | 3.14 | 49.4 | 56.4 | 0.0505 | 0.0404 | 88.44% | 3.59 | 6.53 | 7.56 | 0.4256 | 0.4335 |
| Qwen | Semi-structured | 98.49% | 3.14 | 52.9 | 61.9 | 0.0466 | 0.0491 | 90.79% | 3.59 | 6.41 | 7.33 | 0.4289 | 0.4378 |
| Qwen | Unstructured | 97.00% | 3.50 | 87.8 | 131.8 | 0.0406 | 0.0707 | 78.01% | 4.14 | 6.75 | 7.33 | 0.3830 | 0.3728 |
| Gemma | Structured | 95.00% | 3.13 | 50.3 | 60.1 | 0.0541 | 0.0491 | 91.37% | 3.54 | 6.73 | 8.06 | 0.4239 | 0.4185 |
| Gemma | Semi-structured | 97.86% | 3.14 | 61.3 | 77.7 | 0.0466 | 0.0571 | 93.37% | 3.47 | 6.62 | 7.94 | 0.4308 | 0.4396 |
| Gemma | Unstructured | 97.85% | 3.14 | 86.5 | 116.9 | 0.0350 | 0.0939 | 92.74% | 3.51 | 6.58 | 7.88 | 0.4297 | 0.4418 |
| Llama | Structured | 86.86% | 3.02 | 71.9 | 85.2 | 0.0375 | 0.0448 | 88.89% | 3.39 | 6.40 | 7.94 | 0.4502 | 0.4816 |
| Llama | Semi-structured | 84.14% | 3.06 | 70.4 | 86.3 | 0.0365 | 0.0361 | 89.28% | 3.35 | 6.49 | 8.20 | 0.4509 | 0.4851 |
| Llama | Unstructured | 46.23% | 3.56 | 78.6 | 91.8 | 0.0343 | 0.0425 | 73.58% | 3.92 | 6.64 | 7.52 | 0.4047 | 0.4004 |

**Abbreviations:**
- **NI:** No inference.
- **WI:** With inference.
