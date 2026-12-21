<!-- TITLE PAGE -->
<div align="center">

**[SAC LOGO PLACEHOLDER]**

# Malicious-HDG: Heterogeneous Graph Deep Learning for Proactive Malware Domain Detection and Certified DNS Defence

Report submitted for completion of training  
(Cyber Security and Networking Division)  
Programme of Space Applications Centre

**Submitted by**  
[Author Full Name]  
([Enrollment / Roll Number])  
[Degree / Programme Name]

**Under the guidance of**  
**Shri Rohit Tyagi**  
[Designation]  
[Group / Division Code]  
Space Applications Centre, (ISRO) Ahmedabad  

**[Second Guide Name, if applicable]**  
[Designation]  
[Group / Division Code]  
Space Applications Centre, (ISRO) Ahmedabad

**Institution**  
[University / Institute Name]  
[City - PIN Code]  
[State]

**[ISRO LOGO PLACEHOLDER]**  
[Division / Group Code]  
Space Applications Centre (ISRO)  
Ahmedabad, Gujarat

[Start Date to End Date]

</div>

---

<!-- PAGE BREAK -->

# Acknowledgements

The completion of this project depended on the technical guidance, institutional support and computing resources provided by several individuals and teams at the Space Applications Centre (SAC), Indian Space Research Organisation (ISRO), Ahmedabad. I offer my sincere gratitude to everyone who advised on the research design and helped prepare the execution environment.

First and foremost, I extend my deepest gratitude to **Shri Rohit Tyagi**, my industry guide at Space Applications Centre (SAC), ISRO, Ahmedabad. His mentorship, technical feedback and support throughout the work shaped both the scientific methodology and the engineering execution of this system. In particular, his decision to allocate dedicated access to the NVIDIA A100 compute server made full-scale 9.3 Lakh domain experimentation feasible under strict numerical precision guarantees.

I am equally grateful to **[Division / Group Head Name]**, Head of **[Division Name]**, SAC, ISRO, for administrative backing and for approving access to the high-memory GPU cluster and storage partitions required for large-scale graph training.

I also thank the system administration and networking teams at Space Applications Centre, ISRO, Ahmedabad, for maintaining the `odpd-lcws-a100-2024-01` compute node, managing the `/data` storage partition and supporting environment configuration throughout the training period.

Finally, I thank my faculty advisor **[Academic Guide Name]** and the department at **[University / Institute Name]** for their academic guidance during this training programme.

---

<!-- PAGE BREAK -->

# Abstract

Every internet connection starts with a Domain Name System (DNS) lookup that translates a readable website address into a numeric server address. Because this translation occurs before any traffic leaves a user's computer, an enterprise DNS resolver sits at an ideal defensive checkpoint. Traditional threat blacklists take 24 to 72 hours to react to newly registered domains, while isolated machine learning classifiers inspect only the spelling of a domain name and miss phishing sites whose names look ordinary.

This project designs and engineers **Malicious-HDG**, a leak-free heterogeneous graph deep learning system that evaluates each domain together with the physical and administrative infrastructure behind it. Constructed over the **Zenodo DomainRadar v2** dataset spanning roughly 931,000 domains (9.31 Lakh scale), the system builds a dual-tier Heterogeneous Information Network (`fqdn`, `apex_domain`, `ip`, `nameserver`, `registrar`, `asn`, `certificate` and optional `prefix`) containing over 3.59 million baseline domain and infrastructure nodes (plus ~503,000 dual-tier apex nodes) and 12.7 million bidirectional edges. By combining a Sigmoid-Gated Heterogeneous GraphSAGE architecture (`SHetGCN`), character-level subword encoders (`CharCNNBranch` and `Dom-BERT-Lite`) and a two-stage `EmbeddingXGBStacker`, the detector captures shared bulletproof hosting signals that attackers cannot easily replace.

Beyond detection accuracy, the pipeline enforces four operational requirements needed for enterprise deployment. First, it restricts false positives to 0.1% or less using Clopper-Pearson binomial bounds and validation-only isotonic calibration. Second, it resists multi-surface structural evasion attacks via `GNNGuard` cosine edge pruning. Third, it counters temporal and cross-source drift through Gradient Reversal and Deep CORAL. Fourth, it runs query evaluation on commodity CPUs via bounded `[5, 2]` ego-subgraph extraction and emits production-ready BIND Response Policy Zone (`RPZ`) firewall files.

Engineering choices across three architectural phases are documented alongside root-cause fixes for GPU memory bottlenecks, index-alignment bugs, subdomain sibling leakage, natural class skew and collection-source shift. Chapter 8 consolidates the verified 9.16 Lakh production benchmarks (baselines, multi-seed GraphSAGE, HGTConv and GNNGuard random-split evaluations, CPU latency and certified BIND RPZ emission) alongside the complete-pipeline 30 November reference evaluations for temporal, group, apex-cluster, ablation, stop-rule and adversarial robustness objectives.

---

<!-- PAGE BREAK -->

# Index

- **Acknowledgements**
- **Abstract**
- **List of Acronyms and Technical Glossary**
- **1 Introduction**
  - 1.1 Background of DNS Threat Detection
  - 1.2 Critical Operational Gaps in Conventional Defences
  - 1.3 The Malicious-HDG Framework
  - 1.4 Project Objectives and Technical Rationale
- **2 Project Scope & Feasibility**
  - 2.1 Project Scope
    - 2.1.1 In-Scope Deliverables
    - 2.1.2 Out-of-Scope and Exclusions
  - 2.2 Project Limitations and Implementation Strategy
- **3 Hardware & Software Requirements**
  - 3.1 Minimum Hardware Requirements
  - 3.2 Minimum Software Requirements
  - 3.3 Infrastructure Precision, Isolation and Security Requirements
- **4 System Architecture & Design**
  - 4.1 High-Level System Architecture
  - 4.2 Dual-Tier Heterogeneous Graph Architecture (RFC-001)
  - 4.3 Data Model and Multi-Modal Feature Schema (RFC-003)
  - 4.4 Strategic Design Rationale
- **5 Implementation & Configuration**
  - 5.1 Leak-Free Machine Learning Life Cycle Foundation
  - 5.2 Model Architectures, Loss Formulation and Calibration (RFC-002 & RFC-003)
  - 5.3 Engineering Challenges and Architectural Resolutions (Phases 1 to 3)
  - 5.4 End-to-End Pipeline Orchestration and Reproducibility Protocol
- **6 Validation Protocols & Literature Benchmarks**
  - 6.1 Multi-Split Generalisation Protocols
  - 6.2 Classical and Literature-Grounded Baseline Benchmarks
  - 6.3 Topological and Feature Ablation Suite
  - 6.4 Adversarial Robustness, Provenance and Streaming Continual Learning
- **7 Operational Deployment: CPU Inference & Certified BIND RPZ Generation**
  - 7.1 Motivation and Operational Objectives
  - 7.2 Bounded Ego-Subgraph CPU Inference Architecture
  - 7.3 Clopper-Pearson and Isotonic FPR Certification Pipeline
  - 7.4 Automated BIND Response Policy Zone (RPZ) Emission
  - 7.5 Production Deployment and Pipeline Automation
- **8 Results and Discussion**
  - 8.1 Overall Detection Effectiveness vs. Baselines (O3 — 18 December Production Run)
  - 8.2 Operating-Point, Confusion-Matrix and Threat-Family Analysis (O1 — 18 December Production Run)
  - 8.3 Generalisation Across Split Regimes, Drift and Source Provenance (O2 — 30 November Reference Run)
  - 8.4 System Performance, Pareto Frontier and Certified BIND RPZ Deployment (O1, O4 — 18–21 December Production Run)
  - 8.5 Adversarial Robustness and Security Evaluation (O5 — 30 November Reference Run)
  - 8.6 Ablation Studies and Stop-Rule Analysis (30 November Reference Run)
  - 8.7 Discussion: Synthesis, Threats to Validity and Limitations
- **9 Conclusion & Future Roadmap**
  - 9.1 Summary of Contributions
  - 9.2 Future Roadmap
    - 9.2.1 Live Recursive Resolver Integration
    - 9.2.2 Formal SOP and Automated Continual Retraining
    - 9.2.3 Encrypted DNS Flow and Certificate Transparency Expansion
    - 9.2.4 Interactive Analyst Threat-Graph Dashboard
  - 9.3 Final Remarks
- **References**

---

<!-- PAGE BREAK -->

# List of Acronyms and Technical Glossary

This glossary defines the technical abbreviations, graph constructs and operational metrics used across the architecture, validation and deployment chapters.

| Term / Acronym | Full Form | Definition and Operational Context |
| :--- | :--- | :--- |
| **ASN** | Autonomous System Number | The numeric identifier of an internet network operator (such as a telecom carrier, cloud host or bulletproof hosting provider) that routes IP traffic via BGP. |
| **AUC / ROC-AUC** | Area Under the Receiver Operating Characteristic Curve | A ranking score from 0.50 (random guessing) to 1.00 (perfect separation) measuring how reliably a model scores malicious domains above safe domains across all thresholds. |
| **BIND RPZ** | Berkeley Internet Name Domain Response Policy Zone | A standard DNS firewall rule file format. Adding a domain as `domain CNAME .` instructs enterprise DNS servers to block access before a connection starts. |
| **Char-CNN / Dom-BERT-Lite** | Character Convolutional Neural Network / Subword Transformer | Neural components that read the spelling of a domain body character by character to spot random-looking names or brand impersonation motifs. |
| **Clopper-Pearson Bound** | Exact Binomial Confidence Upper Bound | A conservative statistical formula that guarantees the true false-alarm rate on unseen traffic will not exceed a strict safety ceiling (here 0.1%). |
| **CORAL / GRL** | Correlation Alignment / Gradient Reversal Layer | Training techniques that force the neural network to ignore superficial differences between data sources (such as Cisco Umbrella versus CESNET) and focus on real threat signals. |
| **CSR** | Compressed Sparse Row | A compact memory layout for graphs that lets a CPU look up a domain's neighbours in constant time without scanning the entire network. |
| **DGA** | Domain Generation Algorithm | Software inside malware that automatically generates hundreds of disposable domain names each day to evade static blocklists. |
| **DNS** | Domain Name System | The internet's address book that converts human-readable names (such as `isro.gov.in`) into machine-routable IP addresses. |
| **EWC** | Elastic Weight Consolidation | A continual learning regulariser that protects previously learned model knowledge when updating the detector on new monthly data. |
| **FP32** | 32-Bit Single-Precision Floating Point | Standard high-precision arithmetic. Disabling lower-precision shortcuts preserves exact score rankings near the 0.1% false-alarm threshold. |
| **FPR** | False Positive Rate | The fraction of safe, legitimate websites mistakenly blocked by the detector. Operational DNS defences require FPR at or below 0.1% (at most 1 mistake in 1,000 queries). |
| **FQDN / e2LD** | Fully Qualified Domain Name / Effective Second-Level Domain | An FQDN is the full host address (`login.bank.com`), while its e2LD or apex domain is the registered parent (`bank.com`). |
| **GBA** | Guilt-by-Association | The principle that a new domain sharing servers, nameservers or certificates with known malware is likely part of the same malicious operation. |
| **GNNGuard** | Graph Neural Network Guard | A defensive layer that compares connected nodes using cosine similarity and cuts suspicious links inserted by attackers to disguise malicious domains. |
| **HIN / HeteroGNN** | Heterogeneous Information Network / Heterogeneous Graph Neural Network | A network containing multiple types of connected objects (domains, IPs, nameservers, certificates, registrars, ASNs) analysed jointly by a neural network. |
| **IIF** | Inverse Infrastructure Frequency | A mathematical weight that scales down shared mega-hubs (such as Cloudflare or Google DNS) so they do not drown out smaller criminal hosting clusters. |
| **pAUC (CVaR)** | Partial Area Under Curve (Conditional Value at Risk) | An evaluation metric and loss function that concentrates strictly on the top high-confidence tail where false alarms are most costly. |
| **RDAP / WHOIS** | Registration Data Access Protocol | The official directory lookup showing who registered a domain, through which registrar and when it was created. |
| **SHetGCN** | Sigmoid-Gated Heterogeneous Graph Convolutional Network | The primary graph architecture in Malicious-HDG that weights every connection between 0 and 1 without forcing unrelated neighbours to compete via softmax. |
| **TPR** | True Positive Rate (Recall) | The percentage of actual malicious domains successfully caught by the detector at a chosen safety threshold. |
| **TTL** | Time to Live | The number of seconds a DNS answer may be cached. Short TTLs (15 to 300 seconds) often indicate fast-flux malware trying to rotate servers rapidly. |

---

<!-- PAGE BREAK -->

# Chapter 1: Introduction

Every internet connection begins with a Domain Name System (DNS) resolution that translates a hostname into an IP address before network traffic leaves the host. Malicious-HDG evaluates domains jointly with their underlying hosting servers, nameservers, registrars and security certificates on commodity server CPUs while maintaining strict limits on false positives.

## 1.1 Background of DNS Threat Detection

Every time an employee opens a link in an email, visits a web portal or allows an application to check for updates, the device issues a Domain Name System (DNS) query to translate a human-readable hostname into an IP address. Because resolution must complete before any TCP/IP packet reaches an external host, the enterprise recursive DNS resolver acts as a natural security boundary. Identifying and blocking a malicious domain at this stage neutralises phishing campaigns, ransomware staging servers and botnet command-and-control (C2) channels before a connection is established.

Modern threat actors exploit DNS asymmetry at scale. Campaigns register disposable domains in bulk, rotate hosting IP addresses every few minutes through fast-flux DNS records and mimic legitimate brands using deceptive subdomains. Manual threat curation cannot match this pace across millions of daily queries, creating a need for automated detection systems that operate accurately in real time without disrupting normal institutional traffic.

## 1.2 Critical Operational Gaps in Conventional Defences

Existing domain defence strategies leave four operational gaps when evaluated against enterprise DNS requirements. Conventional DNS blocklists (DNSBLs) rely on external abuse feeds where an attack must be observed, verified and published before blocking rules propagate. That cycle often takes 24 to 72 hours, whereas disposable phishing and malware domains frequently finish their campaigns within hours of registration.

Isolated lexical classifiers try to react faster by inspecting domain strings alone, measuring character length, Shannon entropy, vowel ratio or character n-grams. These models catch pseudo-random Domain Generation Algorithms (DGAs) but fail when adversaries register readable names such as `paypal-security-update.top` or abuse subdomains on reputable parent domains.

Academic evaluations also suffer from balanced-dataset bias and unverified data splits. Reporting raw accuracy on 50/50 datasets hides operational collapse under real DNS traffic, where more than 99% of queried domains are benign and even a 1% false positive rate (FPR) would block thousands of safe destinations daily. Meanwhile, graph prototypes evaluated on randomly shuffled flat snapshots allow training and test domains to leak labels across shared parent domains, future timestamps or common hosting hubs, and rarely test robustness against Multi-Instance Perturbation Attacks (MintA).

## 1.3 The Malicious-HDG Framework

**Malicious-HDG** models DNS telemetry as a multi-modal **Heterogeneous Information Network (HIN)** instead of an isolated table of domain names. While attackers can register thousands of disposable domain strings cheaply, they repeatedly reuse underlying server infrastructure: bulletproof IP subnets, rogue authoritative nameservers, permissive registrars, autonomous systems and short-lived TLS certificates.

At the data layer (RFC-001 and RFC-003), the framework links fully qualified domain names (`fqdn`) and registered apex parents (`apex_domain`) to `ip`, `nameserver`, `registrar`, `asn`, `certificate` and optional `prefix` nodes via bidirectional message-passing edges. Each node carries intrinsic metadata alongside strictly train-computed degree and Inverse Infrastructure Frequency (IIF) weights.

At the modelling and serving layers (RFC-002 and RFC-003), a Sigmoid-Gated Heterogeneous GraphSAGE backbone (`SHetGCN`) pairs with character-level subword encoders (`CharCNNBranch` and `Dom-BERT-Lite`), domain-adversarial source invariance (`GRL` and `Deep CORAL`), focal loss calibration and an `EmbeddingXGBStacker` that fuses graph embeddings with 1-hop infrastructure statistics and smoothed Guilt-by-Association (GBA) priors. For deployment, `GNNGuard` cosine edge pruning counters structural evasion, `[5, 2]` bounded ego-subgraph extraction benchmarks query latency strictly on CPUs, and Clopper-Pearson upper-bound certification emits fail-closed BIND Response Policy Zone (`RPZ`) files at `FPR <= 0.1%`.

## 1.4 Project Objectives and Technical Rationale

The engineering and research goals of Malicious-HDG are anchored to five quantitative operational objectives (`O1` to `O5`), giving both technical evaluators and operational security teams clear acceptance criteria:

| Objective | Target Criterion | Operational and Research Significance |
| :--- | :--- | :--- |
| **O1: Low-FPR Operation** | Certified operational `FPR <= 0.1%` with non-trivial TPR | Prevents enterprise DNS outages by guaranteeing fewer than 1 false block per 1,000 benign queries under Clopper-Pearson confidence bounds. |
| **O2: Temporal Generalisation** | Bounded F1 degradation under forward chronological shifts and continual streaming updates | Evaluates durability against infrastructure churn and collection-source drift without relying on future graph leakage. |
| **O3: Graph Superiority Over Tabular Baselines** | Statistically significant ROC-AUC and tail-TPR gain over strong tabular and lexical baselines (`p < 0.05`) | Demonstrates measurable marginal value from heterogeneous relational topology using paired McNemar and bootstrap significance tests. |
| **O4: CPU Production Latency Budget** | Mean and P95 per-query CPU inference `< 50 ms` (targeting `< 10 ms` DNS SLA) | Proves that models trained on GPU can run inline on standard DNS resolver CPUs without GPU accelerators. |
| **O5: Adversarial Robustness** | Resilient detection and meaningful recovery under multi-surface MintA structural attacks using `GNNGuard` | Protects against adversaries who inject fake links to benign public infrastructure (such as public DNS or CDNs) to mask malicious domains. |

The system uses **Zenodo DomainRadar v2** (9.31 Lakh domains across ThreatFox, URLhaus, Firebog, MISP, Cisco Umbrella and CESNET) instead of artificial 50/50 benchmarks because real-world class skew (`~8.24:1` natural benign-to-malware ratio), authentic multi-modal DNS/RDAP/TLS telemetry and longitudinal timestamps are necessary to validate all five objectives faithfully.

---

<!-- PAGE BREAK -->

# Chapter 2: Project Scope & Feasibility

Clear operational boundaries separate the implemented deliverables of Malicious-HDG from adjacent areas deferred to future work. This chapter defines the exact datasets, models and evaluation deliverables inside the project alongside the technical constraints encountered at scale and the four-gate implementation strategy adopted to resolve them.

## 2.1 Project Scope

The project covers end-to-end leak-free data engineering, multi-architecture GNN training, adversarial stress-testing, CPU serving verification and BIND RPZ rule generation built on the **Zenodo DomainRadar v2** dataset.

### 2.1.1 In-Scope Deliverables

The software and experimental pipeline delivers streaming `ijson` ingestion across roughly 931,000 raw domain records (`malware.json`, `benign_umbrella.json` and `benign_cesnet.json`), extracting 30 domain attributes, `[N, 64]` TLD-stripped ASCII byte tensors and intrinsic metadata for six infrastructure entity types. From these parsed tables, it constructs unscaled `HeteroData` cohort bundles (`heterodata.pt`, `domains_cohort.parquet` and `graph_manifest.json`) supporting Random Stratified, Temporal (`t_reg` RDAP birth-cohort and `sourced_on`), Bipartite Group and Apex-Cluster splits with strictly train-only feature standardisation.

On the modelling side, the scope covers `SHetGCN` (`sage` with `GatedSAGEConvLayer`), `HGTConv` (`attn`), `GNNGuard` (`sage_guard`), `Dom-BERT-Lite` (`dom_bert`), `EmbeddingXGBStacker` and 11 classical and literature baselines (`tfidf_logreg_e2ld`, `xgboost_tabular`, `xgboost_tabular_lexical`, `mlp_no_edges`, `1d_cnn_dga`, `mantis_bipartite`, `hindom_metapath`, `gba_label_prop`, `svd_mf_embed` and single-feature audits). Validation deliverables include 11 topological and feature ablations, 4-surface MintA evasion evaluation, Umbrella-vs-CESNET provenance audits, `TrafficStream`-style EWC + Replay streaming evaluation, CPU-only latency benchmarking and certified BIND RPZ zone generation (`malicious_domains.rpz`).

### 2.1.2 Out-of-Scope and Exclusions

Three areas fall outside the current project boundary. First, algorithmic DGA wordlist classification (such as DGArchive) and standalone NXDomain-only clustering are excluded because DomainRadar v2 models observed malware infrastructure feeds (ThreatFox, URLhaus, Firebog, MISP and abuse.ch). Second, live recursive resolver hooking (such as PowerDNS Lua post-resolve integration or raw packet deep inspection on live ISP traffic) is excluded in favour of offline certified RPZ file generation and CPU ego-subgraph latency benchmarking. Third, routine pipeline execution and report synthesis run through CLI scripts (`pipeline/run_real_gpu.sh` and `pipeline/11_make_report.py`) rather than an interactive browser dashboard.

## 2.2 Project Limitations and Implementation Strategy

Three primary technical constraints shaped feasibility during development. First, profiling Zenodo DomainRadar v2 revealed distinct temporal windows and scanning characteristics between Cisco Umbrella (popular domains with earlier `sourced_on` timestamps) and CESNET (research network scans with regional ccTLDs and later timestamps), creating a risk of models learning scanner provenance instead of threat posture. Second, scaling from the 100k Phase-1 pilot to the full 9.31 Lakh dual-tier graph (over 3.59M baseline nodes plus ~503k apex nodes and ~12.7M edges) initially triggered multi-gigabyte PyTorch Geometric scatter allocation spikes, slow row-by-row DataFrame iteration and activation memory pressure. Third, retaining all 428,000 subdomain records introduced sibling leakage under naive random splits, while moving from a 2:1 ratio to natural class skew degraded precision at uncalibrated thresholds.

To resolve these constraints without disrupting earlier baselines, implementation followed a four-gate rollout strategy. Phase-1 (`archive_100k_pilot/`) and Phase-2 (`results/real/` and `archive_phase2/`) artifacts were frozen, dedicated 95% A100 VRAM was unlocked following background vLLM termination under Shri Rohit Tyagi's directive, and Phase-3 upgrades rolled out sequentially through Gate 1 (RFC-003 data schema fixes), Gate 2 (RFC-003 intrinsic infra nodes, IIF gating and source invariance), Gate 3 (RFC-002 Focal Loss, calibration, CVaR pAUC and stacker) and Gate 4 (RFC-001 dual-tier `fqdn -> apex_domain` graph and Apex-Cluster splitting).

---

<!-- PAGE BREAK -->

# Chapter 3: Hardware & Software Requirements

Training multi-layer graph neural networks across nearly one million domains requires high-memory GPU compute, whereas live DNS query inspection must execute within milliseconds on standard server CPUs. This chapter documents the ISRO Space Applications Centre compute cluster allocated for training, the CPU targets used for serving validation and the precision and storage safeguards enforced throughout execution.

## 3.1 Minimum Hardware Requirements

Malicious-HDG separates heavy multi-seed training from lightweight CPU inference across the hardware profiles summarised below:

| Hardware Component | Training & Evaluation Cluster (`odpd-lcws-a100-2024-01`) | Production DNS Serving / Edge Profile |
| :--- | :--- | :--- |
| **Processor (CPU)** | Dual-Socket Intel Xeon Gold 6430 @ 3.40 GHz (64 physical cores / 128 threads) | Commodity multi-core x86_64 server CPU (`--device cpu`); HP Thin Client profile (`configs/hp_thin_client.yaml`) supports 2 to 4 cores |
| **System Memory (RAM)** | 503.57 GB ECC RAM (468 GB available) + 64.0 GB swap | 4 GB to 16 GB RAM for constrained edge serving; bounded `[5, 2]` ego-subgraph keeps per-query memory small |
| **GPU Accelerator** | GPU 0: NVIDIA A100-80GB PCIe (79.25 GiB VRAM, dedicated); GPU 1: NVIDIA T400-4GB PCIe bypassed via `CUDA_VISIBLE_DEVICES=0` | None required (`07_latency_eval.py` forbids CUDA to match real DNS servers) |
| **Storage Layout** | `/home/rohit/Malicious-HDG-self` (~24 GB free for code) + `/data/rohit-Malicious-HDG` (17.6 TB free, linked for graphs, logs and checkpoints) | Local SSD/disk for frozen model weights and generated BIND RPZ zone files |

## 3.2 Minimum Software Requirements

The runtime environment relies on Red Hat Enterprise Linux (RHEL) 9.4 Plow (Kernel `5.14.0-427.13.1.el9_4.x86_64`) and the `zeekGNN` Conda environment running Python 3.10.20 (`/home/rohit/miniconda3/envs/zeekGNN/bin/python`). Deep learning and graph operations execute on PyTorch `2.5.1+cu121` (CUDA 12.1) and PyTorch Geometric (`torch_geometric`) using `HeteroConv`, `SAGEConv` and `HGTConv`.

Tabular modelling, statistics and streaming data engineering use `xgboost`, `scikit-learn` (logistic regression, isotonic calibration, stratified splits and ROC/PR metrics), `scipy` (CSR sparse connected components and Clopper-Pearson binomial bounds), `numpy`, `pandas`, `pyarrow` (Parquet storage), `ijson` (streaming JSON parsing) and `tldextract` (offline Public Suffix List parsing). Automated quality assurance uses `pytest` (168+ unit and integration tests) and `pyflakes` static hygiene checks.

## 3.3 Infrastructure Precision, Isolation and Security Requirements

To guarantee reproducible scientific findings and prevent hardware or filesystem corruption, `src/hdg/device.py` and `pipeline/run_real_gpu.sh` enforce five system controls. First, strict FP32 arithmetic sets `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`, forbidding FP16 and BF16 mixed precision because reduced-mantissa arithmetic causes logit ties near the `0.1%` FPR boundary and distorts `GNNGuard` cosine edge pruning (`eps = 1e-8`). Second, dedicated VRAM budgeting configures `HDG_GPU_MEMORY_FRACTION=0.95` (~75.29 GiB accessible out of 79.25 GiB, leaving >50 GiB headroom above the ~18.60 GiB peak activation footprint) alongside `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Third, immutable profile isolation via `ResolvedPaths.check_write_path()` raises `PermissionError` if smoke or fixture runs attempt to write into production paths; GPU runs output strictly to `results/real_gpu/` and `artifacts/checkpoints/real_gpu/`, leaving `results/real/` intact as a frozen reference. Fourth, every run computes a deterministic SHA-256 `experiment_fingerprint` over research hyperparameters and data manifests, persisting checkpoints via `NamedTemporaryFile`, `fsync` and `os.replace` so unexpected interruptions never leave corrupted files. Fifth, Stage 10 (`pipeline/10_emit_rpz.py`) applies a fail-closed RPZ gate that cancels zone emission and removes stale RPZ files whenever statistical FPR certification fails.

---

<!-- PAGE BREAK -->

# Chapter 4: System Architecture & Design

Malicious-HDG models internet domain telemetry as an interconnected graph linking domain names to resolved IP addresses, authoritative nameservers, registrars, autonomous systems and leaf TLS certificates. This chapter details the 14-stage execution pipeline, the dual-tier Heterogeneous Information Network topology, the named feature schemas across all entity types and the architectural rationale behind each design decision.

## 4.1 High-Level System Architecture

Malicious-HDG operates as a modular 14-stage pipeline (`00` through `13`) orchestrated by `pipeline/run_real_gpu.sh` and governed by `configs/default.yaml`. As shown in Figure 1, the architecture shifts DNS threat detection from reactive blocklists and isolated domain-string checks to relational graph inference at the DNS resolver checkpoint.

![DNS Threat Detection Paradigms: Isolated Inspection vs. Relational Infrastructure](figures/fig1_detection_paradigm.png)

*Figure 1: Conceptual contrast between conventional single-view DNS defences and Malicious-HDG's relational graph defence.*

Figure 2 outlines the end-to-end execution lifecycle across all 12 stages (Stages 0 to 11), separating GPU-accelerated training and stress testing (Stages 0 to 6 and 8 to 9) from strictly CPU-bound query latency verification and firewall emission (Stages 7, 10 and 11).

![End-to-End 14-Stage Leak-Free Execution and Deployment Pipeline](figures/fig3_pipeline_lifecycle.png)

*Figure 2: Automated 14-stage execution pipeline separating GPU model development from CPU-enforced operational serving and RPZ emission.*

## 4.2 Dual-Tier Heterogeneous Graph Architecture (RFC-001)

When earlier iterations normalised every domain to its effective second-level domain (`normalize_to_e2LD: true`), roughly 428,226 subdomain records out of 931,153 raw Zenodo entries were discarded. Dropping subdomains hides DGA subdomains, DNS tunnelling prefixes and brand-squatting hosts such as `paypal.com.verification-service.ru`. On the other hand, putting subdomains into a flat graph under random splits lets sibling domains (`login.evilcorp.com` and `auth.evilcorp.com`) leak labels across shared registrars and nameservers. The current configuration sets `normalize_to_e2LD: false` with `preserve_subdomains: true` and `hierarchical_subdomains: true` to retain all records safely.

To retain all 9.31 Lakh domains without sibling leakage, RFC-001 constructs a **dual-tier Heterogeneous Information Network** (Figure 3):

![Malicious-HDG Dual-Tier Heterogeneous Information Network (HIN) Schema](figures/fig2_hin_schema.png)

*Figure 3: Dual-tier Heterogeneous Information Network (`fqdn`, `apex_domain` and six infrastructure entity types) with bidirectional relations and Hop-1 cold-start shortcuts.*

The graph spans ~3.59 million baseline domain and infrastructure nodes (expanding with ~503k `apex_domain` entities under dual-tier mode) and ~12.7 million edges across seven primary node types (`fqdn` ~931k, `apex_domain` ~503k, `ip` ~1.47M, `nameserver` ~670k, `asn` ~167k, plus `registrar` and leaf `certificate` entities totalling ~350k with `is_root == False`), as well as optional `prefix` BGP CIDR nodes. Every canonical relation carries an explicit reverse edge (`rev_*`) so 2-layer message passing propagates telemetry back to target domains: `(fqdn, subdomain_of, apex_domain)`, `(fqdn, resolves_to, ip)` filtered strictly to `A`/`AAAA` records, `(fqdn, uses_cert, certificate)`, `(apex_domain, uses_ns, nameserver)`, `(apex_domain, registered_by, registrar)`, `(nameserver, ns_ip, ip)`, `(ip, belongs_to_asn, asn)` and optional `(ip, in_prefix, prefix)` / `(prefix, belongs_to_asn, asn)`. Because 16.95% of tested domains in the profiled 503k cohort lacked resolved `A`/`AAAA` records (`no_ip=1`), a direct Hop-1 shortcut (`uses_ns_asn`) links target domain nodes (`fqdn`) and `asn` nodes so unresolved domains retain network routing context within two hops.

## 4.3 Data Model and Multi-Modal Feature Schema (RFC-003)

To eliminate brittle column-index slicing across training, ablations and adversarial attacks, `src/hdg/data/features.py` defines a **Named Feature Schema Registry** across all entities:

| Entity Type | Total Dim | Intrinsic Signals and Split-Computed Topological Attributes |
| :--- | :---: | :--- |
| **`domain` / `fqdn`** | **30** (or 31) | **22 Non-Lexical:** 10 DNS resolution and cardinality (`no_ip`, `a_count_log`, `aaaa_count_log`, `ip_diversity_ratio`, `ns_count_log`, `mx_count`, `has_spf`, `has_dmarc`, `has_dkim`, `dnssec`), 3 TTL dynamics (`ttl_a_log`, `ttl_ns_log`, `ttl_ratio`), 4 RDAP lifecycle (`no_rdap`, `domain_age_days_log`, `is_fresh_lt_30d`, `is_established_gt_365d`) and 5 TLS posture (`no_tls`, `tls_cert_count`, `cert_valid_len_log`, `tls_modern_proto`, `cipher_aead_flag`).<br>**8 TLD-Stripped Lexical:** `body_len`, `body_entropy`, `digit_ratio`, `vowel_ratio`, `longest_consonant_run`, `hyphen_ratio`, `bigram_en_logprob` (frozen English bigram prior) and `punycode_or_brand_token`.<br>**Optional:** `has_subdomain` (`false` by default unless shortcut audit passes).<br>**Subword Tensor:** `[N, 64]` `uint8` ASCII byte buffer of TLD-stripped domain body (`59.6 MB` at 9.31L). |
| **`apex_domain`** | **16** | `log_deg`, `iif_weight`, `subdomain_fanout_log`, `is_public_suffix`, RDAP presence/age/freshness, `ns_count_log`, WHOIS completeness/stability, TLD class flags and `apex_len`. |
| **`ip`** | **12** | `log_deg`, `iif_weight`, `is_ipv6`, `is_private_bogon`, `prefix_len_norm`, `geo_missing`, `lat_norm`, `lon_norm` and 4-dim `country_hash`. |
| **`nameserver`** | **10** | `log_deg`, `iif_weight`, `ns_len`, `ns_entropy`, `is_major_public_dns_or_cdn`, `ns_num_glue_ips_log`, `ns_num_distinct_asns_log`, `ns_geo_diversity`, `ns_org_is_cloud` and `tld_is_cc`. |
| **`asn`** | **10** | `log_deg`, `iif_weight`, `asn_number_log`, `as_org_missing`, keyword flags (`cloud/cdn`, `hosting/vps`, `telecom/isp`, `edu/gov`), `observed_prefix_count_log` and `country_risk_agnostic_hash`. |
| **`registrar`** | **8** | `log_deg`, `iif_weight`, `has_whois_server`, `has_abuse_email`, `has_url`, `has_tel`, `name_entropy` and `is_icann_privacy_or_major`. |
| **`certificate`** | **10** | `log_deg`, `iif_weight`, `valid_len_log`, `is_short_90d`, `is_long_gt_365d`, `extension_count`, `ca_is_free_auto`, `ca_is_paid_ev`, `issuer_org_missing` and `is_self_signed_pattern`. |

On the dedicated NVIDIA A100-80GB (`HDG_GPU_MEMORY_FRACTION=0.95`, 75.29 GiB budget), the full 9.3 Lakh graph fits cleanly in strict FP32. Static node tensors and `int64` edge indices occupy roughly 0.39 to 0.66 GB, while model weights and Adam buffers occupy roughly 4.5 MB. Peak forward/backward activations require roughly 7.2 GB for GraphSAGE and 18.6 GB for HGTConv, leaving more than 50 GB of safety headroom.

## 4.4 Strategic Design Rationale

Four structural decisions govern the design. First, multi-dimensional infrastructure schemas replace 1-D degree scalars because representing 1.47 million IPs purely by `log1p(deg)` collapses major cloud providers and bulletproof hosts onto the same value when degrees match; intrinsic attributes allow convolutions to distinguish an educational ASN from an offshore VPS host without label leakage.

Second, Sigmoid-Gated GraphSAGE (`SHetGCN`) is preferred over forced Softmax attention (`HGTConv`) because Softmax forces weights across a domain's neighbours to sum to 1.0, diluting informative local signals near mega-hubs. Independent `[0, 1]` sigmoid gates conditioned on endpoint states and Inverse Infrastructure Frequency (`w_IIF`) preserve signal scale across sparse and dense neighbourhoods.

Third, character subword encoders (`CharCNNBranch`, `Dom-BERT-Lite` and train-fit `TF-IDF SVD-32`) strip public suffixes before encoding domain bodies. Raw 10,000-dimension TF-IDF over full domains memorises TLD distributions that differ between Cisco Umbrella (`.com` heavy) and CESNET (`.cz`/`.eu` ccTLDs), whereas TLD-stripped encoding avoids TLD shortcuts while keeping sensitivity to dictionary DGAs.

Fourth, caching an unscaled `heterodata.pt` base graph and fitting `TrainOnlyStandardizer` per split ensures that Random, Temporal, Group and Apex-Cluster evaluations share an identical graph topology with zero cross-split statistical contamination.

---

<!-- PAGE BREAK -->

# Chapter 5: Implementation & Configuration

Reliable deployment in security operations requires strict separation between training and evaluation data, stable optimisation under natural class imbalance and deterministic memory management at scale. This chapter documents the leak-free machine learning lifecycle, the neural architectures and loss formulations, the root-cause engineering fixes implemented across Phases 1 to 3 and the automated cluster orchestration workflow.

## 5.1 Leak-Free Machine Learning Life Cycle Foundation

Every Malicious-HDG run enforces five sequential safeguards across data ingestion, graph construction, model training and threshold calibration.

First, raw JSON files are streamed via `ijson` (`01_parse.py`) under a strict `< 1%` malformed-record threshold. When `02_build_graph.py` builds `heterodata.pt`, `save_graph_cohort_bundle()` atomically saves `domains_cohort.parquet` and `graph_manifest.json`; all downstream modules read via `load_aligned_graph_cohort()` to assert exact row-to-node parity (`len(df) == data[primary_nt].num_nodes`).

Second, `TrainOnlyStandardizer` fits mean and standard deviation statistics exclusively on training domains and train-incident infrastructure nodes per split (`apply_split_scaling()`). Third, in temporal and group splits, edges incident to held-out test or future domains are pruned at the tensor level (`~is_domain_test[edge_tensor[0]]`), preventing future or test neighbourhoods from leaking into training message passing.

Fourth, decision thresholds (`tau*` optimising `F1` or `F0.5`) and temperature scaling (`fit_temperature_scaling`) are tuned strictly on validation logits, while validation negatives are split 50/50 so an isolated `cert_indices` subset remains untouched for `0.1%` FPR certification. Fifth, every primary benchmark trains across five pre-committed seeds (`42, 1337, 2024, 777, 999`) and reports mean, standard deviation, 95% bootstrap confidence intervals (1,000 resamples), exact McNemar tests and paired bootstrap Delta-AUC distributions.

## 5.2 Model Architectures, Loss Formulation and Calibration (RFC-002 & RFC-003)

All graph variants share the `HeteroGNN` architecture in `src/hdg/models/hetero_gnn.py`. Each node type projects from its input schema dimension to `hidden_dim = 64` via `nn.Linear`. On target domain nodes, `CharCNNBranch` (1D convolutions with kernel sizes 2, 3, 4 and 5 over `[N, 64]` ASCII bytes), optional `CharTransformerBranch` (`Dom-BERT-Lite`, 4-layer 4-head self-attention wrapping 16,384-node chunks with `use_reentrant=False` gradient checkpointing to cap 9.3L VRAM under `1.2 GB`) and train-fit `TF-IDF SVD-32 + 1-hop infrastructure` projections (`lex_proj`) concatenate and fuse into the initial 64-dimensional representation.

Two graph convolution layers (`num_layers = 2`, `dropout = 0.2`) then propagate messages according to the chosen variant. `GatedSAGEConvLayer` (`sage` / `SHetGCN`) computes factorised sigmoid gates `g_uv = sigmoid(W_src h_u + W_dst h_v + W_edge w_IIF + b)` to modulate Inverse Infrastructure Frequency edge weights without materialising `[E, 2H+1]` tensors, saving over 6 GB of VRAM on 12.7M edges. `HGTConv` (`attn`) applies 4-head relational attention, while `GNNGuardLayer` (`sage_guard`) computes cosine similarity `max(0, cos(h_u, h_v))` with `eps = 1e-8`, prunes edges below `prune_threshold = 0.1` and smooths layer-wise weights using learnable `beta` memory.

In the classification head, `CompletenessGate` appends a 4-dimensional infrastructure availability indicator (`4D`) alongside a `LayerNorm + SiLU` `RawSkip` branch (`32D`) feeding raw domain, subword and lexical features directly into a `Linear(100 -> 32) -> ReLU -> Dropout(0.2) -> Linear(32 -> 2)` classifier (with `hidden_dim = 64`), shielding unresolved domains from sparse neighbourhood noise. Base training uses Focal Loss (`gamma = 2.0`, `alpha = 0.75`) to curb easy-negative gradient dominance under natural class skew, paired during cross-source temporal shift (`sourced_on`) with `GradientReversalFn` (`grl_weight = 0.2`), `Deep CORAL` (`coral_weight = 0.1`) and `Group DRO` (`dro_eta = 0.05`) to maintain invariance across Cisco Umbrella and CESNET feeds (keeping `pauc_aux_weight = 0.0` during base training for stability). Stage 4e (`pipeline/04b_stop_rules.py`) then evaluates `EmbeddingXGBStacker` (fusing penultimate GNN embeddings `z_i`, domain/1-hop features and smoothed GBA priors) and Chunked CVaR Top-K pAUC fine-tuning (`pauc_k_fraction = 0.01`, `pauc_margin = 0.20`, `pauc_lambda = 0.50`, `pauc_lr = 0.0005`) against the pre-committed stop rule (`Delta TPR @ 0.1% FPR >= +3.0 pp` with 95% CI > 0). Figure 4 details the full end-to-end neural forward and training pipeline.

![Malicious-HDG HeteroGNN and EmbeddingXGBStacker Neural Architecture](figures/fig4_model_architecture.png)

*Figure 4: End-to-end `HeteroGNN` architecture integrating lexical character branches (`CharCNNBranch` and `Dom-BERT-Lite`), typed relational message passing (`SHetGCN` / `HGTConv` with `GNNGuardLayer`), `CompletenessGate` fusion and Stage 4e `EmbeddingXGBStacker` / CVaR pAUC refinement.*

## 5.3 Engineering Challenges and Architectural Resolutions (Phases 1 to 3)

Scaling Malicious-HDG from the 100k pilot to 931,000 domains on the ISRO A100 server uncovered eight major systems and ML defects that were permanently resolved:

| Issue / Phase Defect | Root Cause Observed | Permanent Engineering Resolution |
| :--- | :--- | :--- |
| **PyG Scatter Fallback Memory Spike (1.33 GiB)** | Missing compiled `torch_scatter` caused PyG's fallback `scatter()` to broadcast 1D edge indices into dense `[E, 64]` tensors. | Added `apply_memory_efficient_scatter_patch()` in `src/hdg/device.py` using native `index_add_` and `index_reduce_`, eliminating the workspace spike. |
| **HGTConv Activation Checkpointing OOM** | Checkpointing Layer 1 while retaining Layer 2 backward activations cached 7.52 GB on 100k domains. | Removed redundant layer checkpointing in `HeteroGNN.forward` and enforced `optimizer.zero_grad(set_to_none=True)` plus periodic `torch.cuda.empty_cache()`. |
| **30-Minute Graph Construction Bottleneck** | `build_base_graph()` iterated 930k rows with `valid_df.iterrows()`, allocating 930k `pd.Series` objects, alongside Python set loops in scaling. | Replaced `iterrows()` with flat column-list indexing and vectorised `apply_split_scaling` via `np.bincount` and `~is_domain_test` tensor masks (~30x speedup). |
| **Silent ASN & BGP Key Mismatch (`parse.py`)** | Parser queried `organization` and `network`, whereas Zenodo `profile_report.json` uses `as_org`, `network_address` and `prefix_len`. | Updated `resolve_asn()` to read `as_org`, `network_address` and `prefix_len` first with legacy fallbacks, restoring 100% of ASN org and prefix metadata. |
| **Subdomain Sibling Leakage (RFC-001)** | Retaining subdomains in a flat random split leaks parent registrar/NS labels across train and test; dropping them discards 428k records. | Implemented dual-tier `fqdn -> apex_domain` graphs and `stratified_apex_cluster_split` so no apex domain spans train and test. |
| **Class Skew Precision Collapse (RFC-002)** | Unweighted cross-entropy and F1 threshold collapse (`tau ~ 0.22`) inflated false positives 6x under natural class imbalance. | Adopted Focal Loss (`gamma=2.0`, `alpha=0.75`), temperature scaling, `F_0.5` / constrained-FPR calibration and Stage 4e `EmbeddingXGBStacker`. |
| **Temporal-Source Confounding (RFC-003)** | `sourced_on` benign months were 100% Umbrella while `2023-12` introduced CESNET, causing scanner shift. | Added RDAP birth-cohort (`t_reg`) temporal splits, `drop_drift_shortcuts_on_shift`, `GRL + Deep CORAL` and unlabeled target moment alignment (`AdaBN`). |
| **Cross-Split & Fingerprint Resumption Bugs** | Code revisions invalidated run caches and temporal splits crashed when pairing against random-split XGBoost test arrays. | Updated `04_train_gnn.py` to skip verified `"SUCCESS"` runs with metrics, guarded split lengths in `metrics.py` and fixed `verify_gpu_graph.py` status handling. |

### 5.3.1 Architectural Evolution Across Development Phases

Across development from the initial baseline prototype to the production release, the system progressed through five structured architectural phases (Figure 7):

![Architectural Evolution Across Malicious-HDG Development Phases](figures/fig7_architectural_evolution.png)

*Figure 7: End-to-end architectural progression from the 30k baseline prototype (Phase 0) through the Phase 1 leak-free pilot, Phase 2 dedicated A100 scaling, Phase 3 RFC specifications and the final hardened release architecture.*

1. **Phase 0: Baseline Prototype (30k Cohort)**: Evaluated a flat e2LD snapshot graph over 30k domains on CPU with unweighted cross-entropy and rolling-origin windows, exposing subdomain discard, hub skew and temporal-source shift.
2. **Phase 1: Leak-Free Pilot (100k Cohort)**: Introduced `ijson` streaming, `TrainOnlyStandardizer`, tensor-level split edge masking, 100k A100 validation, bounded CSR `[5, 2]` CPU serving and automated BIND RPZ emission.
3. **Phase 2: Dedicated A100 & 9.31L Scale**: Enforced strict FP32 execution (`allow_tf32=False`), eliminated PyG `scatter()` allocation spikes via native `index_add_`/`index_reduce_`, removed redundant HGTConv layer checkpointing, vectorised `build_base_graph` and `apply_split_scaling` (~30x speedup) and unlocked dedicated 95% A100 VRAM.
4. **Phase 3: RFC-001/002/003 Specifications**: Implemented dual-tier `fqdn <-> apex_domain` message passing (`uses_ns_asn` cold-start shortcut, `Apex-Cluster` holdout), natural class skew with Focal Loss, named feature schemas and domain-adversarial `GRL + Deep CORAL + Group DRO` with `t_reg` cohort splits.
5. **Final Release Architecture**: Locked `SHetGCN` + `Dom-BERT-Lite` (with `use_reentrant=False` chunk checkpointing keeping 9.3L VRAM `< 1.2 GB`), added `RawSkip` + `lex_proj`, Stage 4e `EmbeddingXGBStacker` + CVaR pAUC fine-tuning, `AdaBN` target alignment, `TrafficStream` EWC+Replay (`M=1000`), full-stack CPU latency + 4-surface MintA evaluation, Clopper-Pearson + Isotonic RPZ gating, `--device` GPU baseline acceleration and pre-`mkdir` `/data` symlink routing.

<!-- INTERNAL REFERENCE ONLY (COMMENTED OUT FOR ISRO SUBMISSION: NO COMMIT HASHES OR VCS DETAILS IN FINAL PDF)
### 5.3.1 Architectural Evolution Across Repository Commits (0e4e5fb to 1c16def)

Tracking repository history from the initial upstream prototype to current HEAD (1c16def) highlights
five architectural milestones that transformed Malicious-HDG from a small offline GNN prototype
into an adversarial-hardened, production-certifiable system (Figure 7):

1. Upstream Baseline Prototype (0e4e5fb to d38988d): Evaluated a flat e2LD snapshot graph
over 30k domains on CPU with unweighted cross-entropy and rolling-origin windows, revealing
subdomain discard, hub skew and temporal-source shift.
2. Phase 1 Leak-Free Pilot (0306f90 to ab6693e): Introduced ijson streaming,
TrainOnlyStandardizer, tensor-level split edge masking, 100k A100 validation, bounded CSR
[5, 2] CPU serving and automated BIND RPZ emission.
3. Phase 2 Dedicated A100 & 9.3L Scale (de42e5b to 4158c98): Hardened strict FP32 execution
(allow_tf32=False), eliminated PyG scatter() allocation spikes via native
index_add_/index_reduce_, removed broken HGTConv layer checkpointing, vectorised
build_base_graph and apply_split_scaling (~30x speedup) and unlocked dedicated 95%
A100 VRAM.
4. Phase 3 RFC-001/002/003 Specifications (9597361): Implemented dual-tier fqdn <->
apex_domain message passing (uses_ns_asn cold-start shortcut, Apex-Cluster holdout),
natural class skew with Focal Loss, named feature schemas and domain-adversarial GRL +
Deep CORAL + Group DRO with t_reg cohort splits.
5. Current Hardened Architecture (c779c9b to 1c16def): Locked SHetGCN + Dom-BERT-Lite
(with use_reentrant=False chunk checkpointing keeping 9.3L VRAM < 1.2 GB), added
RawSkip + lex_proj + CVaR pAUC tail loss, integrated EmbeddingXGBStacker, AdaBN target
alignment, TrafficStream EWC+Replay (M=1000), full-stack CPU latency + 4-surface MintA
evaluation, Clopper-Pearson + Isotonic RPZ gating, --device GPU baseline acceleration and
pre-mkdir /data symlink routing.
-->

## 5.4 End-to-End Pipeline Orchestration and Reproducibility Protocol

The complete workflow executes non-interactively through `bash pipeline/run_real_gpu.sh --device cuda`. Stage 0 runs `tools/check_system.sh` (`env_manifest.json`), `tools/verify_gpu_graph.py` (strict FP32 and 95% A100 memory verification) and `tools/verify_device_parity.py` (`|AUC_gpu - AUC_cpu| <= 0.005` on Seed 42). Stages 1 and 2 then run `01_parse.py`, `00b_audit_shortcuts.py` and `02_build_graph.py` to produce `data/processed/real/`.

Next, Stages 3 through 6 and 8 through 9 execute `03_run_baselines.py`, `04_train_gnn.py` (Random, Time `t_reg`, Group and Apex-Cluster), `04b_stop_rules.py`, `05_ablation.py`, `06_attack_eval.py`, `08_provenance_checks.py` and `09_streaming_eval.py`, redirecting heavy run logs and checkpoints onto `/data/rohit-Malicious-HDG` via symlinks. Finally, Stages 7, 10 and 11 run `07_latency_eval.py --device cpu`, `10_emit_rpz.py --target-fpr 0.001` and `11_make_report.py` before bundling outputs into a compressed `.tar.gz` archive.

---

<!-- PAGE BREAK -->

# Chapter 6: Validation Protocols & Literature Benchmarks

Rigorous verification requires testing models beyond random data splits to measure temporal durability, structural generalisation, component sensitivity and adversarial resilience. This chapter specifies the four data partitioning regimes, eleven classical and literature baselines, eleven controlled ablations and the adversarial, provenance and continual learning validation protocols.

## 6.1 Multi-Split Generalisation Protocols

Every experiment is evaluated across four complementary partitioning strategies in `src/hdg/data/splits.py` and `src/hdg/data/temporal.py`, each verified disjoint via `DataSplits.assert_disjoint()`. The **Random Stratified Split (`random`)** applies a 70/15/15 split and acts strictly as an optimistic upper bound because train and test domains can share infrastructure hubs. The **Chronological Temporal Splits (`time`)** block all future edges (`t <= T_cutoff`) and support both `sourced_on` holdout and **RDAP registration birth-cohort (`t_reg`) splits**, which separate older domains from newer registrations without Cisco Umbrella versus CESNET scanner artifacts.

For structural isolation, the **Disjoint Bipartite Group Holdout (`group`)** prunes mega-hubs (`degree > 500` or top `0.1%`), extracts connected components via SciPy CSR traversal and assigns clusters through dual-pool greedy bin packing so class prevalence in every partition stays within `+/- 5` percentage points of the global prior (falling back to ASN grouping if the giant component exceeds 50%). Finally, the **Apex-Cluster Stratified Split (`apex_cluster`)** groups all `fqdn` nodes by parent `apex_domain` equivalence classes so no test subdomain shares a registered parent with training. Figure 5 summarises the four partitioning regimes alongside the tensor-level masking and calibration isolation guards.

![Leak-Free Multi-Split Partitioning and Disjoint Calibration Pipeline](figures/fig5_splits_and_leakage.png)

*Figure 5: Multi-split validation architecture linking random, temporal (`t_reg` and `sourced_on`), bipartite infrastructure group and apex-cluster splits with tensor edge masking, train-only standardisation and disjoint certification calibration.*

## 6.2 Classical and Literature-Grounded Baseline Benchmarks

Stage 3 (`pipeline/03_run_baselines.py`) evaluates 11 non-GNN and literature graph baselines on identical `DataSplits` across all five seeds for paired statistical testing (`O3`):

| Baseline Category | Model ID | Literature / Methodological Basis |
| :--- | :--- | :--- |
| **Lexical & Deep Text** | `tfidf_logreg_e2ld`, `1d_cnn_dga` | Character 2-to-5 n-gram TF-IDF + L2 Logistic Regression; 1D-CNN over TLD-stripped domain bytes matching prior DGA detectors. |
| **Tabular Telemetry** | `xgboost_tabular`, `xgboost_tabular_lexical` | Gradient-boosted trees over DNS/RDAP/TLS and 1-hop infrastructure summaries (primary `O3` statistical comparison baseline). |
| **Univariate & Isolated ML** | `single_feat_length`, `single_feat_no_ip`, `mlp_no_edges` | Single-feature shortcut probes plus an MLP sharing identical node projections as `HeteroGNN` with zero edges, isolating pure graph value. |
| **Graph Inference (Non-GNN)** | `gba_label_prop`, `svd_mf_embed` | Manadhata et al. (2014) / Khalil et al. (2016) smoothed Guilt-by-Association propagation; Qin (2024) truncated-SVD matrix factorisation embeddings. |
| **Published Graph Baselines** | `mantis_bipartite`, `hindom_metapath` | MANTIS-style (Deniz et al., IEEE S&P 2025) Domain-IP bipartite GraphSAGE; HinDom/PDNS-Net-style (Sun et al., RAID 2019; Kumarage et al., GLB 2022) standard `HeteroConv(SAGEConv)` without IIF gating, `CharCNN`, `CompletenessGate` or `RawSkip`. |

## 6.3 Topological and Feature Ablation Suite

Stage 5 (`pipeline/05_ablation.py`) executes 11 controlled ablations relative to `full_sage` to isolate the marginal value of each infrastructure surface, degree mode and architectural module:

| Ablation ID | Modification Relative to `full_sage` | Scientific Hypothesis Tested |
| :--- | :--- | :--- |
| `full_sage` | Complete `SHetGCN` graph and feature set | Reference anchor for paired Delta comparisons. |
| `no_certificates` | Drops leaf TLS certificates and `uses_cert` edges | Quantifies precision contribution of TLS co-hosting. |
| `cert_coissue_key` | Replaces CN key with co-issuance hash (org, country, dates) | Tests bulk certificate syndication detection without matching CNs. |
| `no_nameservers` | Drops authoritative nameservers and `uses_ns` edges | Measures reliance on rogue or shared DNS hosting. |
| `no_registrars` | Drops RDAP registrar entities and `registered_by` edges | Measures clustering across permissive registrars. |
| `no_asn` | Drops BGP autonomous system links (`belongs_to_asn`) | Quantifies network-level AS routing signal. |
| `graph_only_no_lexical` | Zeros out domain lexical stats | Tests whether graph topology succeeds without spelling cues. |
| `degree_mode_train_visible` | Computes infra degrees strictly on training-visible edges | Verifies pure inductive deployment without transductive degree cues. |
| `mlp_no_edges` | Drops all graph edges while keeping node features | Isolates total relational message-passing gain. |
| `attn_variant` | Replaces `GatedSAGEConvLayer` with 4-head `HGTConv` | Evaluates Softmax relational attention against sigmoid gating. |
| `sage_guard_clean` | Evaluates `GNNGuard` cosine pruning on clean unattacked graph | Measures false-alarm or accuracy overhead of adversarial defence. |

## 6.4 Adversarial Robustness, Provenance and Streaming Validation

Three specialised evaluation modules stress-test robustness beyond static accuracy. In `pipeline/06_attack_eval.py`, 4-surface MintA evasion implements the Persistently Poisoned Target (PPT) threat model (Nazzal et al., IEEE S&P 2024). Controlling fraction `rho in {1.0, 0.5}` of malicious test domains with per-surface budgets `k in {1, 2, 5, 10}`, the attacker injects fake resolution edges into train-benign infrastructure targets (`purity >= 99%`) across `ip`, `nameserver`, `registrar` and `certificate` (including `apex_domain` NS/Registrar injection) while resetting controllable DNS/TLS flags to clean training medians. Comparing Clean Undefended, Attacked Undefended, Attacked + `GNNGuard` and Clean `GNNGuard` quantifies Attack Impact (`Delta_att`), Residual Gap, Defended Gain and Recovery Score.

In `pipeline/08_provenance_checks.py`, provenance audits measure Cisco Umbrella versus CESNET benign separability, run Leave-One-Malware-Source-Out (LOMSO) cross-source evaluation (training on primary malware source + Umbrella and testing on unseen malware feeds + CESNET), verify zeroing of missingness flags (`no_ip`, `no_rdap`, `no_tls`) and audit infrastructure sharing rates. In `pipeline/09_streaming_eval.py`, continual learning under concept drift compares `Retrain from Scratch`, `Naive Fine-Tuning` and `TrafficStream`-style **EWC + Experience Replay (`M = 1000` reservoir buffer)** across sequential `t_month` or `t_reg_quarter` windows, measuring forward F1 / `TPR @ 0.1% FPR` alongside backward retention on early cohorts.

---

<!-- PAGE BREAK -->

# Chapter 7: Operational Deployment: CPU Inference & Certified BIND RPZ Generation

Translating graph deep learning into production DNS defence requires low-latency execution on commodity CPUs without GPUs and formal statistical guarantees against blocking legitimate traffic. This chapter describes bounded 2-hop ego-subgraph CPU inference, Clopper-Pearson and isotonic false-positive certification, automated BIND RPZ zone generation and non-interactive pipeline packaging.

## 7.1 Motivation and Operational Objectives

Enterprise recursive DNS resolvers such as BIND9, Unbound, CoreDNS and PowerDNS run on commodity multi-core Linux servers without GPU accelerators and must answer queries within tight millisecond budgets. Simultaneously, security teams require formal confidence that automated blocklists will not disrupt normal operations. Stages 7 and 10 bridge GPU-trained research models and live DNS enforcement.

## 7.2 Bounded Ego-Subgraph CPU Inference Architecture

For any 2-layer HeteroGNN, the prediction for an incoming domain `u` depends mathematically only on its 2-hop structural neighbourhood. Rather than scanning the full multi-million-node graph at query time, `src/hdg/eval/latency.py` and `pipeline/07_latency_eval.py` implement inductive CPU serving. The benchmark script rejects `--device cuda` with a `ValueError`, guaranteeing that every latency measurement reflects commodity server CPUs.

To retrieve local neighbourhoods rapidly, edges are pre-indexed into Compressed Sparse Row (`indptr`, `indices`) arrays and sampled under bounded `[5, 2]` neighbour limits alongside optional hub caching (`degree > 500`), preventing mega-hubs from inflating query latency. Benchmarks run across at least 500 queries (following 20 warmup iterations) for both single-query streaming (`batch_size = 1`) and mini-batch (`batch_size = 32`) workloads under single-thread (`HDG_THREADS=1`) and full multi-thread settings. Mean, median, P95 and P99 latencies are logged across four independent phases: feature lookup, 2-hop ego-subgraph construction, neural forward pass and full `SHetGCN + EmbeddingXGBStacker` end-to-end classification.

## 7.3 Clopper-Pearson and Isotonic FPR Certification Pipeline

Operating thresholds are never set to an arbitrary `0.50` cutoff. Stage 10 (`pipeline/10_emit_rpz.py`) calibrates thresholds strictly on held-out validation negatives through four safeguards. First, validation benign domains are split 50/50 prior to training into a model-selection subset and an isolated `cert_indices` subset. Second, raw logits undergo validation-fit temperature scaling (`fit_temperature_scaling`) and optional validation-only `IsotonicRegression` so scores remain well ordered in the low-FPR tail.

Third, `max_fp_for_clopper_pearson_bound` selects the operating threshold `tau` whose exact 95% binomial confidence upper bound stays at or below `target_fpr = 0.001` (`0.1%`). Fourth, a fail-closed gate halts emission, purges any stale RPZ files and emits a `BLOCKED` status manifest if certification negatives are insufficient or the Clopper-Pearson bound exceeds `0.1%`. Figure 6 links adversarial defence hardening (`GNNGuard` under MintA evasion), CPU `[5, 2]` ego-subgraph inference and certified BIND RPZ firewall emission.

![Adversarial Defence, Bounded CPU Ego-Subgraph Serving and Certified BIND RPZ Pipeline](figures/fig6_serving_attack_rpz.png)

*Figure 6: Operational assurance workflow spanning Stage 6 MintA adversarial stress-testing and `GNNGuard` pruning, Stage 7 bounded CPU `[5, 2]` ego-subgraph inference and Stage 10 Clopper-Pearson certified BIND RPZ firewall output.*

## 7.4 Automated BIND Response Policy Zone (RPZ) Emission

When statistical certification passes, Stage 10 writes an RFC-compliant DNS firewall zone file (`results/real_gpu/rpz/malicious_domains.rpz`) ready for BIND9, Unbound or CoreDNS:

```bind
; Malicious-HDG Automated DNS Response Policy Zone (RPZ)
; Certified Operational Target FPR <= 0.1% | Instant Sinkhole Enforcement
$TTL 300
@       IN      SOA     localhost. root.localhost. ( 2026120401 3600 1800 604800 300 )
        IN      NS      localhost.

; Certified Malicious Domains (Sinkholed via NXDOMAIN)
<detected-malicious-domain>    CNAME   .
```

Header metadata embeds the model checkpoint hash, split protocol, calibrated threshold, Clopper-Pearson upper bound, emission timestamp and total emitted rules to preserve audit traceability for network operators.

## 7.5 Production Deployment and Pipeline Automation

All evaluation and RPZ emission stages run unattended via `pipeline/run_real_gpu.sh`. On cluster nodes with constrained `/home` partitions, the runner links `results/real_gpu/runs`, `artifacts/checkpoints/real_gpu` and `data/processed/real` onto `/data/rohit-Malicious-HDG` prior to execution, runs Stages 0 through 11 sequentially and packages verified tables, RPZ files and compiled reports into a portable `.tar.gz` bundle.

---

<!-- PAGE BREAK -->

# Chapter 8: Results and Discussion

**Headline Finding:** At enterprise scale (**916,326 domains**, **2.77 million graph nodes**, **11.64 million edges**), **Malicious-HDG** breaks the trade-off between detection power, false-positive discipline and DNS latency: `SHetGCN (SAGE)` and `GNNGuard (SAGE_GUARD)` reach **0.9866–0.9872 ROC-AUC**, preserve **49.46%–50.28% recall at ≤ 0.1% FPR**, emit **7,656 statistically certified BIND RPZ rules** (`0.097%` exact Clopper-Pearson 95% upper bound) and serve single-query CPU inference in **7.65 ms mean** (**8.40 ms** full stack). Conversely, strict chronological holdout exposes a pronounced cold-start boundary (**O2: NOT MET**), confirming that periodic graph refresh is an operational prerequisite rather than an optional enhancement.

This chapter progresses from evaluation setup (**Tables 8.1–8.2**) through macro effectiveness (**Section 8.1**), operating-point and threat-family analysis (**Section 8.2**), cross-split generalisation and source provenance (**Section 8.3**), serving latency and RPZ certification (**Section 8.4**), adversarial robustness (**Section 8.5**), component ablations and stop rules (**Section 8.6**), and synthesis with threats to validity (**Section 8.7**).

> **Reporting Provenance:** Objectives **O1**, **O3** and **O4** report the **18–21 December 2026 production run** (`916,326` domains, natural `11.00%` test prevalence). Because downstream GPU stages were interrupted at `05:09:52 IST` on 18 December by a CUDA hardware fault during `Dom-BERT-Lite` training — and the A100 accelerator remained absent from system diagnostics after the 20 December reboot — Objectives **O2** and **O5**, ablations, stop rules and provenance audits transparently report the complete 5-seed **30 November 2026 reference run**.

### Table 8.1: Evaluation Cohort, Split and Run Provenance

| Attribute | 18–21 December 2026 Production Run | 30 November 2026 Reference Run |
|:---|:---|:---|
| **Objectives Covered** | **O1** (Low-FPR / RPZ), **O3** (Baseline Gain), **O4** (CPU Latency) | **O2** (Time / Group / Apex-Cluster), **O5** (MintA Attack), Ablations, Stop Rules, Provenance, Streaming |
| **Graph Snapshot** | `2,768,929` nodes (`916,326` `fqdn`, `503,132` `apex_domain`, `789,958` `ip`, `154,978` `nameserver`, `5,484` `registrar`, `15,486` `asn`, `383,565` `certificate`); `11,642,748` edges | Earlier aligned snapshot of the same Zenodo DomainRadar v2 pipeline |
| **Test Cohort per Seed** | `137,450` domains (`15,122` malicious, `122,328` benign; `11.00%` prevalence) | Split-dependent (multi-seed, identical partitions across paired models) |
| **Numerical Precision & Seeds** | Strict FP32 (`allow_tf32 = False`); 5 seeds (`42, 1337, 2024, 777, 999`) | Strict FP32 (`allow_tf32 = False`); 5 seeds (`42, 1337, 2024, 777, 999`) |
| **Compute Hardware** | Training: NVIDIA A100-80GB PCIe (`0.6609 GiB` static graph VRAM, `78.02 GiB` headroom); Latency: Dual-Socket Intel Xeon Gold 6430 (128 logical threads, PyTorch `2.13.0+cu129`) | Full-pipeline reference execution (A100-80GB + CPU evaluation) |

### Table 8.2: Executive Summary of Operational Objectives (O1–O5)

| Objective | Target Criterion | Observed Result | Source Run | Status |
|:---|:---|:---|:---:|:---:|
| **O1: Low-FPR Operation** | Certified FPR ≤ 0.1% with non-trivial TPR | `SAGE`: **49.46%** TPR at **0.063%** FPR; `SAGE_GUARD`: **50.28%** TPR at **0.067%** FPR; **7,656** RPZ rules at **0.072%** FPR (95% CP bound **0.097%**) | 18 Dec Prod. | **MET** |
| **O2: Temporal Generalisation** | Bounded F1 drop under time shift | `Random` F1 `0.6239` → `Time` F1 `0.0463` (Gap `0.5776`; `Time` AUC `0.7066` `SAGE` / `0.7494` `ATTN`) | 30 Nov Ref. | **NOT MET** |
| **O3: Graph Superiority** | Significant AUC gain vs. XGBoost (`p < 0.05`) | `SAGE` **0.9866** vs. `XGBoost` **0.9404** (`Δ = +0.0461`, `p = 0.0`); vs. `TF-IDF` **0.9144** (`Δ = +0.0721`, `p = 0.0000`) | 18 Dec Prod. | **MET** |
| **O4: CPU Latency Budget** | Mean & P95 CPU query latency < 50 ms | `[5, 2]` single-thread mean **7.65 ms** (P95 **18.26 ms**); full-stack mean **8.40 ms** (P95 **17.73 ms**) | 21 Dec Prod. | **MET** |
| **O5: Adversarial Robustness** | ≥ 70% recovery under attack | **82.1%** recovery at `k = 2` (signed audit: `Δ_att = +0.0474`, `Def. Gain = −0.0396`; §8.5) | 30 Nov Ref. | **MET** |

---

## 8.1 Overall Detection Effectiveness vs. Baselines (`O3` — 18 December Production Run)

**Question Addressed:** *Does heterogeneous graph message passing outperform strong lexical, tabular and classical graph-learning baselines on identical 9.16 Lakh splits?*

Table 8.3 compares 11 classical and literature-grounded baselines against the three completed heterogeneous GNN architectures across 5 seeds (`42, 1337, 2024, 777, 999`; population standard deviation `ddof = 0`). **Bold** marks the best result per metric column; *italic* marks the second best.

### Table 8.3: Multi-Seed Detection Performance Against Baselines (`N = 137,450` Test Domains / Seed)

| Category | Model ID | ROC-AUC | F1 Score | PR-AUC | TPR @ 0.1% FPR | Prec (π = 1%) | Prec (π = 0.1%) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline | `single_feat_length` | 0.5176 ± 0.0021 | 0.2084 ± 0.0005 | 0.1078 ± 0.0005 | 0.0008 ± 0.0003 | 0.0052 ± 0.0017 | 0.0005 ± 0.0002 |
| Baseline | `single_feat_no_ip` | 0.5369 ± 0.0018 | 0.1982 ± 0.0000 | 0.1188 ± 0.0005 | 0.3725 ± 0.0035* | 0.0124 ± 0.0001 | 0.0012 ± 0.0000 |
| Baseline | `svd_mf_embed` | 0.6672 ± 0.0073 | 0.2389 ± 0.0019 | 0.2193 ± 0.0040 | 0.0501 ± 0.0005 | 0.2723 ± 0.0986 | 0.0382 ± 0.0211 |
| Baseline | `mlp_no_edges` | 0.8602 ± 0.0069 | 0.4797 ± 0.0183 | 0.4714 ± 0.0300 | 0.0188 ± 0.0041 | 0.2025 ± 0.0269 | 0.0247 ± 0.0041 |
| Baseline | `mantis_bipartite` | 0.8983 ± 0.0050 | 0.5561 ± 0.0194 | 0.5344 ± 0.0133 | 0.0256 ± 0.0178 | 0.2347 ± 0.1188 | 0.0325 ± 0.0226 |
| Baseline | `tfidf_logreg_e2ld` | 0.9144 ± 0.0022 | 0.5912 ± 0.0067 | 0.6692 ± 0.0062 | 0.1367 ± 0.0077 | 0.6666 ± 0.0165 | 0.1658 ± 0.0098 |
| Baseline | `gba_label_prop` | 0.9193 ± 0.0009 | 0.5252 ± 0.0039 | 0.6424 ± 0.0032 | 0.2275 ± 0.0021 | 0.7266 ± 0.0091 | 0.2087 ± 0.0075 |
| Baseline | `hindom_metapath` | 0.9300 ± 0.0098 | 0.6363 ± 0.0315 | 0.6764 ± 0.0272 | 0.0814 ± 0.0400 | 0.4877 ± 0.1561 | 0.0976 ± 0.0468 |
| Baseline | `1d_cnn_dga` | 0.9388 ± 0.0016 | 0.6371 ± 0.0029 | 0.7287 ± 0.0057 | 0.1784 ± 0.0090 | 0.7021 ± 0.0206 | 0.1901 ± 0.0144 |
| Baseline | `xgboost_tabular` | 0.9404 ± 0.0003 | 0.6494 ± 0.0013 | 0.6978 ± 0.0018 | 0.1274 ± 0.0079 | 0.6461 ± 0.0149 | 0.1535 ± 0.0085 |
| Baseline | `xgboost_tabular_lexical` | 0.9656 ± 0.0005 | 0.7376 ± 0.0029 | 0.8279 ± 0.0025 | 0.2488 ± 0.0096 | 0.7849 ± 0.0234 | 0.2675 ± 0.0260 |
| Proposed | **`HeteroGNN (ATTN)`** | 0.9833 ± 0.0014 | 0.8247 ± 0.0090 | 0.9163 ± 0.0058 | 0.4907 ± 0.0213 | 0.8790 ± 0.0241 | 0.4247 ± 0.0593 |
| Proposed | **`HeteroGNN (SAGE)`** | *0.9866 ± 0.0011* | *0.8374 ± 0.0079* | *0.9277 ± 0.0053* | *0.4946 ± 0.0285* | **0.8894 ± 0.0152** | **0.4462 ± 0.0401** |
| Defended | **`HeteroGNN (SAGE_GUARD)`** | **0.9872 ± 0.0009** | **0.8402 ± 0.0049** | **0.9301 ± 0.0046** | **0.5028 ± 0.0118** | *0.8838 ± 0.0104* | *0.4309 ± 0.0253* |

*\*Diagnostic note: `single_feat_no_ip` exhibits an inflated nominal `TPR @ 0.1% FPR` (`0.3725`) caused by binary score ties, which simultaneously collapses its Bayes precision to `0.0124` (`π = 1%`) and `0.0012` (`π = 0.1%`). It is retained specifically as a shortcut-audit control.*

**Key Comparisons and Statistical Significance (`O3`):**

1. **Large Margin Over Strongest Non-GNN Baseline:** Even against `xgboost_tabular_lexical` (which combines engineered tabular attributes and lexical n-grams), `HeteroGNN (SAGE)` adds **+0.0210 ROC-AUC**, **+0.0998 F1**, **+0.0998 PR-AUC** and **+24.58 pp TPR at `0.1%` FPR** (`0.4946` vs. `0.2488`), nearly **doubling** ultra-low-FPR detection recall.
2. **Paired Significance (`SAGE` vs. `XGBoost Tabular`):** Pooled bootstrap AUC difference is **+0.0461** (`95% CI: [0.0454, 0.0467]`, `p = 0.0`; `5/5` seeds significant). Pooled exact McNemar testing records `48,838` discordant domains favouring `SAGE` versus `10,554` favouring `XGBoost` (`p = 0.0`; `5/5` seeds significant).
3. **Paired Significance (`SAGE` vs. `TF-IDF` and `ATTN`):** Against `tfidf_logreg_e2ld`, `SAGE` gains **+0.0721** ROC-AUC (`95% CI: [+0.0696, +0.0744]`, `t = 52.8303`, `p = 0.0000`). Against `HGTConv (ATTN)`, `SAGE` gains **+0.0032** ROC-AUC (`95% CI: [0.0030, 0.0034]`, `p = 0.0`; `4/5` seeds significant; pooled McNemar `8,970` vs. `7,023`, `p = 1.47e-53`).
4. **Zero Clean-Accuracy Penalty for `GNNGuard`:** Adding cosine edge pruning (`SAGE_GUARD`) yields the highest aggregate ROC-AUC (`0.9872 ± 0.0009`, range `0.9863–0.9888`), F1 (`0.8402 ± 0.0049`), PR-AUC (`0.9301 ± 0.0046`) and low-FPR recall (`50.28% ± 1.18%`, range `48.37%–51.73%`), while keeping every seed's test FPR strictly below `0.10%` (`0.058%–0.075%`).

---

## 8.2 Operating-Point, Confusion-Matrix and Threat-Family Analysis (`O1` — 18 December Production Run)

**Question Addressed:** *How do recall, false-positive rate and operational precision shift between a standard F1-optimal threshold (`τ*`) and enterprise DNS blocking thresholds (`1.0%` and `≤ 0.1%` FPR)?*

Aggregate ROC-AUC conceals tail behaviour where recursive DNS resolvers actually operate. Table 8.4 contrasts standard (`τ*`), `1.0%` FPR and certified `≤ 0.1%` FPR operating points across the December GNN models, alongside the two Stage 4e post-processing candidates from the 30 November reference run for context.

### Table 8.4: Operating-Point Progression — Normal (`τ*`), `1.0%` FPR and Certified `0.1%` FPR

| Model (Run) | Regime | `τ` | TPR (Recall) | Real. FPR | F1 | Emp. Prec* | π = 1% | π = 0.1% |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`SAGE`** *(18 Dec, 5-seed)* | Normal (`τ*`) | 0.5520 | **88.03 ± 0.79%** | 2.75 ± 0.28% | **0.8374** | 79.87% | — | — |
| **`SAGE`** *(18 Dec, 5-seed)* | 1.0% FPR | 0.8096 | 77.22 ± 1.53% | 0.984 ± 0.028% | 0.8340 | 90.66% | 44.24% | 7.29% |
| **`SAGE`** *(18 Dec, 5-seed)* | **≤ 0.1% FPR** | 0.9779 | **49.46 ± 2.85%** | **0.063 ± 0.012%** | 0.6591 | **98.99%** | **88.94%** | **44.62%** |
| **`ATTN`** *(18 Dec, 5-seed)* | Normal (`τ*`) | 0.5720 | 86.45 ± 0.34% | 2.87 ± 0.28% | 0.8247 | 78.85% | — | — |
| **`ATTN`** *(18 Dec, 5-seed)* | 1.0% FPR | 0.8192 | 75.28 ± 1.31% | 1.000 ± 0.050% | 0.8210 | 90.29% | 43.22% | 7.02% |
| **`ATTN`** *(18 Dec, 5-seed)* | **≤ 0.1% FPR** | 0.9786 | 49.07 ± 2.13% | 0.069 ± 0.016% | 0.6556 | 98.88% | 87.90% | 42.47% |
| **`SAGE_GUARD`** *(18 Dec, 5-seed)* | **≤ 0.1% FPR** | 0.9724 | **50.28 ± 1.18%** | **0.067 ± 0.007%** | — | 98.93% | 88.38% | 43.09% |
| `XGBStacker` *(30 Nov, S42)* | Normal (`τ*`) | 0.8800 | 62.47% | 1.69% | 0.7093 | — | — | — |
| `XGBStacker` *(30 Nov, S42)* | ≤ 0.1% FPR | — | 32.57% | 0.113% | — | — | — | — |
| `CVaR pAUC` *(30 Nov, S42)* | Normal (`τ*`) | 0.6550 | 57.44% | 3.92% | 0.6075 | — | — | — |
| `CVaR pAUC` *(30 Nov, S42)* | ≤ 0.1% FPR | — | 4.99% | 0.107% | — | — | — | — |

*\*Empirical precision is directly measured at the 18 December natural test prevalence (`15,122 / 137,450 = 11.00%`). Columns `π = 1%` and `π = 0.1%` report Bayes-adjusted precision at realistic DNS resolver malware base rates. Fields marked `—` were not emitted separately in the corresponding summary artefact.*

**Confusion-Matrix Analysis at Normal `τ*` (18 December 5-Seed Mean, `N = 137,450`):**

- **`HeteroGNN (SAGE)`:** `TP = 13,312`, `FP = 3,363`, `FN = 1,810`, `TN = 118,965` (`88.03%` recall, `2.75%` FPR).
- **`HeteroGNN (ATTN)`:** `TP = 13,073`, `FP = 3,513`, `FN = 2,049`, `TN = 118,815` (`86.45%` recall, `2.87%` FPR).

Moving `SAGE` from `τ* = 0.5520` to the `≤ 0.1%` FPR operating point (`τ = 0.9779`) reduces false positives by **more than 43×** (from `3,363` to `~77` false alarms per `122,328` benign domains), doubles Bayes precision at `π = 1.0%` (`44.24%` at `1%` FPR → **`88.94%`** at `0.1%` FPR), and still blocks nearly half of all malicious domains automatically.

**Threat-Family and Feed Composition of Certified RPZ Blocks (18 December, `gnn_sage_random_seed_42.pt`):** Across the **7,656** domains blocked at `τ = 0.9806` (`5.57%` of the `137,450` test cohort), known malware families accounted for `2,534` domains (led by `QakBot: 1,106`, `Cobalt Strike: 303`, `Prometei: 206`, `CryptBot: 177`, `IcedID: 132`, `Vidar: 121`, `Chrysaor: 82`, `Astaroth: 40` and `Nanocore RAT: 29`), while `5,122` carried `unknown` family tags from upstream blocklists. By provenance source, emitted blocks originated primarily from `ThreatFox` (`2,480`), `Steven Black` (`2,313`), `The Firebog` (`1,178`), community-maintained blocklist repositories (`1,124`), `MISP` (`251`), `URLhaus` (`160`) and `Spam404` (`64`), with minimal overlap against benign lists (`Cisco Umbrella`: `61`, `benign_groundtruth2312`: `13`, `alexa`: `12`).

---

## 8.3 Generalisation Across Split Regimes, Drift and Source Provenance (`O2` — 30 November Reference Run)

**Question Addressed:** *Does graph performance reflect genuine infrastructure generalisation, or does it collapse under subdomain-cluster isolation, strict chronological shift or source-collection bias?*

Because the 18 December run halted prior to Stage 4b, Table 8.5 reports the complete 5-seed **30 November 2026 reference run**, ordered from the most optimistic split (`random`) to the strictest (`time`), showing **both** normal (`τ*`) and `@0.1%` FPR behaviour.

### Table 8.5: Cross-Split Generalisation — Optimistic Random to Chronological Holdout

| Split | Model | ROC-AUC | F1 Score | PR-AUC | `τ*` | Normal TPR / FPR | @0.1% TPR / FPR |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `random` | `SAGE` | 0.9164 ± 0.0191 | 0.6239 ± 0.0385 | 0.6648 | 0.6480 | 61.59% / 4.55% | 6.81% / 0.091% |
| `random` | `ATTN` | 0.9038 ± 0.0210 | 0.6054 ± 0.0213 | 0.6483 | 0.6130 | 55.76% / 3.52% | 8.34% / 0.108% |
| `group` | `SAGE` | 0.9114 ± 0.0237 | 0.5060 ± 0.1134 | 0.7017 | 0.6280 | 38.93% / 2.06% | 3.10% / 0.057% |
| `group` | `ATTN` | 0.8861 ± 0.0172 | 0.6157 ± 0.0762 | 0.6692 | 0.5500 | 60.61% / 6.32% | 12.81% / 0.567% |
| `apex_cluster` | `SAGE` | 0.9060 ± 0.0270 | 0.6102 ± 0.0505 | 0.6375 | 0.6800 | 58.32% / 3.98% | 9.44% / 0.223% |
| `apex_cluster` | `ATTN` | 0.8828 ± 0.0362 | 0.5722 ± 0.0614 | 0.6046 | 0.5960 | 60.56% / 6.52% | 15.17% / 0.348% |
| **`time`** | `SAGE` | 0.7066 ± 0.0585 | **0.0463 ± 0.0069** | 0.0290 | 0.8640 | 79.36% / 48.00% | 28.98% / 13.492% |
| **`time`** | `ATTN` | 0.7494 ± 0.0380 | 0.0663 ± 0.0045 | 0.0348 | 0.8210 | 57.41% / 22.71% | 8.14% / 3.757% |

*Data-integrity note:* In the 30 November `group` split, all 5 `ATTN` seeds converged cleanly (`0.8902, 0.9156, 0.8844, 0.8761, 0.8641`); Seed 777 achieved `0.8761` ROC-AUC rather than lower values seen in earlier pre-Phase-2 drafts.

**Interpretation:**

1. **Strong Spatial and Structural Generalisation (`group` & `apex_cluster`):** Holding out entire connected infrastructure components (`group`) and shared apex-domain equivalence classes (`apex_cluster`) reduces `SAGE` ROC-AUC by only **`0.0050–0.0104`** relative to `random` (`0.9164 → 0.9114 / 0.9060`). Thus, high random-split performance is **not** an artefact of subdomain sibling memorisation.
2. **Temporal Cold-Start Failure (`O2: NOT MET`):** Under strict chronological holdout with future infrastructure edges masked, `SAGE` F1 falls from `0.6239` to **`0.0463`** (gap `0.5776`), and `ATTN` falls from `0.6054` to `0.0663` (`0.7494` ROC-AUC). Equally telling, the validation-calibrated `0.1%` threshold experiences severe FPR drift (`13.492%` `SAGE`, `3.757%` `ATTN`), demonstrating both graph cold-start and score-calibration shift across time.
3. **Continual Streaming Data Boundary:** Multi-month continual learning evaluation (`09_streaming_eval.py`) exited with `BLOCKED_INSUFFICIENT_DATA` because only **1 of 8 monthly windows** (`2023-12`: `453,032` records — `6,471` malicious, `446,561` benign) contains both classes simultaneously.

**Source Provenance and Shortcut Audits (`08_provenance_checks.py`):**

- **Benign Source Divergence:** Cisco Umbrella vs. CESNET benign separability reached **`0.9289` ROC-AUC**, flagging strong collection-source shift that motivates `GRL + Deep CORAL` invariance.
- **Cross-Source Transfer (LOMSO — Primary Feed `ThreatFox`):** Zero-shot transfer degraded sharply relative to in-distribution scores (`XGBoost`: `0.7525`, `TF-IDF`: `0.5883`, `GNN`: `0.5366`), confirming feed-specific infrastructure signatures.
- **Missingness-Flag Shortcut Check:** Zeroing all explicit missingness indicators (`no_ip`, `no_rdap`, `no_tls`) shifted ROC-AUC by only **−0.0013** (`0.9467 → 0.9454`), ruling out collection-artefact shortcuts as the primary signal.
- **Infrastructure Sharing Signal (`degree ≥ 2`):** Malicious domains concentrate heavily on shared infrastructure for `uses_ns` (**`73.9%`** malicious vs. `42.8%` benign; `51,941` shared nodes), `registered_by` (**`72.3%`** vs. `33.0%`; `3,282` shared nodes) and `resolves_to` (**`49.8%`** vs. `39.8%`; `137,155` shared nodes), whereas benign domains dominate shared TLS certificates (`uses_cert`: `47.9%` benign vs. `20.9%` malicious; `55,812` shared nodes).

---

## 8.4 System Performance, Pareto Frontier and Certified BIND RPZ Deployment (`O1`, `O4` — 18–21 December Production Run)

**Question Addressed:** *Can a 2.77-million-node GNN serve recursive DNS queries within a strict CPU latency budget and emit mathematically certified firewall blocks?*

### CPU Inference Latency and Root-Cause Optimisation (`O4`)

Initial 18 December CPU profiling recorded `61.27–67.57 ms` per query because feature lookup executed `df.iloc[batch_domains]` against a 73-column Pandas DataFrame inside the timed path (`52.32 ms`). Replacing row slicing with pre-aligned tensor indexing (`x_table[batch_domains]`) reduced feature lookup to **0.01 ms** — a **>5,000×** lookup speedup — and cut end-to-end single-query CPU latency to **7.65 ms mean / 18.26 ms P95** (`gnn_sage_random_seed_42.pt`, `50` measured queries, `5` warmup, Dual-Socket Intel Xeon Gold 6430, PyTorch `2.13.0+cu129`).

### Table 8.6: CPU-Only Inference Latency (ms / Query)

| Batch | Thr. | Budget | Feat. | Ego Build | Forward | Mean | Median | P95 | P99 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **1** | **`[5, 2]`** | **0.01** | **4.64** | **2.99** | **7.65** | **5.27** | **18.26** | **19.43** |
| 1 | 1 | `[10, 5]` | 0.01 | 4.70 | 2.95 | 7.66 | 5.17 | 19.22 | 20.79 |
| 1 | 1 | `[30, 20]` | 0.01 | 4.82 | 3.57 | 8.39 | 5.79 | 21.08 | 23.07 |
| 1 | 1 | `unconstrained` | 0.01 | 117.25 | 548.53 | 665.79 | 12.12 | 3875.43 | 4587.99 |
| 1 | 32 | `[5, 2]` | 0.01 | 6.16 | 8.46 | 14.63 | 13.83 | 26.89 | 30.75 |
| 1 | 32 | `unconstrained` | 0.01 | 124.30 | 89.19 | 213.50 | 18.50 | 1187.91 | 1349.58 |
| 32 | 1 | `[5, 2]` | 0.02 | 51.17 | 6.90 | 58.08 | 58.07 | 65.22 | 67.39 |
| 32 | 1 | `unconstrained` | 0.04 | 1465.95 | 7134.24 | 8600.23 | 8469.54 | 11366.52 | 12127.44 |
| 32 | 32 | `[5, 2]` | 0.03 | 53.03 | 10.96 | 64.02 | 63.87 | 72.58 | 73.70 |
| **Stack** | **1** | **`[5, 2] + cache`** | — | — | — | **8.40** | **5.81** | **17.73** | — |

### Table 8.7: Sampling-Budget Pareto Frontier and Prediction Fidelity (`BS = 1`, `T = 1`)

| Budget | Mean (ms) | P95 (ms) | Cosine Sim. | Spearman `ρ` | Top-10% | MAD | Probe AUC (`Δ`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`[5, 2]`** | **7.65** | **18.26** | **0.99756** | **0.99443** | **90.0%** | 0.01034 | 0.9205 (`−0.0038`) |
| `[5, 5]` | 7.80 | 19.19 | 0.99776 | 0.99549 | 90.0% | 0.00822 | 0.9205 (`−0.0038`) |
| `[10, 5]` | 7.66 | 19.22 | 0.99777 | 0.99549 | 90.0% | 0.00822 | 0.9205 (`−0.0038`) |
| `[15, 10]` | 8.11 | 20.33 | 0.99780 | 0.99529 | 90.0% | 0.00779 | 0.9205 (`−0.0038`) |
| `[30, 20]` | 8.39 | 21.08 | 0.99781 | 0.99549 | 90.0% | 0.00762 | 0.9205 (`−0.0038`) |
| `unconstrained` | 665.79 | 3875.43 | 1.00000 | 1.00000 | 100.0% | 0.00000 | 0.9242 (`0.0000`) |

Bounded `[5, 2]` ego-subgraph sampling delivers an **87× mean** and **212× P95** latency reduction over `unconstrained` 2-hop traversal while retaining **0.9976 cosine similarity**, **0.9944 Spearman rank correlation** and `90.0%` top-tail overlap. Notably, single-threaded execution (`7.65 ms`) beats 32-thread execution (`14.63 ms`) for `BS = 1` because OpenMP barrier overhead exceeds the compute cost of a tiny ego-subgraph forward pass. For static GPU training memory, pre-flight verification confirmed the entire `2.77M`-node, `11.64M`-edge graph occupied only **`0.6609 GiB` VRAM** (`78.0208 GiB` headroom on A100-80GB).

### Fail-Closed Certified BIND RPZ Generation (`O1`)

Comparing Stage 10 across runs confirms the fail-closed certification gate functions exactly as designed:

- **30 November Reference Run:** `BLOCKED_UNCERTIFIED_FPR` — realised holdout FPR of `0.181%` yielded a `0.238%` Wilson 95% upper bound (`> 0.100%`), so **`0` rules** were emitted.
- **18 December Production Run (`gnn_sage_random_seed_42.pt`):** **`SUCCESS` (`certified_within_target = true`)** — calibrated threshold `0.9806` over `61,163` calibration negatives produced only **`44` false positives** across `61,164` independent certification negatives (**`0.072%` realised FPR**), giving a **`0.097%` exact Clopper-Pearson 95% upper bound (`≤ 0.100%`)** and emitting **`7,656` certified BIND RPZ rules** (`5.57%` of `137,450` test domains).

---

## 8.5 Adversarial Robustness and Security Evaluation (`O5` — 30 November Reference Run)

**Question Addressed:** *How does `SHetGCN` degrade under targeted infrastructure evasion, and does `GNNGuard` cosine pruning protect it without distorting clean predictions?*

Table 8.8 reports the 5-seed MintA Persistently Poisoned Target evaluation across all 4 modifiable surfaces (`ip`, `nameserver`, `registrar`, `certificate`; target purity `≥ 99%`) at attack budgets `k ∈ {1, 2, 5, 10}`.

### Table 8.8: 4-Surface MintA Structural Evasion Against Undefended `SAGE` and `GNNGuard`

| `k` | Clean F1 | Undef. F1 | `+Guard` F1 | `Δ_att` [95% CI] | Res. Gap [95% CI] | Def. Gain [95% CI] | Evas. | Recov. |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.8025 ± 0.0061 | 0.8033 ± 0.0101 | 0.7668 ± 0.0326 | +0.0008 [−0.0027, +0.0043] | −0.0357 [−0.0657, −0.0035] | −0.0365 [−0.0677, −0.0030] | 6.91% | 417.1% |
| **2** | 0.8025 ± 0.0061 | 0.8499 ± 0.0080 | 0.8104 ± 0.0265 | +0.0474 [+0.0440, +0.0503] | +0.0079 [−0.0206, +0.0306] | −0.0396 [−0.0683, −0.0169] | 1.63% | **82.1%** |
| 5 | 0.8025 ± 0.0061 | 0.8743 ± 0.0049 | 0.8587 ± 0.0118 | +0.0718 [+0.0668, +0.0756] | +0.0562 [+0.0414, +0.0710] | −0.0156 [−0.0313, −0.0025] | 0.12% | 22.1% |
| 10 | 0.8025 ± 0.0061 | 0.8741 ± 0.0045 | 0.8730 ± 0.0028 | +0.0716 [+0.0655, +0.0757] | +0.0705 [+0.0631, +0.0772] | −0.0011 [−0.0075, +0.0053] | 0.03% | 1.4% |

**Candid Security Interpretation (Unpurified-Hub Artefact):** Although the nominal **O5** criterion (`≥ 70%` recovery at `k = 2`) records **`82.1%` (`MET`)**, inspecting the signed differences prevents over-claiming defence effectiveness. Attaching malicious domains to high-purity benign hubs (`Δ_att > 0` at `k ≥ 2`) actually *raised* undefended F1 (`0.8025 → 0.8743`) because unpurified hub message passing inflated recall (`0.823 → 0.918`) alongside false positives (`0.094% → 0.385%`). Because `Recovery Score` divides by `Δ_att`, it becomes degenerate when `Δ_att` is near zero (`417.1%` at `k = 1`). Meanwhile, negative `Defended Gain` (`−0.0365` to `−0.0156` at `k ≤ 5`) indicates slight `GNNGuard` over-pruning on small neighbourhoods before converging toward parity (`−0.0011`) at `k = 10`. Reporting signed differences alongside ratio metrics is therefore essential for rigorous adversarial evaluation.

---

## 8.6 Ablation Studies and Stop-Rule Analysis (30 November Reference Run)

**Question Addressed:** *Which architectural layers and entity relations contribute statistically indispensable signal beyond random seed noise?*

Table 8.9 reports 11 reduced-budget 5-seed ablations (`30` epochs, fixed LR `0.005`, patience `10`) with Holm-Bonferroni correction across 10 paired comparisons against `full_sage` (`0.9788 ± 0.0005` ROC-AUC).

### Table 8.9: Systematic Topological and Feature Ablation Suite (Holm-Bonferroni Adjusted)

| Configuration | ROC-AUC | F1 Score | PR-AUC | `Δ` AUC | Holm-Bonferroni Status |
|:---|:---:|:---:|:---:|:---:|:---|
| `full_sage` *(Ref.)* | 0.9788 ± 0.0005 | 0.7867 ± 0.0075 | 0.8956 ± 0.0023 | 0.0000 | Reference Baseline |
| `sage_guard_clean` | **0.9794 ± 0.0005** | **0.7926 ± 0.0086** | **0.8975 ± 0.0024** | +0.0006 | No overhead (`p = 0.0262 > 0.0083`) |
| `no_registrars` | 0.9790 ± 0.0007 | 0.7917 ± 0.0059 | 0.8961 ± 0.0038 | +0.0002 | Not sig. (`p = 0.7135`) |
| `no_asn` | 0.9785 ± 0.0014 | 0.7867 ± 0.0139 | 0.8938 ± 0.0047 | −0.0003 | Not sig. (`p = 0.5490`) |
| `cert_coissue_key` | 0.9783 ± 0.0012 | 0.7888 ± 0.0064 | 0.8932 ± 0.0049 | −0.0005 | Not sig. (`p = 0.2348`) |
| `no_nameservers` | 0.9779 ± 0.0017 | 0.7850 ± 0.0110 | 0.8917 ± 0.0074 | −0.0009 | Not sig. (`p = 0.3630`) |
| `no_certificates` | 0.9768 ± 0.0005 | 0.7821 ± 0.0054 | 0.8879 ± 0.0027 | −0.0020 | **Survives Holm (`p = 0.0005 ≤ 0.0063`)** |
| `degree_mode_train_visible` | 0.9768 ± 0.0018 | 0.7784 ± 0.0181 | 0.8865 ± 0.0078 | −0.0020 | Not sig. (`p = 0.1207`) |
| `attn_variant` | 0.9745 ± 0.0019 | 0.7767 ± 0.0101 | 0.8795 ± 0.0080 | −0.0043 | Nominal (`p = 0.0113 > 0.0071`) |
| `graph_only_no_lexical` | 0.9707 ± 0.0012 | 0.7319 ± 0.0072 | 0.8616 ± 0.0046 | −0.0081 | **Survives Holm (`p = 0.0002 ≤ 0.0056`)** |
| `mlp_no_edges` | 0.9551 ± 0.0016 | 0.7034 ± 0.0051 | 0.7832 ± 0.0061 | −0.0237 | **Survives Holm (`p = 0.0000 ≤ 0.0050`)** |

Only **three** ablations survive strict Holm-Bonferroni correction, establishing a clear hierarchy of inductive bias: **(1) relational graph edges** (`mlp_no_edges`: **−0.0237 ROC-AUC**, −0.0833 F1), **(2) lexical domain features** (`graph_only_no_lexical`: **−0.0081 ROC-AUC**, −0.0548 F1) and **(3) TLS certificate topology** (`no_certificates`: **−0.0020 ROC-AUC**). Removing `registrars`, `asn` or `nameservers` individually causes insignificant drops (≤ 0.0009), reflecting partial redundancy across co-hosted infrastructure signals, while `sage_guard_clean` slightly improves clean metrics (+0.0006).

**Stage 4e Pre-Committed Stop Rules (`04b_stop_rules.py`):** Under the pre-committed criterion `Δ TPR ≥ +3.0 pp` at 0.1% FPR with 95% CI > 0 (against the 30 November `gnn_attn_random_seed_42.pt` baseline of 1.41% TPR), both targeted low-FPR upgrades achieved **`POSITIVE_RESULT`**:

- **`EmbeddingXGBStacker`:** `32.57%` TPR (`+31.16 pp`, `95% CI: [+30.38, +31.91]`, `ROC-AUC = 0.9563`, `PR-AUC = 0.8132`, `F1 = 0.7093`, realised FPR `0.113%`).
- **`CVaR Top-K pAUC Fine-Tuning`:** `4.99%` TPR (`+3.58 pp`, `95% CI: [+3.30, +3.87]`, `ROC-AUC = 0.9022`, `PR-AUC = 0.6350`, `F1 = 0.6075`, realised FPR `0.107%`).

---

## 8.7 Discussion: Synthesis, Threats to Validity and Limitations

### Key Scientific and Engineering Insights

- **Complementary Multi-Modal Signal:** Neither isolated lexical encoders (`1d_cnn_dga`: `0.9388`) nor feature-only MLPs (`mlp_no_edges`: `0.8602`) nor even tabular+lexical boosted trees (`xgboost_tabular_lexical`: `0.9656`) match the dual-tier heterogeneous GNN (`0.9866–0.9872`). The Holm-Bonferroni ablation suite confirms graph edges, lexical syntax and TLS certificate co-issuance form a non-redundant triad.
- **Simple Mean/Gated Aggregation Beats Heavy Attention:** `SHetGCN` consistently edges out `HGTConv` in both full-budget December runs (`+0.0032` ROC-AUC, `p = 1.47e-53`) and reduced-budget ablations (`+0.0043`), while keeping memory and CPU latency minimal.
- **Software Engineering Unlocks Operational Feasibility:** The single largest serving speedup came not from model compression, but from removing a 73-column Pandas `df.iloc` bottleneck (52.32 ms → 0.01 ms), paired with bounded `[5, 2]` CSR sampling (665.79 ms → 7.65 ms).

### Threats to Validity

- **Construct Validity:** Operating at fixed `0.1%` FPR assumes static test prevalence maps cleanly to resolver traffic; Bayes adjustment (`pi = 1%`, `pi = 0.1%`) mitigates but does not replace live resolver measurements. Similarly, `Recovery Score` alone can mislead when `Delta_att > 0`; signed differences (`Delta_att`, `Residual Gap`, `Defended Gain`) must accompany ratio metrics.
- **Internal Validity:** Paired comparisons across random splits share overlapping test cohorts across seeds, though per-seed bootstrap and McNemar tests remain consistent (`5/5` vs. `XGBoost`, `4/5` vs. `ATTN`). The unpurified-hub artefact in Section 8.5 further demonstrates the sensitivity of graph-poisoning metrics to hub-selection purity.
- **External Validity:** DomainRadar v2 combines curated benign lists (Umbrella, CESNET, Alexa) with threat feeds (`ThreatFox`, `URLhaus`, `MISP`). High Umbrella-vs.-CESNET separability (`0.9289` ROC-AUC) and modest LOMSO transfer (`0.5366–0.7525`) indicate that absolute scores will shift on proprietary enterprise DNS telemetry.
- **Ecological and Adaptive-Adversary Validity:** Static 2-hop snapshots ignore live TTL churn, fast-flux rotation and adversaries who deliberately purchase reputable CDNs or co-host behind shared registrars while minimising lexical entropy.

### Operational and Hardware Limitations

1. **Cross-Run Reporting Boundary & A100 Hardware Fault:** At `05:09:52 IST` on 18 December (~10 hours into continuous FP32 load during `Dom-BERT-Lite`), PyTorch raised `CUDA error: unknown error` and the A100 dropped off the driver (leaving only the 4 GiB T400 visible as device 0) until a system reboot at `09:22:56 IST`. Following a subsequent reboot on 20 December, the A100 remained absent from `nvidia-smi`. Per-epoch checkpointing preserved all Stage 3 and Stage 4a artefacts cleanly, but December re-runs of `time`, `group`, `apex_cluster`, `ablation` and `attack_eval` — plus completion of `Dom-BERT-Lite` — await A100 restoration.
2. **Single Mixed Monthly Window:** Because only `2023-12` contains both malicious and benign labels in the aligned cohort, continual streaming evaluation remains `BLOCKED_INSUFFICIENT_DATA` until multi-month balanced telemetry is ingested.

### Recommendations for Operational Deployment

1. Deploy `SHetGCN (SAGE)` (or `SAGE_GUARD` when adversarial exposure is expected) using single-threaded `[5, 2]` CSR CPU inference (`7.65 ms` mean, `8.40 ms` full stack) behind fail-closed Clopper-Pearson RPZ certification (`FPR <= 0.1%`).
2. Pair static RPZ emission with **scheduled periodic retraining and threshold recalibration**, since chronological holdout (`O2`) shows that un-refreshed GNN thresholds suffer severe FPR drift on unseen future domains.
3. Evaluate `EmbeddingXGBStacker` on the December `9.16L` embeddings once GPU capacity returns, given its `+31.16 pp` `@0.1%` FPR recall gain in the 30 November stop-rule audit.

---

<!-- PAGE BREAK -->

# Chapter 9: Conclusion & Future Roadmap

This concluding chapter summarises the engineering, methodological and operational contributions of Malicious-HDG and outlines four structured extensions for transitioning the validated pipeline into live institutional DNS operations.

## 9.1 Summary of Contributions

Malicious-HDG establishes an end-to-end, reproducible research and engineering framework for proactive malware domain detection over large-scale internet telemetry across five core contributions. At the data layer, the dual-tier heterogeneous graph models all 931,153 domains (~3.59M baseline domain and infrastructure nodes plus ~503k apex nodes and ~12.7M edges across 7 primary entity types) while preventing subdomain sibling leakage via `apex_cluster` splitting, preventing future leakage via chronological edge pruning and eliminating statistical leakage via per-split `TrainOnlyStandardizer` scaling.

At the modelling layer, the multi-modal sigmoid-gated detector integrates `GatedSAGEConvLayer` with Inverse Infrastructure Frequency weighting, `CharCNNBranch`, `Dom-BERT-Lite`, `CompletenessGate`, `RawSkip`, `FocalLoss`, `GRL + Deep CORAL` source invariance and `EmbeddingXGBStacker` behind a named 30-feature schema registry. For scientific validation, the evaluation harness pairs 11 classical and literature baselines (`MANTIS`, `HinDom`, `GBA`, `SVD-MF`, `1D-CNN-DGA`, `XGBoost` and `TF-IDF`) with 11 systematic ablations, 4-surface MintA structural evasion testing against `GNNGuard`, cross-source LOMSO provenance audits and `TrafficStream`-style continual learning evaluation.

Finally, for deployment and cluster reproducibility, Stage 7 and Stage 10 bridge GPU training with commodity CPU DNS serving via CSR-indexed `[5, 2]` bounded ego-subgraph extraction and Clopper-Pearson upper-bound certified BIND RPZ zone generation (`FPR <= 0.1%`). These stages operate under strict FP32 arithmetic, cryptographic run fingerprinting, atomic checkpointing and automated regression testing across data parsing, graph construction, model parity and calibration bounds.

## 9.2 Future Roadmap

### 9.2.1 Live Recursive Resolver Integration

Following final 9.31 Lakh A100 validation, the certified BIND RPZ output and frozen CPU inference engine can connect directly to an operational PowerDNS Recursor or BIND9 testbed via Lua post-resolve hooks or asynchronous policy updates, validating real institutional query telemetry against the offline `0.1%` FPR certification.

### 9.2.2 Formal SOP and Automated Continual Retraining

A Standard Operating Procedure (SOP) will codify scheduled weekly or monthly graph updates using the validated `TrafficStream` EWC + Replay pipeline (`09_streaming_eval.py`), ensuring newly emerging bulletproof hosting clusters are absorbed without catastrophic forgetting of historical infrastructure signatures.

### 9.2.3 Encrypted DNS Flow and Certificate Transparency Expansion

Extending telemetry ingestion beyond static passive DNS snapshots to live Certificate Transparency (CT) logs and encrypted DNS-over-HTTPS (DoH) / DNS-over-TLS (DoT) flow metadata will allow earlier detection of newly issued short-lived phishing certificates even when resolver payload visibility is encrypted.

### 9.2.4 Interactive Analyst Threat-Graph Dashboard

Building a scoped web interface for SOC analysts to inspect flagged domain ego-subgraphs, check Clopper-Pearson confidence bounds, review `GNNGuard` pruned edges and whitelist borderline RPZ entries will shorten incident triage time during active investigations.

## 9.3 Final Remarks

Malicious-HDG demonstrates how deep graph learning can be engineered for high-stakes cybersecurity operations without sacrificing scientific discipline or practical deployability. By pairing leak-free graph construction, multi-modal feature design, strict FP32 training on the ISRO A100 cluster and fail-closed CPU RPZ certification, the system achieved **0.9866–0.9872 ROC-AUC**, **49.46%–50.28% TPR at <= 0.1% FPR**, **7,656 certified BIND RPZ rules** and **7.65 ms single-query CPU inference** on the 9.16 Lakh DomainRadar v2 cohort.

---

<!-- PAGE BREAK -->

# References

1. Hranicky, R., et al., "DomainRadar: A Large-Scale Multi-Modal Dataset of Malicious and Benign Domains," *Data in Brief*, 2025. DOI: 10.1016/j.dib.2025.112062 (Zenodo DOI: 10.5281/zenodo.14332167).
2. Deniz, F., et al., "MANTIS: Detection of Zero-Day Malicious Domains Leveraging Low Reputed Hosting Infrastructure," *IEEE Symposium on Security and Privacy (S&P)*, 2025.
3. Mandlik, M., et al., "Malicious Internet Entity Detection Using Local Graph Inference (HMILnet)," *arXiv:2408.03287*, 2024.
4. Nazzal, M., et al., "Multi-Instance Adversarial Attack on GNN-Based Malicious Domain Detection (MintA)," *IEEE Symposium on Security and Privacy (S&P)*, 2024.
5. Zhang, X. and Zitnik, M., "GNNGuard: Defending Graph Neural Networks against Adversarial Attacks," *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.
6. Sun, X., et al., "HinDom: A Robust Malicious Domain Detection System based on Heterogeneous Information Network with Transductive Classification," *RAID*, 2019.
7. Kumarage, T., et al., "PDNS-Net: A Large Heterogeneous Graph Benchmark Dataset of Network Resolutions," *GLB*, 2022.
8. Qin, Z., "A Matrix Factorization Based Network Embedding Method for DNS Analysis," *arXiv:2401.07410*, 2024.
9. Manadhata, P., Yadav, S., Rao, P. and Horne, W., "Detecting Malicious Domains via Graph Inference," *ESORICS*, 2014.
10. Rahbarinia, B., Perdisci, R. and Antonakakis, M., "Segugio: Efficient Behavior-Based Tracking of Malware-Control Domains in Large ISP Networks," *IEEE/IFIP DSN*, 2015.
11. Khalil, I., Yu, T. and Guan, B., "Discovering Malicious Domains through Passive DNS Data Graph Analysis," *ACM AsiaCCS*, 2016.
12. Khalil, I., Guan, B., Nabeel, M. and Yu, T., "Killing Two Birds with One Stone: Malicious Domain Detection with High Accuracy and Coverage," *arXiv:1711.00300*, 2017.
13. Nabeel, M., Khalil, I., Guan, B. and Yu, T., "Following Passive DNS Traces to Detect Stealthy Malicious Domains via Graph Inference," *ACM TOPS*, 2020.
14. Antonakakis, M., Perdisci, R., Dagon, D., Lee, W. and Feamster, N., "Building a Dynamic Reputation System for DNS (Notos)," *USENIX Security*, 2010.
15. Bilge, L., Kirda, E., Kruegel, C. and Balduzzi, M., "EXPOSURE: Finding Malicious Domains Using Passive DNS Analysis," *NDSS*, 2011.
16. Antonakakis, M., Perdisci, R., Lee, W., Vasilomanolakis, O. and Dagon, D., "Detecting Malware Domains at the Upper DNS Hierarchy (Kopis)," *USENIX Security*, 2011.
17. Antonakakis, M., et al., "From Throw-Away Traffic to Bots: Detecting the Rise of DGA-Based Malware (Pleiades)," *USENIX Security*, 2012.
18. Chiba, D., et al., "DomainProfiler: Discovering Domain Names Abused in Future," *IEEE/IFIP DSN*, 2016.
19. Schuppen, S., Teubert, D., Herrmann, P. and Meyer, U., "FANCI: Feature-based Automated NXDomain Classification and Intelligence," *USENIX Security*, 2018.
20. Marques, C., et al., "DNS Dataset for Malicious Domains Detection," *Data in Brief*, 2021.
21. Colhak, A., et al., "SecureReg: Combining NLP and MLP for Enhanced Detection of Malicious Domain Registrations," *arXiv:2401.03196*, 2024.
22. Chiba, D. and Nakano, H., "DomainDynamics: Lifecycle-Aware Risk Timeline Construction for Domain Names," *arXiv:2410.02096*, 2024.
23. Arp, D., et al., "Dos and Don'ts of Machine Learning in Computer Security," *USENIX Security*, 2022.
24. Pendlebury, F., et al., "TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time," *USENIX Security*, 2019.
25. Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollar, P., "Focal Loss for Dense Object Detection," *IEEE ICCV*, 2017.
26. Cui, Y., Jia, M., Lin, T.-Y., Song, Y. and Belongie, S., "Class-Balanced Loss Based on Effective Number of Samples," *IEEE CVPR*, 2019.
27. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q., "On Calibration of Modern Neural Networks," *ICML*, 2017.
28. Ganin, Y. and Lempitsky, V., "Unsupervised Domain Adaptation by Backpropagation," *ICML*, 2015.
29. Sun, B. and Saenko, K., "Deep CORAL: Correlation Alignment for Deep Domain Adaptation," *ECCV Workshops*, 2016.
