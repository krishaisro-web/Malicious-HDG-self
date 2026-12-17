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

Engineering choices across three architectural phases are documented alongside root-cause fixes for GPU memory bottlenecks, index-alignment bugs, subdomain sibling leakage, natural class skew and collection-source shift. Experimental results and final benchmark tables are reserved in Chapter 8 pending completion of the full 9.31 Lakh A100 production run.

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
- **8 Results and Discussion** *(Reserved Blank Pages for Pending Final Output)*
  - 8.1 Baseline and Multi-Seed GNN Outcomes
  - 8.2 Generalisation Across Split Regimes
  - 8.3 Ablation and Stop-Rule Findings
  - 8.4 Adversarial Robustness and Provenance Outcomes
  - 8.5 CPU Latency and Certified RPZ Outcomes
  - 8.6 Key Design Decisions and Challenges Evaluated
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

> **Status: Reserved for Pending Final Results**  
> Experimental execution on the full 9.31 Lakh DomainRadar v2 cohort on the ISRO NVIDIA A100-80GB cluster is pending completion. All quantitative output tables, charts and empirical discussions are intentionally left blank in this draft and will be populated directly from `results/real_gpu/` outputs (`REPORT.md`, `tables/`, `runs/`, `profile/` and `rpz/`) once the run finishes.

## 8.1 Baseline and Multi-Seed GNN Outcomes

*[Blank space reserved for 5-seed baseline comparisons (`03_run_baselines.py`), multi-seed `SHetGCN`, `Dom-BERT-Lite`, `HGTConv` and `GNNGuard` test tables (`04_train_gnn.py`), ROC-AUC, F1, TPR at 0.1% FPR, Bayes prevalence-adjusted precision at 1% and 0.1% prevalence and paired McNemar / bootstrap significance results (`O1`, `O3`).]*

---

<!-- PAGE BREAK -->

## 8.2 Generalisation Across Split Regimes

*[Blank space reserved for cross-split comparison tables covering `random`, `time` (`t_reg` RDAP birth-cohort and `sourced_on`), `group` bipartite holdout and `apex_cluster` leak-free splits (`O2`).]*

## 8.3 Ablation and Stop-Rule Findings

*[Blank space reserved for the 11-configuration topological and feature ablation matrix (`05_ablation.py`) and Stage 4e `EmbeddingXGBStacker` plus CVaR Top-K pAUC stop-rule evaluation (`04b_stop_rules.py`).]*

## 8.4 Adversarial Robustness and Provenance Outcomes

*[Blank space reserved for 4-surface MintA evasion vs. `GNNGuard` recovery tables (`06_attack_eval.py`, `O5`), Umbrella-vs-CESNET source divergence and LOMSO transfer audits (`08_provenance_checks.py`) and `TrafficStream` EWC + Replay streaming trajectories (`09_streaming_eval.py`).]*

## 8.5 CPU Latency and Certified RPZ Outcomes

*[Blank space reserved for CPU-only `[5, 2]` ego-subgraph and full-stack latency distributions (`07_latency_eval.py`, `O4`: mean, median, P95 and P99 across batch sizes 1 and 32) and Clopper-Pearson certified BIND RPZ emission statistics (`10_emit_rpz.py`, `O1`).]*

## 8.6 Key Design Decisions and Challenges Evaluated

*[Blank space reserved for post-run synthesis of final design trade-offs, hardware telemetry from `env_manifest.json` and `preflight_verification.json` and runtime observations from the 9.31 Lakh A100 execution.]*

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

Malicious-HDG demonstrates how deep graph learning can be engineered for high-stakes cybersecurity operations without sacrificing scientific discipline or practical deployability. By pairing leak-free graph construction, multi-modal feature design, strict FP32 training on the ISRO A100 cluster and fail-closed CPU RPZ certification, the platform provides a reproducible foundation ready to incorporate final 9.31 Lakh experimental benchmarks upon completion.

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
