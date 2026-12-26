# Streaming Domain Prototype Evaluation

> [!WARNING]
> **Status: BLOCKED_INSUFFICIENT_DATA**
> Need at least 2 valid months with both classes for continual learning, but found 1.

### Monthly Class Distribution in Dataset
| Month | Total Records | Malware Count | Benign Count | Status |
|:---:|:---:|:---:|:---:|:---:|
| `2022-12` | 49,414 | 0 | 49,414 | Single-Class Only |
| `2023-02` | 319,542 | 0 | 319,542 | Single-Class Only |
| `2023-07` | 37,829 | 37,829 | 0 | Single-Class Only |
| `2023-11` | 25,998 | 25,998 | 0 | Single-Class Only |
| `2023-12` | 453,032 | 6,471 | 446,561 | Eligible (Mixed) |
| `2024-01` | 132 | 132 | 0 | Single-Class Only |
| `2024-02` | 2,447 | 2,447 | 0 | Single-Class Only |
| `2024-03` | 27,932 | 27,932 | 0 | Single-Class Only |

> [!NOTE]
> Multi-month continual learning evaluation requires multiple transitions between consecutive months containing both classes.
> To evaluate temporal robustness on datasets with a single overlapping month, refer to the Single Chronological Holdout results in `gnn_evaluation_time.json`.
