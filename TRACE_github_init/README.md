# TRACE: A Paired Estimand for Static-to-Loop Context Effects in Tool-Using Code Agents

Official repository for the **AAAI 2027** paper:

> **TRACE: A Paired Estimand for Static-to-Loop Context Effects in Tool-Using Code Agents**  
> Songlin Du  
> Shenzhen International Graduate School, Tsinghua University (`dsl24@mails.tsinghua.edu.cn`)

## Contents

- **[`Supplement.pdf`](./Supplement.pdf)** — Supplementary material (Secs. 1–11).
- **[`trace_estimands.py`](./trace_estimands.py)** — Reference Python implementation of the core TRACE paired estimands ($\widehat\tau_{\mathrm{ss}}$, $\widehat\tau_{\mathrm{loop}}$, and $G$), four-term marginal composition-shift decomposition ($\Sigma D$), value-blind SHA-256 primary-set selection, and exact dynamic-programming paired sign-flip test with Holm step-down adjustment (Python 3.9+ standard library only; run `python3 trace_estimands.py` for a self-check).

## Full Code and Evaluation Artifacts — Coming Soon

The complete camera-ready reproducibility package (frozen question & pairing manifests, multi-judge evaluation tables, and offline audit/replay scripts) is **coming soon** and will be released in this repository.

## Citation

```bibtex
@inproceedings{du2027trace,
  title     = {{TRACE}: A Paired Estimand for Static-to-Loop Context Effects in Tool-Using Code Agents},
  author    = {Du, Songlin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
