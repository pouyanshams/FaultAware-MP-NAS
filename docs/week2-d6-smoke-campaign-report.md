# Week 2 D6 · M2 fault-injection smoke campaign

**December 11, 2026, Tehran time. Campaign blocked. Zero of 60 faulted trials started.**

D4's frozen six-mode implementation and CPU tests remain verified. The shared production QAT runner is diagnostic-only, so no M2 Q1 production cohort exists. The real M2 preliminary parity attempt stopped before reading audio, and the corrected CPU notebook save was rejected by automatic approval review. The median validation Q1 checkpoint, its D2 full-validation agreement, and its final real-input D3 parity are therefore pending. The smoke campaign requires those artifacts.

| Frozen measurement | Scope | Recorded |
| --- | --- | --- |
| Clean integer baseline | All 4,445 M2 validation examples | No baseline run |
| FM2 | All eligible activations. BER 10⁻⁵, 10⁻⁴, 10⁻³. Ten trials per BER | 0/30 |
| FM3 | All eligible parameters with one persistent mask per trial. Same BER values and trial counts | 0/30 |

There are no new accuracy or per-class metrics, mask receipts, affected-bit counts, restoration records, quality differences, or measured throughput from an M2 smoke trial. The synthetic D4 fixture results remain unit-test evidence. A Week 3 GPU-hours projection from measured M2 injected throughput remains pending. No held-out inference, full sensitivity campaign, or GPU allocation occurred.

[Readiness audit and exact blockers](week2-d5-technical-report.md)
