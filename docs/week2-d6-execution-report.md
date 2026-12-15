# Week 2 D6 M2 fault-injection smoke campaign

The campaign is pending the completed five-seed M2 Q1 cohort, D2 full-validation agreement for its validation-median checkpoint, and final bit-exact D3 parity for that exact checkpoint. The version-9 preliminary M2 parity evidence covers its earlier diagnostic state and remains verified. [Preliminary M2 real-data parity](week2-d3-m2-real-parity.md)

The CPU runner verifies the D4 source receipt and the selected Q1 checkpoint, then uses all 4,445 validation examples. The frozen workload is a clean baseline, followed by ten trials at each of 10⁻⁵, 10⁻⁴ and 10⁻³ for FM2 and FM3. The runner records realized BER, per-class metrics, runtime, parameter restoration, and arithmetic execution errors. A trial with incomplete predictions retains its fault and execution evidence without reporting an accuracy for the full split. [D6 runner](../scripts/m2_fault_smoke.py)

The private M2 training notebook is queued. A bounded monitor is active to verify its artifacts and launch the private CPU parity job once all five Q1 backups are available. The CPU notebook enforces the D2 and D3 conditions before any D6 measurements. No clean baseline or faulted trials have started. Measured quality-versus-BER results, injection throughput and the Week 3 resource projection depend on those runs.
