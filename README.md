# When Does Smart Partitioning Pay Off? Mapping Spiking Neural Networks onto Neuromorphic Cores

Neuromorphic chips are built from many small cores. When a neuron on one core sends a spike to another core, the message costs energy and time. So two choices matter:

- **Partitioning:** which neurons share a core
- **Placement:** where each core sits on the chip

This study measures how much each choice contributes, using spiking neural networks (SNNs) trained on two EEG tasks: **seizure detection** and **motor imagery**.

> **Everything here is simulated.** Energy and latency come from a cost model with Loihi-based constants, not from a physical chip. This is a hardware-mapping study, not a clinical seizure detector.

[Interactive demo](https://rishav-singh15.github.io/snn-mapping-explorer/) | [Demo source](https://github.com/rishav-singh15/snn-mapping-explorer) | [Paper draft (PDF)](research%20draft/snn-new.pdf)

## Main findings

1. **The full pipeline beat the naive one in every model tested:** 138 of 138 patient-specific seizure models (15 to 79 % lower cost), 6 of 6 pooled seizure models and 9 of 9 motor imagery models (27 to 61 %).
2. **On seizure networks, most of the gain comes from placement.** Partitioning adds a consistent gain only on large pruned networks (median +9.3 %, positive in 23 of 23 patients).
3. **On motor imagery networks, partitioning adds 15 to 31 %, but a much simpler rule does almost as well.** Keeping each layer on as few cores as possible, without using the hypergraph at all, recovers 95 to 100 % of that gain on the dense networks.
4. **Hypergraph partitioning is most useful on large, 90 % pruned networks.** Elsewhere it did not reliably beat the simple rule, even on 50 % sparse networks.
5. **The gain depends on what traffic is counted.** In motor imagery, some assumptions about how input reaches the chip remove the gain or reverse it.

"Cost" means the **energy-latency product (ELP)**. Lower is better.

**In practice:** optimise placement first, keep layers on as few cores as possible, and try hypergraph partitioning when the network is large and very sparse.

## How it works

<p align="center">
  <img src="images/1.png" width="850"><br>
  <em>From EEG to estimated cost: encode, train, measure firing rates, build the hypergraph, partition, place, score.</em>
</p>

A neuron sends the same spike to all its targets. If five targets share a core, the chip needs one message, not five. A **hypergraph** captures this with one hyperedge per sending neuron, weighted by its measured firing rate.

<p align="center">
  <img src="images/2.png" width="650"><br>
  <em>A plain graph counts every connection. A hypergraph counts one message per sending neuron and target core.</em>
</p>

Four pipelines separate the two effects:

| Pipeline | Partitioning | Placement |
|---|---|---|
| **A** | naive (layer order) | row by row |
| **B** | naive (layer order) | Hilbert curve + swap refinement |
| **C** | hypergraph overlap | row by row |
| **D** | hypergraph overlap | Hilbert curve + swap refinement |

- **D vs A** = the full pipeline
- **B vs A** = placement alone
- **D vs B** = what partitioning adds when placement effort is equal

A message travelling `d` hops costs `d(E_R + E_T) + E_R` energy and `d(L_R + L_T) + L_R` time, with E_R = 1.7 pJ, E_T = 3.5 pJ, L_R = 2.1 ns and L_T = 5.3 ns. Cores hold at most 32 neurons. B and D are averaged over 5 placement seeds with 1500 swaps each.

## Case study 1: seizure detection

**Data:** CHB-MIT scalp EEG, 23 patients, 4 channels, 8-second windows, split by recording.
**Models:** three sizes, each dense and 90 % pruned, for every patient plus one pooled set: **144 models**.

| Size | Layers | Cores |
|---|---|---|
| S | 64-8-1 | 3 |
| M | 64-64-16-1 | 5 |
| L | 64-128-128-64-32-1 | 14 |

Median gain over 23 patients, in percent (positive is better):

| Group | Full pipeline (D vs A) | Placement (B vs A) | Partitioning (D vs B) | Partitioning gain above 0 | Passes screen |
|---|---|---|---|---|---|
| S dense | +47.1 | +47.7 | -1.1 | 5/23 | 5/23 |
| S pruned | +48.9 | +51.5 | 0.0 | 1/23 | 1/23 |
| M dense | +70.2 | +75.9 | -22.9 | 1/23 | 1/23 |
| M pruned | +66.5 | +65.9 | -2.6 | 11/23 | 10/23 |
| L dense | +21.5 | +19.9 | -0.3 | 11/23 | 2/23 |
| **L pruned** | +24.9 | +17.2 | **+9.3** | **23/23** | **14/23** |

The screen asks whether D beats B by more than the sum of their standard deviations over 5 seeds. It is a rough check, not a significance test.

<p align="center">
  <img src="images/V1_decomposition.png" width="900"><br>
  <em>Gains for 23 patients: (a) full pipeline, (b) placement alone, (c) partitioning on top of placement. Star = chb01, diamond = pooled model.</em>
</p>

<p align="center">
  <img src="images/V2_heatmap.png" width="900"><br>
  <em>What partitioning adds for each model. The large pruned row is positive for every patient.</em>
</p>

**Pruning is not a free gain.** Pruned models were not fine-tuned. Of 69, 40 lost more than 0.05 AUC, and they fire at about 35 to 63 % of the dense rate. Part of their lower cost comes from lower activity.

**How good are the detectors?** Good enough to study mapping, not good enough for use. Mean test AUC for the dense S, M and L models is 0.855, 0.940 and 0.942, over the 19 patients with at least 5 seizure windows in their test file. 64 of 138 patient models reach 0.95 AUC on both validation and test. The pooled large model catches 85 % of seizure windows but raises about 27 false-alarm windows per hour. Mapping does not change accuracy.

## Case study 2: motor imagery

**Data:** BNCI2014_001, 9 subjects, 22 channels, 4 classes.
**Models:** three sizes, each dense, sparse from the start ("pre"), or pruned and fine-tuned ("post"). Sparse models remove 50 % of the inputs to each hidden layer.

| Model | Cores | Best validation accuracy | Full pipeline (D vs A) | Placement (B vs A) | Partitioning (D vs B) |
|---|---|---|---|---|---|
| S dense | 4 | 58.6 % | +29.9 | 0.0 | +29.9 |
| S pre | 4 | 58.3 % | +27.5 | 0.0 | +27.5 |
| S post | 4 | 58.2 % | +30.9 | 0.0 | +30.9 |
| M dense | 9 | 62.9 % | +44.2 | +32.7 | +17.1 |
| M pre | 9 | 61.6 % | +46.3 | +34.7 | +17.6 |
| M post | 9 | 63.7 % | +45.9 | +34.0 | +18.0 |
| L dense | 20 | 63.7 % | +60.6 | +53.7 | +14.8 |
| L pre | 20 | 64.2 % | +58.4 | +50.2 | +16.5 |
| L post | 20 | 63.6 % | +59.7 | +52.8 | +14.8 |

Chance is 25 %. Accuracy is optimistic: it uses one random 80/20 split that mixes subjects and sessions, with no separate test set.

## Why the two tasks disagreed

Partitioning seemed useless on dense seizure networks but useful on dense motor imagery networks. Notebook 12 tests one explanation: **how layer sizes line up with the cores**.

With 32 neurons per core, most seizure layers (64, 128, 64, 32) fill whole cores. Motor imagery layers start with 44, 88 or 176 units, so filling cores in order cuts later layers in the wrong places. They spread over extra cores, and every sender must message those cores too.

The test adds pipeline **E**, a layer-aware cut that uses only layer sizes, with the same placement search as B and D. The pass and fail rules were written before the run.

<p align="center">
  <img src="images/core_size_layer_aware.png" width="750"><br>
  <em>Gain over the naive cut at 32 neurons per core. On motor imagery, the simple cut (orange) nearly matches hypergraph partitioning (blue).</em>
</p>

| Test | Result |
|---|---|
| 1. Does the simple cut recover the partitioning gain on dense motor imagery networks? | **Supported:** 100 % (S), 95 % (M) and 99 % (L) |
| 2. Over nine core sizes (16 to 64), does partitioning do better on dense networks when the naive cut creates extra cores? | **Supported:** median +15.9 % vs -1.9 % (motor imagery) and -5.0 % vs -13.2 % (seizure) |

Test 2 shows a pattern, not a proof, because core size also changes the number of cores. For seizure, partitioning was still worse than the naive cut at the median, only less so.

The third comparison asks whether hypergraph partitioning (D) beats the simple cut (E), over all nine core sizes:

| Networks | Cases | Hypergraph better | Unclear | Simple cut better | Median gain, D vs E |
|---|---|---|---|---|---|
| Motor imagery, dense | 27 | 4 | 18 | 5 | 0.0 % |
| Motor imagery, 50 % sparse | 54 | 16 | 22 | 16 | +0.7 % |
| Seizure, dense | 27 | 6 | 7 | 14 | -9.0 % |
| Seizure, 90 % sparse | 18 | 7 | 5 | 6 | +2.8 % |

The cases are the same networks at different core sizes, so they are not independent.

**The large pruned result still stands.** For the seizure layer sizes at 32 neurons per core, the simple cut and the naive cut are the same. So the +9.3 % median gain over 23 patients is also a gain over the simple cut.

## Do the gains survive more realistic checks?

### Seizure models (patient chb01 only)

- **8-bit weights:** AUC stayed at 1.000 for all five models tested. That split has only 6 validation and 11 test seizure windows, so it is an easy test.
- **Core memory:** both sparse models tested fit the limits chosen here (128 axons and 512 synapses per core). The medium and large dense models exceed the synapse limit by 4 to 8 times.
- **Spike replay:** replaying real spikes through a simulated mesh gave gains of 13 to 82 %. Each time step is handled separately, so this is a trace-driven check and not a cycle-accurate one. It covers one normal and one seizure window.
- **Verilog counter:** a small Verilog module reproduced the packet, hop and energy totals for 256 steps. It uses the same formula as the Python code, with no router buffers or contention, so it checks the arithmetic and not a router design.

### Motor imagery models

- **Trace replay (32 windows):** agreed with the cost-model gains for all 9 models.
- **Cycle-level simulation** with finite buffers and backpressure: gains of 32 to 60 %.
- **8-bit weights:** accuracy changed by -0.4 points on average, but only 1 of 9 models passed the strict agreement check set beforehand.
- **Core memory:** every model exceeds the axon or synapse limits on some cores. These are cost estimates, not mappings that would fit.
- **Input traffic:** the most important check. It adds the messages that bring input to the chip and those needed for layer normalisation:

| How input reaches the chip | Change in cost with the full pipeline (positive is better) |
|---|---|
| Not counted | +32 to +60 % |
| Packed, one packet per core | +20 to +58 % |
| One packet per unit, four corner ports | +12 to +36 % |
| One packet per unit, best single port | -23 to +9 % |
| One packet per unit, fixed corner port | -70 to -4 % |

The mapper does not optimise for this traffic. Input delivery was not modelled for the seizure networks, so the same risk applies there.

## Limitations

- All energy and latency values are modelled, using small 32-neuron cores chosen for this study.
- There is one naive baseline and no plain-graph baseline. Other mapping tools, such as SpiNeMap, SNEAP and EdgeMap, were not run. The claim is "this pipeline beats a naive one", not "it beats the state of the art".
- The partitioner is a simple greedy version of the published overlap method. Axon and synapse limits are checked afterwards, not enforced.
- Placement only swaps occupied cells. For some core counts, switching to the Hilbert curve also changes the layout shape.
- Each model was trained with one seed. Many patients have few seizure windows, so their AUC is noisy.
- The two case studies differ in network design, sparsity and training, so they are not a controlled comparison.
- The core-size experiment uses seizure models from one patient (chb01) only, and the layer-aware cut has not been tested with the hardware checks.
- The paper draft covers the seizure study only, and its wording on the replay and Verilog checks is stronger than the wording here. Where they differ, this README is the current version.

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_seizure_data_exploration` | Load a recording and look at the channels, seizure and spike encoding |
| 02 | `02_seizure_spike_encoding` | Build the 16-level spike encoder and the 8-second windows |
| 03 | `03_seizure_snn_architecture` | Build and check the 64-8-1 network |
| 04 | `04_seizure_training_check` | Check the training loop on one split |
| 05 | `05_seizure_chb01_mapping` | Patient chb01: six models, hypergraphs and the A/B/C/D comparison |
| 06 | `06_seizure_chb01_hardware_checks` | 8-bit weights, core memory, spike replay and Verilog counter |
| 07 | `07_seizure_all_patients_training` | Audit the data and train dense models for 23 patients and the pooled set |
| 08 | `08_seizure_all_patients_mapping` | Prune the models and run the comparison on all 144 |
| 09 | `09_seizure_all_patients_figures` | Check the totals and create the figures and tables |
| 10 | `10_motor_imagery_training_and_mapping` | Train nine models and run the comparison |
| 11 | `11_motor_imagery_hardware_checks` | Quantization, memory, replay, cycle-level simulation and input traffic |
| 12 | `12_core_size_experiment` | Test the layer-size explanation: nine core sizes and a simple layer-aware baseline |

**Short on time?** Read 05, 08 and 12.

```
.
├── notebooks/         # 01 to 12, with saved outputs
├── results/tables/    # result tables, including all 144 seizure models
├── images/            # figures
├── research draft/    # paper draft (PDF)
├── requirements.txt
└── README.md
```

## Running the notebooks

The saved outputs can be read without running anything. To run them:

```bash
git clone https://github.com/rishav-singh15/snn-mapping-study.git
cd snn-mapping-study
pip install -r requirements.txt
sudo apt-get install iverilog yosys    # only for notebooks 06 and 11
```

- They were written for **Google Colab with a GPU** and use fixed Google Drive paths, so change the paths first.
- Seizure data: [CHB-MIT on PhysioNet](https://physionet.org/content/chbmit/1.0.0/). Motor imagery data is downloaded through MOABB.
- Datasets and trained models are not stored here.
- Order matters: 06 needs the outputs of 05, 08 needs 07, 09 needs 08, 11 needs 10, and 12 needs 05 and 10. Notebook 12 runs on a CPU.

## How the project got here

It began as a copy of a wearable seizure detector. Grouping EEG channels with hypergraphs did not beat four fixed channels. The wearable network was also small enough to fit on one core, which left nothing to map. An early "90 % sparse winner" was withdrawn because it came from untrained networks and weak baselines. That led to the question studied here. The paper draft has the full record.

## References

- M. Ronzani and C. Silvano, *A case for hypergraphs to model and map SNNs on neuromorphic hardware*, arXiv:2601.16118, 2026. Source of the hypergraph model and cost constants.
- P. Busia et al., *Wearable epilepsy seizure detection on FPGA with spiking neural networks*, IEEE TBCAS, 2025. Source of the seizure encoder and the 64-8-1 network.

The full list is in the paper draft.

## Authors

Rishav Singh and Dr. Sarika Patil, Department of Electrical and Electronics Engineering, Dr. Vishwanath Karad MIT World Peace University, Pune, India.

**AI use:** the data pipeline, spike encoder, windowing, SNN architecture and training loop were written independently from the research papers. AI assistance was used for code review, checking results against the notebooks, and drafting written material, including this README.
