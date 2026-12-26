# When Does Smart Partitioning Pay Off? Mapping Spiking Neural Networks onto Neuromorphic Cores

Neuromorphic chips are built from many small cores. When a neuron on one core sends a spike to another core, the message costs energy and time. So two choices matter:

- **Partitioning:** which neurons share a core
- **Placement:** where each core sits on the chip

This study measures how much each choice contributes, using spiking neural networks (SNNs) trained on two EEG tasks: **seizure detection** and **motor imagery**.

> **Everything here is simulated.** Energy and latency come from a cost model with Loihi-based constants, not from a physical chip. This is a hardware-mapping study, not a clinical seizure detector.

[Interactive demo](https://rishav-singh15.github.io/snn-mapping-explorer/) | [Demo source](https://github.com/rishav-singh15/snn-mapping-explorer) | [Paper draft (PDF)](research%20draft/snn-new.pdf)

## Main findings

1. **Placing neurons with real core distances in mind gave the lowest cost.** The *hop-aware loop* moves neurons between cores using the actual distances on the chip, places the cores again, and repeats. On 17 patients not used to tune it, it used 8 to 16 % less modelled energy than the best of five Mt-KaHyPar runs, and was better for 17 of 17 patients at every sparsity level.
2. **Hypergraph partitioning alone pays off on sparse networks, and the gain grows with sparsity.** Compared with a simple layer-aware rule, Mt-KaHyPar cut the cost by a median of 9 % at 75 % sparsity, 36 % at 90 % and 65 % at 95 % (23 patients, 3 training seeds). On dense or half-dense networks it added little.
3. **The gain survives when input comes from outside the chip.** On the same 17 patients, the energy saved by Mt-KaHyPar at 75, 90 and 95 % sparsity goes from 9, 33 and 63 % with input on the chip to 7, 28 and 53 % with input from outside.
4. **Sending EEG input only when it changes saves another 7 to 20 % energy.** No information is lost, but each core must remember the last input level.
5. **The pruned networks still work.** After short fine-tuning, mean test AUC stayed between 0.94 and 0.97, against 0.95 for the dense networks.
6. **The hypergraph beats a plain graph.** With the same tool and the same search, the hypergraph model won on 13 of 14 networks, with a median gain of 42 %.

"Cost" means the **energy-latency product (ELP)** unless energy is named. Lower is better.

**In practice:** start from a layer-aware or hypergraph partition, then run the hop-aware loop. It takes about 3 seconds per network on a 2-core Colab CPU.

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

These four pipelines were used first, in case studies 1 and 2. Stronger methods were added later and are compared in [Stronger baselines](#stronger-baselines) and [Full mapping benchmark](#full-mapping-benchmark).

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

**Pruning is not a free gain.** The pruned models in this table were not fine-tuned (the sparsity sweep below fixes this). Of 69, 40 lost more than 0.05 AUC, and they fire at about 35 to 63 % of the dense rate. Part of their lower cost comes from lower activity.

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

At other core sizes, the greedy method beat the simple cut on the chb01 large sparse network at 16, 20, 28, 32 and 40 neurons per core. It was unclear at 24, 56 and 64, and lost at 48. The simple cut is also not always better than the naive one: on the large seizure networks at 40 neurons per core, it was 20 to 24 % worse.

## Stronger baselines

Beating a naive method is a low bar. Notebook 13 compares standard algorithms on the same 14 networks, at 32 neurons per core, with the rules fixed before the run.

**Partitioning**, compared with the layer-aware rule, using the strongest placement search:

| Method | Uses | Median gain | Wins | Losses | Unclear |
|---|---|---|---|---|---|
| Random | nothing | -302 % | 0 | 14 | 0 |
| METIS | plain graph | -181 % | 1 | 13 | 0 |
| Mt-KaHyPar, graph | plain graph | -57 % | 3 | 11 | 0 |
| Naive | nothing | -18 % | 0 | 9 | 5 |
| Greedy overlap (used first in this project) | hypergraph | +1 % | 9 | 1 | 4 |
| **Mt-KaHyPar, hypergraph** | hypergraph | **+11 %** | **11** | **3** | 0 |

<p align="center">
  <img src="images/baseline_partitioning.png" width="750"><br>
  <em>Each point is one network. Right of zero is better than the layer-aware rule.</em>
</p>

The three losses are large motor imagery and seizure networks (2 to 7 % worse than the simple rule). The 94 % gain on the small dense seizure network is a special case: its few active neurons almost all fit on one core.

**Placement**, as extra cost over the best layout found for the same partition:

| Method | Layouts tried | Median extra cost |
|---|---|---|
| Row by row | 1 | 74 % |
| Hilbert curve | 1 | 41 % |
| Best of random layouts | 1501 | 18 % |
| Hilbert + swaps (used first in this project) | 1501 | 4 % |
| Simulated annealing | 1501 | 0 % |
| Long annealing (reference) | 40001 | 0 % |

The original search missed the 2 % target set in advance. Annealing with the same budget is better, so it is used below.

## Sparsity sweep: where does the hypergraph start to pay off?

Notebook 14 uses the large seizure network for all 23 patients, with 3 training seeds and 4 sparsity levels. Pruning keeps the strongest connections of each neuron and is followed by fine-tuning. Each patient counts once, as the mean over its seeds.

| Connections removed | Mt-KaHyPar vs layer-aware | Patients better | Greedy overlap vs layer-aware | Mt-KaHyPar, hypergraph vs graph | Mean test AUC |
|---|---|---|---|---|---|
| 0 % (dense) | +6.7 % | 22/23 | 0.0 % | +50 % | 0.945 |
| 50 % | +0.1 % | 12/23 | +0.7 % | +51 % | 0.949 |
| 75 % | +8.7 % | 23/23 | +3.0 % | +53 % | 0.940 |
| 90 % | **+35.7 %** | 23/23 | +11.8 % | +50 % | 0.965 |
| 95 % | **+64.9 %** | 23/23 | +21.6 % | +25 % | 0.936 |

Gains are medians. In the first column, every level except 50 % passes the rule set in advance (at least +2 %, Holm-corrected Wilcoxon p < 0.05; here p < 0.001). AUC is over the 19 patients with at least 5 seizure windows in their test file.

<p align="center">
  <img src="images/sparsity_sweep.png" width="900"><br>
  <em>Left: gain over the simple rule, one dot per patient. Right: accuracy with and without fine-tuning.</em>
</p>

- **Fine-tuning matters.** At 90 % sparsity, 35 of 57 networks lost more than 0.05 AUC without it, and 6 of 57 with it.
- **The gain is not a side effect of broken networks.** It is about the same for networks that kept their accuracy and those that did not.
- **The earlier 90 % result holds** after fine-tuning: +11.8 % for the greedy method, positive in 23 of 23 patients and at the median for all three seeds.
- **How a network is made sparse may matter.** The chb01 large network with *random* 90 % sparse connections (notebook 05) gained only 14 % with Mt-KaHyPar. This is one network and not a controlled test.

## Full mapping benchmark

Notebook 15 compares complete mappers, each with its own partitioning and placement. Settings were chosen on patients chb01 to chb06, and only the **other 17 patients** are reported. The rules were fixed before the run.

Input now arrives **from outside**, at one corner of the chip, with one event per channel at every time step.

**Median energy saved compared with the layer-aware rule** (positive is better):

| Mapper | Dense | 75 % | 90 % | 95 % |
|---|---|---|---|---|
| EdgeMap style * | -2 % | -3 % | 0 % | -9 % |
| Overlap paper style * | -11 % | -9 % | +2 % | +12 % |
| Mt-KaHyPar, plain graph | -101 % | -93 % | -45 % | +13 % |
| Greedy overlap | 0 % | +2 % | +10 % | +19 % |
| Greedy overlap + repair | 0 % | +5 % | +23 % | +43 % |
| Mt-KaHyPar, layout-aware, best of 5 | -28 % | +10 % | +25 % | +52 % |
| Mt-KaHyPar, hypergraph, best of 5 | -1 % | +7 % | +28 % | +53 % |
| Best of all the above, picked per network | +2 % | +10 % | +28 % | +54 % |
| Loop without distances (control) | +2 % | +8 % | +30 % | +54 % |
| **Hop-aware loop** | **+16 %** | **+23 %** | **+37 %** | **+59 %** |

\* Our own versions, written from the papers. EdgeMap has no public code and its paper leaves out some settings, so these rows say nothing certain about the original tools.

<p align="center">
  <img src="images/mapping_benchmark.png" width="900"><br>
  <em>Left: energy saved over the simple rule, one dot per patient. Right: the loop and send on change, separately and together.</em>
</p>

A win needs a median gain of at least 2 % and a Holm-corrected Wilcoxon p < 0.05, for **both** energy and ELP. The hop-aware loop won against every method tested this way, at all four levels, with 17 of 17 patients better each time:

| Hop-aware loop compared with | Energy gain, dense / 75 / 90 / 95 % | ELP gain, dense / 75 / 90 / 95 % |
|---|---|---|
| Mt-KaHyPar hypergraph, best of 5 | 16 / 16 / 13 / 8 % | 29 / 31 / 26 / 23 % |
| Mt-KaHyPar layout-aware, best of 5 | 35 / 14 / 15 / 13 % | 49 / 24 / 24 / 18 % |
| Best of all others, picked per network | 14 / 14 / 13 / 8 % | 27 / 24 / 24 / 18 % |
| The same loop without distances | 14 / 15 / 10 / 7 % | 27 / 30 / 23 / 22 % |

- **Why it works:** most methods only reduce the *number* of messages between cores. The loop also reduces how *far* they travel. The control row shows that the distances matter, not just the extra search.
- **Is it new?** The parts are known: local moves, annealing, and optimising partitioning and placement together. The contribution here is the fair comparison, not a claim to a new class of algorithm.
- **Fairness:** the loop directly minimises the cost that is reported. Mt-KaHyPar uses related goals: fewer messages, or, in its layout-aware mode, shorter routing trees. That mode was also free to use all 16 cores, while the others use 12.
- **Second check:** on the 14 older networks, which include motor imagery, the loop used less energy than the best of the others on 13 and tied on 1.
- **Send on change:** the EEG level changes at 17 % of time steps (median; 4 to 40 % across patients). Sending only changes saved a further 7, 8, 10 and 20 % energy at the four levels. Together with the loop, the saving over the simple rule is 23, 29, 43 and 69 %.
- **Placement methods:** annealing was best again. For the same partition, the median extra energy over the best layout found was 0.3 to 0.5 % for a genetic search, 6 to 8 % for Hilbert + swaps, 7 to 12 % for spectral + force-directed, and 21 to 22 % for spectral alone.

## Do the gains survive more realistic checks?

These checks were run on the original pipelines (A and D), not on Mt-KaHyPar or the hop-aware loop.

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

The mapper does not optimise for this traffic. For the seizure networks, input from outside was tested later, in the [full mapping benchmark](#full-mapping-benchmark). There the gains hold.

## Limitations

- All energy and latency values are modelled, using small 32-neuron cores chosen for this study.
- **Input.** Except in notebook 15, input neurons count as neurons on the chip, which makes the gains look larger. Notebook 15 brings input in from outside, through one corner port only.
- **Send on change** needs a small memory in each receiving core for the last level of each channel. Its cost is not included.
- **EdgeMap and the overlap paper's pipeline are our own versions.** SpiNeMap and SNEAP were not run. The results show better mappings than the methods tested here, on these networks. They do not show a win over the state of the art.
- The sparsity sweep and the mapping benchmark use one network size and one core size. Motor imagery appears in the benchmark only as a check with input on the chip. Mt-KaHyPar's layout-aware mode was too slow for the three largest of those networks.
- The greedy partitioner is a simple version of the published overlap method. For all methods, axon and synapse limits are checked afterwards, not enforced.
- Placement only swaps occupied cells. For some core counts, switching to the Hilbert curve also changes the layout shape.
- Outside the sparsity sweep, each model was trained with one seed. Many patients have few seizure windows, so their AUC is noisy.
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
| 13 | `13_baseline_comparison` | Compare seven partitioning and six placement methods |
| 14 | `14_sparsity_sweep` | Train, prune and fine-tune large networks at four sparsity levels, then map them |
| 15 | `15_mapping_benchmark` | Compare complete mappers, the hop-aware loop and send on change, with input from outside the chip |

**Short on time?** Read 14 and 15.

```
.
├── notebooks/         # 01 to 15, with saved outputs
├── results/
│   ├── tables/        # all 144 seizure models
│   ├── core_size/     # notebook 12
│   ├── baselines/     # notebook 13
│   ├── sparsity/      # notebook 14
│   └── benchmark/     # notebook 15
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
- Order matters: 06 needs the outputs of 05, 08 needs 07, 09 needs 08, 11 needs 10, 12 and 13 need 05 and 10, 14 needs 07 and 08, and 15 needs 05, 07, 10 and 14. Notebooks 12, 13 and 15 run on a CPU.

## How the project got here

It began as a copy of a wearable seizure detector. Grouping EEG channels with hypergraphs did not beat four fixed channels. The wearable network was also small enough to fit on one core, which left nothing to map. An early "90 % sparse winner" was withdrawn because it came from untrained networks and weak baselines. That led to the question studied here. The paper draft has the full record.

## References

- M. Ronzani and C. Silvano, *A case for hypergraphs to model and map SNNs on neuromorphic hardware*, arXiv:2601.16118, 2026. Source of the hypergraph model and cost constants.
- J. Xue et al., *EdgeMap: an optimized mapping toolchain for spiking neural network in edge computing*, Sensors 23(14):6548, 2023. Basis of the "EdgeMap style" mapper.
- P. Busia et al., *Wearable epilepsy seizure detection on FPGA with spiking neural networks*, IEEE TBCAS, 2025. Source of the seizure encoder and the 64-8-1 network.
- [Mt-KaHyPar](https://github.com/kahypar/mt-kahypar), the hypergraph and graph partitioner used in notebooks 13 to 15.
- [METIS](https://github.com/KarypisLab/METIS), the graph partitioner used in notebook 13.

The full list for the seizure study is in the paper draft.

## Authors

Rishav Singh and Dr. Sarika Patil, Department of Electrical and Electronics Engineering, Dr. Vishwanath Karad MIT World Peace University, Pune, India.

**AI use:** the data pipeline, spike encoder, windowing, SNN architecture and training loop were written independently from the research papers. AI assistance was used for code review, checking results against the notebooks, and drafting written material, including this README.
