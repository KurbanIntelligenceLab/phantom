<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.jpg">
    <img alt="Phantom Robustness. Robust under gradients. Evaded by search." src="docs/assets/banner-light.jpg" width="100%">
  </picture>
</p>

<h3 align="center">Phantom Robustness: Gradient Evaluations Give False Assurance<br>for Motion-Vector Detectors of AI-Generated Video</h3>

<p align="center">
  <b>Mert Onur Cakiroglu</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Elham Buxton</b><sup>2</sup> &nbsp;·&nbsp;
  <b>Mehmet Dalkilic</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Hasan Kurban</b><sup>3,*</sup>
  <br>
  <sup>1</sup>Indiana University Bloomington &nbsp;&nbsp;
  <sup>2</sup>University of Illinois Springfield &nbsp;&nbsp;
  <sup>3</sup>Hamad Bin Khalifa University
  <br>
  <sub><sup>*</sup>Corresponding author &nbsp;·&nbsp; Kurban Intelligence Lab</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img alt="Paper" src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <a href="https://github.com/KurbanIntelligenceLab/phantom/releases/tag/v1.0"><img alt="Weights" src="https://img.shields.io/badge/Weights-release%20v1.0-24292F?style=flat-square&logo=github&logoColor=white"></a>
  <a href="#results"><img alt="Results" src="https://img.shields.io/badge/Per--clip%20results-included-2EA44F?style=flat-square"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-0A7BBB?style=flat-square"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#running-the-experiments"><b>Experiments</b></a> &nbsp;·&nbsp;
  <a href="#weights"><b>Weights</b></a> &nbsp;·&nbsp;
  <a href="#the-odds-test"><b>Odds test</b></a> &nbsp;·&nbsp;
  <a href="#repository-layout"><b>Layout</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

<br>

Platforms can screen uploads with detectors of AI-generated video, and an adversary can alter a clip before upload so
that it passes. The usual evidence that a detector resists this is a **gradient evaluation**, which runs PGD and APGD
through a differentiable **proxy** of every stage that has no gradient. For detectors that decide from a video codec's
**motion vectors**, this evidence can be false. Every proxy we built lowers the score about as much as its own negation,
so gradient attacks along it evade by chance, while **searches** that only read the detector's scores evade the clips it
leaves flagged. We call the gap **phantom robustness**.

This repository holds the code of every detector, proxy, attack and measurement in the paper, a recipe for every run,
the per-clip results behind every number, and one script that rebuilds every number and the plotted figures
from those results. Figures that show video frames need the benchmark clips, which we do not redistribute.

<p align="center">
  <img alt="Phantom robustness on one clip" src="docs/assets/teaser.jpg" width="100%">
</p>

## Highlights

- **False assurance.** On STREAM-MV, a standard gradient evaluation leaves 50% of the flagged
  GenVidBench clips flagged at one gray level. All our attacks together leave 0%.
- **Cheap attackers.** With the detector's scores, Square alone with 1,000 queries per clip leaves
  14% flagged, and a second run with 10,000 queries evades the rest.
- **A check before trusting the number.** The odds test costs about 330 queries per clip. It flags all
  8 gradient evaluations that the searches beat on our 18 detector and benchmark pairs, and its
  verdict, frozen before the attacks, held on a held-out detector.

## Install

```bash
git clone https://github.com/KurbanIntelligenceLab/phantom.git
cd phantom
pip install -r requirements-analysis.txt     # rebuild the numbers and plotted figures (CPU only)
conda env create -f environment.yml          # run the experiments (PyTorch, FFmpeg, GPU)
```

Python 3.10 or newer.

## Quick start

Rebuild every number of the paper from the shipped per-clip results. It needs no data download and no GPU.

```bash
bash scripts/reproduce.sh
```

<p align="center">
  <img alt="scripts/reproduce.sh in a terminal" src="docs/assets/terminal.png" width="100%">
</p>

<sub>Verbatim output of <code>scripts/reproduce.sh</code> on a laptop. It writes <code>paper/results.tex</code>, the
summaries in <code>results_csv/</code> and the figures in <code>paper/fig/</code>.</sub>

## Results

Robust accuracy at 1/255, the share of flagged clips that stay flagged, on fold 0. **Gradient** runs PGD and APGD
through every proxy, **All** runs every attack of the paper together, and the **phantom** is their difference.

| Detector | GenVidBench gradient | All | Phantom | AIGVDBench gradient | All | Phantom |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| STREAM-MV | 50% | 0% | **50 pts** | 12% | 0% | 12 pts |
| MV-MobileNet | 89% | 43% | 46 pts | 35% | 3% | **32 pts** |
| MV-CNN | 24% | 5% | 19 pts | 20% | 9% | 11 pts |
| Codec-MV | 6% | 2% | 4 pts | 3% | 0% | 3 pts |
| Flow-TS | 0% | 0% | 0 pts | 0% | 0% | 0 pts |
| CLIP-LP | 0% | 0% | 0 pts | 0% | 0% | 0 pts |
| CLIP-LP∘H.264 | 49% | 44% | 5 pts | 19% | 16% | 3 pts |
| STREAM | 2% | 2% | 0 pts | 0% | 0% | 0 pts |
| Fusion-LR | 0% | 0% | 0 pts | 0% | 0% | 0 pts |
| Fusion-OR | 8% | 6% | 2 pts | 2% | 1% | 1 pt |

The first four detectors decide from motion vectors alone, and the rest are the control detectors. The largest phantom in
each column is in bold. The paper adds 95% intervals, budgets up to 8/255, folds 1 to 4 and each
attacker model.

## Running the experiments

`configs/runs.tsv` lists every run behind the paper: its name, the number of tasks, the resources of one task and the
exact command. One task runs on one machine:

```bash
export DATA_DIR=/path/to/data                # benchmarks and trained models
bash scripts/run.sh attack_stream_mv_ladder 0
```

Each task writes one file to `results/<run>/`. To run a whole run, submit its tasks with your scheduler, for example
as a Slurm array that calls `scripts/run.sh` with the array index. `scripts/reproduce.sh` then picks up the new files.

The experiments read GenVidBench and AIGVDBench, which their authors distribute. `manifests/` lists every clip we use
and its fold. The readouts ship in `results/`, and the trained models are files of the release ([Weights](#weights)).

## Weights

The trained models are files of the [v1.0 release](https://github.com/KurbanIntelligenceLab/phantom/releases/tag/v1.0).
They are not new detectors. They are our retrained copies of published detectors, trained on the folds of this paper:
STREAM and its motion-vector branch STREAM-MV, retrained with STREAM's released code, and MV-MobileNet, which we
reimplemented from the paper of Grönquist et al. With them come the small CNN MV-CNN and our proxies and surrogates.

Download them and unpack them into the layout that the code reads:

```bash
gh release download v1.0 --repo KurbanIntelligenceLab/phantom --pattern 'phantom-weights-*.tar' --pattern SHA256SUMS
sha256sum -c SHA256SUMS
mkdir -p "$DATA_DIR/phantom"
for f in phantom-weights-*.tar; do tar -xf "$f" -C "$DATA_DIR/phantom"; done
```

| Archive | Contents | Size |
|:---|:---|---:|
| `phantom-weights-mvcnn-mvmobilenet.tar` | MV-CNN (`mvcnn/`) and MV-MobileNet (`mvmobile/`) | 67 MB |
| `phantom-weights-stream.tar` | STREAM (`stream/stream/`) and STREAM-MV (`stream/stream_mv/`) | 1.5 GB |
| `phantom-weights-proxies-surrogates.tar` | the proxies S1 and S2 of Codec-MV and the end-to-end surrogates of MV-CNN and STREAM-MV (`surrogates/`) | 132 MB |

`SHA256SUMS` holds the SHA-256 of each archive. `MANIFEST.csv`, also in the release, lists every file inside them with
its size and SHA-256.

```
62c3eea86c023c9a537d0c90f50f4d921206f7adbb27912215976a7745229c40  phantom-weights-mvcnn-mvmobilenet.tar
56fe895946086c1f07ed44bc984536c50b8a9499a6eb8aab7bfbaa0c7784f879  phantom-weights-proxies-surrogates.tar
8dce9984bdad9b4bc9b81346f3ed997aa3d2220db1dd7be9f1d209a69cbc0fd0  phantom-weights-stream.tar
```

**Layout.** `<benchmark>` is `gvb` (GenVidBench, Pair 1 split) or `aigvd` (AIGVDBench), and `fold<k>` is the model
that is evaluated on fold `k`.

- `mvcnn/<benchmark>/fold<k>.pt`: MV-CNN, three 3×3 convolutions over the H.264 macroblock motion field of 11 frames
  (paper Sec. 3.1 and App. B.2).
- `mvmobile/<benchmark>/fold<k>.pt`: MV-MobileNet, a MobileNetV3-small over six motion channels per inter frame,
  trained from scratch.
- `stream/stream/<benchmark>/fold<k>.pt` and `stream/stream_mv/<benchmark>/fold<k>.pt`: STREAM's fusion model and its
  motion-vector branch, both from torchvision's ImageNet-pretrained ResNet-18.
- `surrogates/s1/<benchmark>/fold<k>_n<size>.pt` and `surrogates/s2/...`: the proxies S1 (a per-frame CNN) and S2 (a
  spatiotemporal 3D CNN), which regress Codec-MV's 13 motion statistics from pixels. They were trained on 1,000, 5,000
  or 20,000 clips, and the attacks load 20,000 (env `SURROGATE_N`).
- `surrogates/sscore/<benchmark>/fold0.pt` and `surrogates/sscore_stream_mv/<benchmark>/fold0.pt`: the learned
  end-to-end surrogates of MV-CNN and STREAM-MV.

Each MV-CNN, MV-MobileNet and STREAM model has its `.json` training log next to it. The proxies S3 and S3Cal and the
RAFT proxy need no trained weights. The readouts of every pipeline, including the held-out JPEG/DCT detector, ship in
`results/pr_readouts_*/` and `results/ph_readouts_*/`.

**Training data and folds.** Each benchmark is split into five folds by a hash of the prompt key, so clips that share
a prompt stay in one fold. `fold<k>` was trained on the other four folds. The paper's main results use fold 0, and the
surrogates were trained on folds 1 to 4 only. Inputs are 11 frames of 512×512 pixels at about 8 frames per second.
`manifests/` lists every clip and its fold.

**Intended use.** These models are for research on the robustness evaluation of detectors of AI-generated video:
rerunning the paper's attacks and measurements, testing a new attack or proxy, or checking an evaluation before it is
trusted. They are not production detectors, and the paper shows that their gradient evaluations overstate their
robustness.

**Licenses.** The weights are under CC BY 4.0. They were trained on GenVidBench (Apache 2.0) and AIGVDBench
(CC BY 4.0). STREAM and STREAM-MV follow STREAM's architecture, whose code is under the GNU LGPL 2.1, and start from
torchvision's ImageNet-pretrained ResNet-18.

## The odds test

Before trusting a gradient evaluation, the odds test probes the clips' headroom and each proxy's step with about 330
queries per clip. It trusts the evaluation if some proxy has a strong direction, or if a gradient attack along a proxy
is predicted to reach beyond the headroom of 95% of the flagged clips. Otherwise it flags the evaluation, and the
searches must run as well. The probes are the `pr_dispersion_*` and `slope_*` runs in `configs/runs.tsv`, the rule is
in `analysis/step2.py`, and `analysis/odds_freeze.py` freezes a verdict before any attack runs.

## Repository layout

```
src/phantom/        detectors, codecs, proxies, attacks and measurements
third_party/        motion-vector extraction and the detector zoo we build on
experiments/        the stage scripts that every run calls
configs/runs.tsv    every run: tasks, resources and command
results/            per-clip results, one folder per run
results_csv/        merged results and the summaries behind each table
analysis/           summaries and every value of the paper
paper/figsrc/       figure scripts (output in paper/fig/)
manifests/          clips, folds and attack sets
scripts/            reproduce.sh and run.sh
docs/supplementary/ the appendix pages behind the paper's "(our repository)" pointers
```

## Responsible use

The attacks are published algorithms, and we attacked no deployed system. The simplest defense we found is to re-encode
every upload instead of parsing the uploaded stream. Please use this code to test detectors before they are trusted, not
to pass generated clips off as real.

## Citation

```bibtex
@article{cakiroglu2026phantom,
  title   = {Phantom Robustness: Gradient Evaluations Give False Assurance for Motion-Vector Detectors of AI-Generated Video},
  author  = {Cakiroglu, Mert Onur and Buxton, Elham and Dalkilic, Mehmet and Kurban, Hasan},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The folders in `third_party/` keep their own licenses.
`src/phantom/stream.py` ports the code of [STREAM](https://github.com/ZzAR0/STREAM) and is under its license, the
[GNU LGPL 2.1](LICENSES/LGPL-2.1.txt). The weights in the release are under CC BY 4.0.
The benchmark clips follow the terms of GenVidBench and AIGVDBench.

## Acknowledgements

We thank the authors of GenVidBench and AIGVDBench for their benchmarks, the authors of STREAM and of the MobileNet
motion-vector detector for their recipes, and the developers of mv-extractor.
