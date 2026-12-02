# What Image Classifiers Actually Learn


Two deep learning experiments on public image datasets, one in cancer
histopathology and one in plant pathology, both asking the same question: when
a model reports high accuracy, has it learned the biology, or has it found a
shortcut that will not transfer?

The two experiments are deliberately parallel. Each takes a standard,
widely published result, reproduces it, and then measures how much of it
survives a more honest evaluation.

| | Experiment 1 | Experiment 2 |
|---|---|---|
| **Domain** | Cancer histopathology | Plant disease |
| **Data** | PatchCamelyon, 327,680 lymph node patches | PlantVillage, 54,305 leaf photographs |
| **Task** | Detect metastatic tissue (binary) | Classify crop and disease (multi-class) |
| **The question** | Does a random patch split overstate generalisation compared with holding out whole slides? | Can the disease be predicted from the photographic backdrop, with no leaf visible? |
| **How it is answered** | Train the same model on both splits, score both on unseen slides | Train on whole images and on corner crops containing no leaf; measure attention with Grad-CAM |

## Why these two questions

Both are instances of the same failure. A model is scored on data that is not
as independent from its training data as the evaluation implies, so the number
it reports is not the number you would get in practice.

* **Histopathology patches are not independent.** Patches cut from one whole
  slide image share a patient, a scanner, a staining batch and often
  overlapping tissue. A random split puts near-identical patches on both
  sides, so the model can recognise the slide rather than the cancer. This is
  the image equivalent of pseudoreplication.
* **Dataset photographs carry collection artefacts.** PlantVillage leaves were
  photographed against a plain backdrop, class by class. If the backdrop
  differs systematically between classes, the class is partly readable without
  the leaf. This is the reason models trained on this dataset are known to
  perform poorly on field photographs.

## Data

| Source | Content | Licence and reference |
|---|---|---|
| [PatchCamelyon](https://doi.org/10.5281/zenodo.2546921) | 327,680 patches of 96x96 px from lymph node sections, labelled for metastasis, with the source slide recorded for every patch | CC0. Veeling et al., *MICCAI* 2018 |
| [PlantVillage](https://doi.org/10.17632/tywbtsjrjv.1) | 54,305 leaf photographs across 38 crop and disease classes | CC0. Hughes and Salathe 2015 |

```bash
bash scripts/00_download.sh        # about 9 GB in total
```

Nothing identifiable and nothing controlled-access is used. PatchCamelyon is
derived from Camelyon16, which is public.

## Run

```bash
conda env create -f environment.yml && conda activate imaging
./run_all.sh --test     # synthetic smoke test with planted shortcuts, ~2 min
./run_all.sh            # the real experiments
```

Training runs on Apple Silicon through PyTorch's Metal backend, on CUDA, or on
CPU, selected automatically.

## Method

Both experiments use an ImageNet-pretrained ResNet18 with a fresh head, trained
with AdamW and a cosine schedule. The architecture is not the point: the two
runs being compared in each experiment are identical in every respect except
the one being tested, so nothing is tuned per run.

**Experiment 1, slide leakage.** A subsample of the PatchCamelyon training
patches is split two ways. The random split shuffles patches and cuts. The
slide split shuffles *slides* and takes whole slides into the held-out set
until it reaches the same fraction of patches, so no slide contributes to both
sides. One model is trained per split with identical settings and
initialisation. Each is scored on its own held-out patches, and then both are
scored on the official PatchCamelyon test set, whose slides neither model has
seen. The difference between a model's own estimate and its external score is
reported as *optimism*.

**Experiment 2, background shortcut.** The same architecture is trained twice:
once on whole leaf images, and once on an image built only from crops taken
from the four image corners, which contain backdrop and essentially no leaf.
A leaf mask from the excess green index confirms how little leaf those crops
contain. Grad-CAM then measures, for the whole-image model, what share of its
attention falls outside the leaf, compared with the share expected if attention
were spread uniformly. Separately, `duplicate_report.py` counts how many test images have a
near-duplicate on the training side of a random split, sweeping the Hamming
threshold and reporting how many classes the largest group spans, which is the
direct test for whether grouping has chained unrelated images together.

## Results

### Experiment 1: a random patch split overstates accuracy by 13 points

120,000 of the 262,144 PatchCamelyon training patches were used, drawn from all
216 slides. Both splits hold out the same share of patches; they differ only in
whether whole slides are kept together.

| Split | Held-out patches | Slides in both sides |
|---|---|---|
| Random patch | 24,000 | **216 of 216** |
| Slide held out | 24,138 | **0** (177 train, 39 held out) |

Each model is scored on its own held-out patches, then on the official
PatchCamelyon test set: 32,768 patches from 129 slides that neither model saw.

| Split | Own held-out AUROC | Unseen slides AUROC | Own accuracy | Unseen accuracy | Optimism (AUROC) | Optimism (accuracy) |
|---|---|---|---|---|---|---|
| Random patch | 0.9918 (0.9909 to 0.9927) | 0.9282 (0.9254 to 0.9309) | 0.9608 | 0.8260 | **+0.064** | **+13.5 points** |
| Slide held out | 0.9355 (0.9327 to 0.9384) | 0.9219 (0.9191 to 0.9247) | 0.8287 | 0.7882 | +0.014 | +4.1 points |

Intervals are 2,000-sample bootstrap percentiles.

- **A random patch split claims 96.1% accuracy and delivers 82.6%** on new
  slides. Reported on its own, that figure overstates real performance by 13
  percentage points.
- **The slide-held-out split is close to honest**: it claims 82.9% and delivers
  78.8%, a gap of 4 points rather than 13.
- Both models end up in the same place on unseen slides (AUROC 0.928 and 0.922,
  overlapping intervals). Holding slides out does not produce a better model.
  It produces a believable number.

![Random versus slide split](results/figures/fig1_pcam_optimism.png)

### Experiment 2: plant disease is 92% predictable from the backdrop alone

54,305 images across 38 classes, after excluding the distribution's
`Background_without_leaves` folder, which is backdrop photographs rather than a
crop or disease. Chance accuracy is 2.63%.

| Model input | Test accuracy | Relative to chance |
|---|---|---|
| Whole leaf image | **99.44%** | 37.8x |
| Four corner crops (containing 8.8% leaf pixels on average) | **92.40%** | 35.1x |
| The same corners with **every leaf pixel painted out** | **91.70%** | 34.8x |
| Chance | 2.63% | 1x |

- The whole-image model reproduces the roughly 99% accuracy this dataset is
  known for.
- Showing the model nothing but the four corners of each photograph still
  classifies 38 crop and disease categories correctly **92% of the time**.
- Removing every leaf pixel from those corners costs only 0.7 points. Whatever
  the backdrop model is using, it is **not** leaf tissue.

![Background-only classification](results/figures/fig3_plant_background.png)

### What the whole-image model actually looks at

Grad-CAM over 400 test images gives a more nuanced answer than the result above
might suggest, and it is reported as measured rather than as hoped.

| Measure | Value |
|---|---|
| Share of pixels that are leaf | 45.6% |
| Model attention falling off the leaf | 38.6% |
| Attention off-leaf expected if attention were uniform | 54.4% |
| Images where most attention is off-leaf | 20.3% |

The whole-image model concentrates on the leaf **more** than a uniform baseline
would (38.6% off-leaf against 54.4% expected). So it is not simply a backdrop
detector. The honest conclusion is narrower than "the model ignores the leaf":
the dataset makes a shortcut *available* that reaches 92%, a model trained only
on it exploits it completely, and the whole-image model uses the leaf as well,
with a fifth of images decided mostly from outside it.

![Grad-CAM](results/figures/fig4_plant_gradcam.png)

### A negative result: near-duplicate leakage is small once chaining is controlled

An initial check with a Hamming threshold of 4 on 64-bit average hashes
suggested a quarter of the test set had a near-duplicate in training. That
figure does not survive scrutiny, and the threshold sweep shows why.

| Hamming threshold | Test leakage | Largest group | Classes the largest group spans |
|---|---|---|---|
| 0 (identical hash) | **4.1%** | 14 images | 5 |
| 1 | 6.7% | 189 | 14 |
| 2 | 11.6% | 943 | 30 |
| 4 | 25.8% | 9,135 | **38 of 38** |
| 6 | 41.7% | 18,342 | 38 of 38 |

Genuine duplicates of one photograph belong to one class. A group spanning all
38 classes is transitive chaining: coarse 8x8 hashes of different leaves on the
same backdrop link into one blob. The defensible figure is therefore about
**4%**, and even those groups span five classes, which says an 8x8 average hash
is too coarse to settle the question rather than that 4% is exact.

**So duplicate leakage is not the problem with this dataset.** The backdrop is.
Reporting the 25% figure would have been the easier and more impressive claim,
and it would have been wrong.

### Taken together

| Claim | Verdict |
|---|---|
| Random patch splits inflate histopathology accuracy | **Supported**: 13.5 points on PatchCamelyon |
| PlantVillage classes are identifiable without the leaf | **Supported**: 91.7% with every leaf pixel removed |
| PlantVillage models ignore the leaf | **Not supported**: attention is leaf-concentrated |
| PlantVillage test accuracy is inflated by duplicates | **Not supported**: about 4%, not 25% |

## Limitations

- A ResNet18 trained for a few epochs is not a state of the art model for
  either task. The experiments compare two evaluation protocols, not two
  architectures, so absolute accuracy is not the quantity of interest.
- The leaf mask is a colour heuristic, not a trained segmentation. It is used
  only to describe how much leaf the background crops contain and to interpret
  the Grad-CAM measurement, both of which tolerate a rough mask.
- Grad-CAM shows where evidence for the predicted class was found in the final
  convolutional layer. It is a diagnostic, not proof of a causal mechanism.
- PatchCamelyon is already a curated, balanced subset of Camelyon16. The
  leakage measured here is therefore a lower bound on what a comparable
  analysis built directly from whole slides would show.

## References

- Veeling BS, Linmans J, Winkens J, Cohen T, Welling M. Rotation equivariant
  CNNs for digital pathology. *MICCAI* 2018.
  [arXiv:1806.03962](https://arxiv.org/abs/1806.03962)
- Bejnordi BE, et al. Diagnostic assessment of deep learning algorithms for
  detection of lymph node metastases in women with breast cancer (Camelyon16).
  *JAMA* 318:2199-2210 (2017).
- Hughes DP, Salathe M. An open access repository of images on plant health.
  [arXiv:1511.08060](https://arxiv.org/abs/1511.08060)
- Geirhos R, et al. Shortcut learning in deep neural networks.
  *Nature Machine Intelligence* 2:665-673 (2020).
