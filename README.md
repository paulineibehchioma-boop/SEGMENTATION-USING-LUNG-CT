# CT Lung and COVID-19 Infection Segmentation

I trained a small 2D U-Net to colour in the lungs and the COVID-19 infection on chest CT scans. I wanted to see how well a simple model copes with a tiny dataset (20 patients), and to be honest about where it fails. This is a learning project from a radiography student, and it is not a medical device.

> **Short version.** On 4 test patients the model never saw, the mean Dice overlap with the expert outline was **0.799 for the lungs** and only **0.272 for the infection**. Infection results ranged from 0.001 to 0.616 between patients, so I count the infection part as weak. My planned simple baseline could not run on the test scans, so I have nothing to compare against.

---

## Contents

1. [What I did and why](#what-i-did-and-why)
2. [Repository layout](#repository-layout)
3. [Data and licences](#data-and-licences)
4. [Method, step by step](#method-step-by-step)
5. [How to run it](#how-to-run-it)
6. [Results](#results)
7. [What went wrong and limitations](#what-went-wrong-and-limitations)
8. [Reproducibility](#reproducibility)
9. [Citing, licence and contact](#citing-licence-and-contact)
10. [References](#references)

---

## What I did and why

On a CT scan the lungs are easy for a person to see, but outlining lungs and infected areas slice by slice takes a long time. My plan was:

1. Prepare the CT slices so the lung detail is easy to see (called **windowing**) and shrink them to 256 x 256 pixels.
2. Teach a network to label every pixel as background, lung or infection (image segmentation, using a **U-Net**).
3. Test it on whole patients it had never seen, and look carefully at the failures.

Some plain explanations of the terms I use:

- A **U-Net** has two halves. The first half shrinks the image step by step, so the network learns *what* is in it. The second half enlarges it again to say *where*. **Skip connections** copy fine detail across so edges stay sharp.
- **Dice** measures how well the predicted region overlaps the expert's (1 is perfect, 0 is no overlap).
- **Cross-entropy** judges every pixel on its own. I combine it with Dice because infection is only a tiny share of all pixels (the class imbalance chart below shows this).
- Splitting **by patient** means no patient has slices in two groups, so test scores come from people the model never saw.

---

## Repository layout

```
.
├── README.md
├── requirements.txt                          packages the notebook imports (not pinned)
├── LICENSE
├── .gitignore
├── notebooks/
│   └── ct-lung-infection-segmentation.ipynb  the whole project, run on Kaggle with a GPU
└── docs/
    └── figures/                              figures used in this README
        ├── preprocessing.png
        ├── class_balance.png
        ├── loss.png
        └── examples.png
```

The saved notebook outputs hold the printed results. There is no `results/` folder, and the trained weights are not included.

---

## Data and licences

**No scans or data files are included in this repository.**

- Dataset: COVID-19 CT Lung and Infection Segmentation Dataset (Ma et al., 2020), <https://zenodo.org/records/3757476>. It has 20 CT scans with expert lung and infection masks.
- On Kaggle I used the copy named `andrewmvd/covid19-ct-scans`.
- Please check the dataset's current terms on its Zenodo page before you use or share it. I am not a lawyer and I have not restated any terms here.

---

## Method, step by step

| Notebook section | What it does |
|---|---|
| Step 1: Setup | Image size 256 x 256, batch size 16, 15 epochs, fixed random seed |
| Step 2: Loading the scans | Windows the CT, resizes, merges the labels into 0 = background, 1 = lung, 2 = infection, and splits by patient: 14 training, 2 validation, 4 test |
| Step 3: Looking at the preprocessing | Plots one scan before and after, with labels, and the class imbalance |
| Step 4: Building the U-Net | A 2D U-Net (32, 64, 128 and 256 channels) with cross-entropy plus Dice loss on the lung and infection classes |
| Step 5: Training | Adam, learning rate 1e-3, only slices that contain lung or infection; keeps the epoch with the best validation Dice |
| Step 6: Testing | Dice per patient for lung and infection, plus a planned threshold baseline |
| Step 7: Looking at the failures | Shows the best and worst test patients |

**Windowing.** CT is measured in Hounsfield units, where air is about -1000 and water is 0. Some scans in this dataset are in those units and others were already scaled to 0-255, so I treat the two kinds separately. For the first kind I keep the range -1250 to 250, which shows lung detail.

![One scan before and after preprocessing](docs/figures/preprocessing.png)

![Class imbalance: infection is a tiny share of the pixels](docs/figures/class_balance.png)

---

## How to run it

### On Kaggle (what I used)

1. Create a new Kaggle notebook and upload `notebooks/ct-lung-infection-segmentation.ipynb`.
2. Add the dataset `andrewmvd/covid19-ct-scans` as an input.
3. Turn on a GPU.
4. Run all cells.

### Locally

```bash
pip install -r requirements.txt
```

Download the dataset yourself and change `DATA_ROOT` in the first code cell from `/kaggle/input` to the folder that holds it. A GPU is recommended. I have not run it locally.

---

## Results

On the 4 test patients:

| Patient | Lung Dice | Infection Dice |
|---|---|---|
| 1 | 0.737 | 0.083 |
| 2 | 0.850 | 0.616 |
| 3 | 0.916 | 0.390 |
| 4 | 0.692 | 0.001 |
| **Mean** | **0.799** | **0.272** |

Lung segmentation works reasonably. Infection segmentation is weak and varies a lot between patients. The threshold baseline shows `n/a` for all four patients (see below).

### Training loss

The training loss fell from 0.743 at epoch 1 to 0.109 at epoch 15. Validation Dice jumped around between about 0.72 and 0.86, which I expect with only 2 validation patients.

![Training loss](docs/figures/loss.png)

### Best and worst test patients

Ranked by infection Dice. In the best case the infection is close to the expert's. In the worst case the expert marks only a tiny spot but my model marks large areas of healthy lung as infected.

![Best and worst test patients](docs/figures/examples.png)

---

## What went wrong and limitations

- Infection segmentation is weak (Dice from 0.001 to 0.616 between patients).
- In both the best and worst cases the model paints some areas outside the body as lung.
- The scans come in two intensity formats (Hounsfield units and pre-scaled 0-255), and all 4 test patients were the pre-scaled kind. This may be part of the reason for the poor results, but I have not tested that.
- My planned threshold baseline only works on Hounsfield-unit scans, so it could not run on the test patients and I have no baseline result.
- Only 20 patients, 4 of them for testing, and one split. The scores could change a lot with a different split.
- What I would do next: bring both kinds of scan to the same intensity range, remove predictions outside the body, and use cross-validation.
- This is a learning project, **not a medical device**. Do not use it for clinical decisions.

---

## Reproducibility

- Seeds: `random.seed(0)`, `np.random.seed(0)` and `torch.manual_seed(0)`. The patients are shuffled with this seed before the split (14 training, 2 validation, 4 test).
- Training settings in the notebook: image size 256 x 256, 15 epochs, batch size 16, Adam with learning rate 1e-3.
- Package versions and GPU type are not recorded in the notebook, so I have not listed them.

---

## Citing, licence and contact

If you use this work, please cite it as:

> [IBEH PAULINE CHIOMA]. (2026). *CT Lung and COVID-19 Infection Segmentation*. [[GITHUB REPOSITORY URL](https://github.com/paulineibehchioma-boop/SEGMENTATION-USING-LUNG-CT)].

The code is released under the MIT licence (see `LICENSE`). That licence covers my code only. The dataset keeps its own terms.

**Contact:** [IBEH PAULINE CHIOMA], [paulineibehchioma@gmail.com]

---

## References

- Ma, J. et al. (2020). COVID-19 CT Lung and Infection Segmentation Dataset, <https://zenodo.org/records/3757476>. [add the full dataset citation from the Zenodo page]
