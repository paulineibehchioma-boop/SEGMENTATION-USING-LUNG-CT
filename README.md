# Lung and COVID-19 Infection Segmentation on CT

I trained a 2D U-Net to label each pixel of a chest CT slice as background, lung or infection.

## Why I did this

Measuring how much of the lung is affected by hand is slow. I wanted to learn how to work with CT, how a model can do this labelling and where it goes wrong.

## The data

The dataset has 20 chest CT scans with expert lung and infection masks. I split **by patient**: 14 for training, 2 for validation and 4 for testing.

## Preprocessing

CT is measured in Hounsfield units, where air is about -1000 and water is 0. Some scans here use these units and others were already scaled to 0-255, so I handle the two separately. For the first kind I keep the range -1250 to 250 to show lung detail. Every slice is resized to 256 x 256.

![Preprocessing and labels](images/preprocessing.png)

## Class imbalance

Infection covers far fewer pixels than background, so a model could ignore it and still get most pixels right.

![Class imbalance](images/class_balance.png)

## The model

The U-Net shrinks the image to understand *what* is in it, then enlarges it to say *where*. Skip connections keep the edges sharp. I used cross-entropy plus Dice loss for the lung and infection classes.

## Training

I trained for 15 epochs with a batch size of 16 and kept the best validation epoch. The training loss fell from 0.743 to 0.109. Validation Dice moved between about 0.72 and 0.86, which is unsteady because it comes from only 2 patients.

![Training loss](images/loss.png)

## Results on 4 test patients

**Dice** measures overlap between my prediction and the expert's mask, where 1 is perfect.

| Patient | Lung Dice | Infection Dice |
|---|---|---|
| 1 | 0.737 | 0.083 |
| 2 | 0.850 | 0.616 |
| 3 | 0.916 | 0.390 |
| 4 | 0.692 | 0.001 |
| **Mean** | **0.799** | **0.272** |

![Best and worst test patients](images/examples.png)

## What went wrong

- Infection segmentation is weak and varies greatly between patients.
- In the worst case, the model marked large areas of healthy lung as infected.
- It also marked some areas outside the body as lung.
- All 4 test patients had pre-scaled scans, which may partly explain the errors. I have not tested this.
- I planned a threshold baseline, but it only works on Hounsfield units, so it gave no result on these patients.

## Next steps

1. Bring all scans to the same intensity range.
2. Remove predictions outside the body.
3. Use cross-validation, so every patient is tested once.

## Run it

Open the notebook on Kaggle, add `andrewmvd/covid19-ct-scans`, turn on a GPU and run all cells.

## Data citation

COVID-19 CT Lung and Infection Segmentation Dataset (Ma et al., 2020), <https://zenodo.org/records/3757476>. The scans are not included.

This is a learning project, not a medical device.
