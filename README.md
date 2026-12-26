# CT Lung and Infection Segmentation

I trained a 2D U-Net to mark the lungs and COVID-19 infection on chest CT.

## Preprocessing

I window the CT values, resize the slices to 256 x 256 and split the 20 patients into 14 for training, 2 for validation and 4 for testing.

![Preprocessing](images/preprocessing.png)

![Class imbalance](images/class_balance.png)

## Results

![Training loss](images/loss.png)

| 4 test patients | Mean Dice |
|---|---|
| Lung | 0.799 |
| Infection | 0.272 |

![Best and worst test patients](images/examples.png)

## What went wrong

Infection segmentation is weak (Dice from 0.001 to 0.616), and the model marks some areas outside the body as lung. The scans come in two intensity formats and all my test patients were of one format, which may be part of the reason. My planned threshold baseline could not run on that format.

## Next steps

Use one intensity range for all scans, remove predictions outside the body and use cross-validation.

## Run it

Open `ct-lung-infection-segmentation.ipynb` on Kaggle, add `andrewmvd/covid19-ct-scans`, turn on a GPU and run all cells.

## Data

COVID-19 CT Lung and Infection Segmentation Dataset (Ma et al., 2020), <https://zenodo.org/records/3757476>. The data is not included. Not a medical device.
