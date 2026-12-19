# Flower classification across 104 species

Alexandria National University | Deep Learning | Final Project 1

**Team** — Add member names, student IDs, department and TA before submission.

We compare a custom CNN trained from scratch, three ImageNet-pretrained CNNs
(VGG11, ResNet18 and GoogLeNet) and zero-shot Qwen-VL. We also test whether
averaging the four CNN probability vectors improves on the strongest individual CNN.

**Status** — Data preparation is complete. Full training and evaluation are pending.
Methodology_Draft.pdf describes the design. The final report will follow evaluation.

## Local setup

1. Open the project root in VS Code with the Jupyter extension or an existing Jupyter installation.
2. Create a Python environment and select it as the notebook kernel. The dependency versions
   in [requirements.txt](requirements.txt) come from Python 3.13.3. For GPU training,
   install matching CUDA builds of torch and torchvision first.
3. Run the following commands in the selected environment.

```sh
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For NVIDIA GPU training, confirm the second value is True. The first full run
needs internet access for model downloads. Allow about 2 GB for CNN checkpoints
plus separate space for the dataset, pretrained weights and Qwen model cache.

## Data and splits

Download the course dataset from [REFERENCES.txt](REFERENCES.txt). Place
DL_Final_Project.zip in the project root for notebook extraction or provide
the extracted files in this layout.

```text
Data/
  Classes.txt
  train/<class ID>/*.png
  test/<class ID>/*.png
```

The 104 labels range from 0 to 103. The stratified split uses seed 42.
Keep the same split and class mapping for every experiment.

| Subset | Images | Purpose |
| --- | ---: | --- |
| Training | 10,202 | Fit CNN weights |
| Validation | 2,551 | Select checkpoints, settings and the Qwen prompt |
| Test | 3,712 | Compare the final models once |

## Notebook order

1. [Data preparation](01_Data.ipynb) generates classes.csv, train.csv, validation.csv,
   samples.png and distribution.png. CNN inputs are resized to 224 by 224.
   Random augmentation applies only to training images.
2. [CNN experiments](02_CNNs.ipynb) defaults to a practice pass. For full training,
   set RUN_FULL to True and run all cells. The 24 trials compare augmentation,
   frozen backbones, fine-tuning, learning rates and dropout. Each trial saves
   three epoch checkpoints. Run the summary cell to create history.csv and best.csv.
   Restore RUN_FULL to False before saving. Use a fresh runs/ directory if changing the design.
3. [Evaluation](03_Evaluation.ipynb) requires the training summaries and selected
   checkpoints in runs/. It compares two Qwen prompts on validation data, then
   evaluates all five models and the ensemble on the held-out test set.
   Reuse cached Qwen CSVs only with the same model, prompts and data split.

## Results and submission

The evaluation writes results.csv with accuracy, macro F1 and inference time.
Invalid Qwen responses count as errors and are tracked separately. Review the
confusion matrices, example predictions and training curves when interpreting results.

The last evaluation cell calls [report.py](report.py) to generate Report.pdf.
Add team details, hardware, observed errors and limitations before submission.
Include the experiment logs, figures and final report in the repository.
Keep images from the source dataset and checkpoint weights outside Git.
Add the checkpoint download link to REFERENCES.txt and verify instructor access.
