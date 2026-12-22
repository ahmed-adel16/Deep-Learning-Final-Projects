# Detecting AI-generated answers

Alexandria National University | Deep Learning | Final Project 2

Compare RNN, LSTM, BERT and RoBERTa on original and preprocessed English HC3 text. All models use the same question-based split and threshold of 0.5 for the AI class. Predictions are estimates, never proof of authorship.

## Run locally

Work from the Project2 folder. Install requirements into the Python environment used by your notebooks. For GPU training install a compatible CUDA-enabled version of PyTorch first.

Commands:

    python -m pip install -r requirements.txt
    python -m jupyter lab

1. Open 01_Start_here.ipynb to prepare HC3 and run recurrent training.
2. Run 02_Transformers.ipynb on a CUDA GPU for BERT and RoBERTa. The run downloads pretrained base weights and tokenizers.
3. Run 03_Results_and_inference.ipynb after training. It chooses checkpoints using validation accuracy and evaluates all four architectures on raw and clean text. The complete logs contain 96 epochs and scores.csv contains eight rows.

The data preparation script builds the same split with seed 42. Keep the prepared split files, JSONL data and matching vocabularies together. Do not select new hyperparameters after looking at test results.

## Local demo

First, download both selected checkpoint archives from REFERENCES.txt and extract them into files/training. Keep the included runs folder structure. Run python prepare.py if the dataset and NLTK resources have not been prepared. Then run:

    python app.py

Open http://127.0.0.1:5051, enter an English answer and choose the model and text version. The first prediction from a transformer may take longer while weights are loaded.

## Project files

- The three notebooks contain the project walkthrough.
- prepare.py prepares English HC3.
- models.py trains and restores the models. predict(text, file) returns a class and AI probability.
- evaluate.py saves the evaluation metrics, predictions and figures.
- [files/Report.pdf](files/Report.pdf) is the final technical report.
- files/dataset contains split IDs and the local prepared data.
- files/training contains epoch logs, curves, vocabularies and tokenizers. Checkpoint weights are stored locally in runs. The downloadable archives contain inference weights and configuration only. Train with a fresh runs folder to reproduce all optimizer states.
- files/evaluation contains test results and error analysis.

See REFERENCES.txt for model IDs, the dataset and checkpoint instructions.
