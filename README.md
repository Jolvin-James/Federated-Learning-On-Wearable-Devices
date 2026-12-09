# Federated Learning on Wearable Devices

A PyTorch study of human activity recognition from wearable inertial signals. The project compares a centralized 1D CNN with the same model trained using Federated Averaging (FedAvg) across **21 simulated clients**. After **15 rounds**, the federated model reached **89.01% accuracy** and **0.8903 weighted F1**, finishing **3.22 percentage points** below the centralized baseline in accuracy.

## Results

Both models were evaluated on the same **2,947 activity windows from nine subjects** excluded from model fitting. These are the metrics from the run saved in the repository.

| Training method | Accuracy | Weighted F1 | FedAvg rounds |
| --- | ---: | ---: | ---: |
| Centralized CNN | 92.23% | 0.9216 | — |
| Federated CNN | 89.01% | 0.8903 | 15 |

Sitting and standing had the lowest per-class F1 scores in the federated run (0.786 and 0.799). Walking and lying down both exceeded 0.97.

See the [comparison table](results/comparison_table.csv), [per-class report](results/federated_classification_report.csv), and [confusion matrix](results/federated_confusion_matrix_percent.png).

## How the experiment works

1. **Prepare the sensor data.** Load accelerometer and gyroscope windows from the UCI HAR dataset. Each CNN input has nine channels and 128 time steps. The model predicts six activities: walking, walking upstairs, walking downstairs, sitting, standing, and lying down.
2. **Partition by subject.** Use UCI HAR’s original split. Each of the 21 training subjects becomes one client with a local training and validation split. The remaining nine subjects form the shared evaluation set.
3. **Train the centralized baseline.** Pool clients’ training windows and labels, then train the 1D CNN on the combined data.
4. **Train with FedAvg.** In each round, the server sends the global model to a sample of clients. Those clients train locally for two epochs by default and return their model weights and sample counts. The server averages updates in proportion to each client’s sample count.
5. **Compare payloads.** The loopback TCP demo contrasts the centralized upload of sensor windows and labels with federated updates containing client IDs, weights, and sample counts. The packet inspection code records payload keys and sizes. See the [saved packet log](results/packet_analysis.csv).

### What the results establish

The experiment runs on one machine with simulated clients. Federated update messages omit raw sensor windows and labels, but preprocessing computes shared normalization statistics by pooling client training samples in the simulator. Packet inspection checks the form of the payload and does not establish differential privacy or secure aggregation.

The same nine-subject evaluation set is used to choose checkpoints and report final scores. Treat the saved metrics as a comparison within this experiment. A follow-up could select checkpoints on a separate validation split of training subjects and reserve the nine test subjects for a single final evaluation.

## Run locally

From the repository root, create a virtual environment, activate it, and install the dependencies:

```sh
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell (use in place of the line above)
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download **UCI HAR Dataset.zip** from the [UCI dataset page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Extract the dataset so that `train/` and `test/` sit directly under `data/UCI_HAR/`. Keep the text files and `Inertial Signals/` subdirectories in both splits.

```text
data/UCI_HAR/
├── train/
│   ├── X_train.txt
│   ├── y_train.txt
│   ├── subject_train.txt
│   └── Inertial Signals/
└── test/
    ├── X_test.txt
    ├── y_test.txt
    ├── subject_test.txt
    └── Inertial Signals/
```

```sh
python main.py --mode both --central-epochs 10 --rounds 15 --client-fraction 0.8 --local-epochs 2
```

Use `--mode centralized` or `--mode federated` to run one path. The script selects CUDA when available and otherwise runs on CPU. It writes training logs, plots, metrics, and checkpoints to `results/`, reusing the filenames of the checked-in run.

Run the existing payload tests without downloading UCI HAR:

```sh
python -m unittest discover -s tests
```

## Repository guide

| Path | Contents |
| --- | --- |
| [`main.py`](main.py) | Training, loopback TCP demonstration, and evaluation |
| [`src/data_loader.py`](src/data_loader.py) and [`src/partition.py`](src/partition.py) | Sensor window loading and subject-level partitioning |
| [`src/model.py`](src/model.py) | Shared 1D CNN |
| [`src/client.py`](src/client.py) and [`src/server.py`](src/server.py) | Local training, payload validation, and weighted FedAvg |
| [`results/`](results/) | Saved metrics, plots, and packet inspection logs |

**Dataset credit** · Reyes-Ortiz, Anguita, Ghio, Oneto, and Parra. *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository, 2013. [Dataset DOI](https://doi.org/10.24432/C54S4K).
