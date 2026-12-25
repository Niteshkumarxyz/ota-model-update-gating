# Replication package: multi-criteria gating of federated over-the-air model updates

Article: "What accuracy-only release gates miss: statistically grounded multi-criteria gating of federated
over-the-air model updates for software-defined vehicles".
Authors: Nitesh Kumar and Vikash Kumar.
Corresponding author: Nitesh Kumar, Amity Institute of Information Technology, Amity University Patna, Patna, Bihar, India.

Every number, table and figure in the manuscript can be recomputed from this package. Run all commands from this folder.

**First unpack the archives `runs/runs_part1.zip` to `runs/runs_part5.zip` in this folder** (they create `runs/gtsrb/` and `runs/itsc/`), and create
an empty folder `figures/`.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | data preparation, federated training with fault injection (`fl2.py`, `queue_runner.py`), release gates and policy replay (`gates.py`), fleet simulation (`rollout.py`), numbers, tables and figures |
| `esp32/` | firmware of the update agent for the ESP32-S3 (`SafetyGatedOTA_v2/`), release builder, image-set builder, release server, device image indices |
| `runs/` | zip archives with the outputs of all 174 stored models (the 168 release candidates and the six round-0 models of the 36 runs) on the gate set and test set (`*.npz`) and training histories (`*_history.json`) |
| `results/` | gate decisions of all policies, fleet simulation results, numbers used in the paper, and `number_checks.txt`, the output of `code/check_numbers.py` |
| `device/esp32_log.txt` | complete log of the device experiment (5 repetitions of 9 releases) |
| `data/` | split and leakage summaries; the image arrays are rebuilt by the preparation scripts |

Model weights are not included; `fl2.py` regenerates them.

## Data sources (put the downloads into `raw/`)

* German Traffic Sign Recognition Benchmark: `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`,
  `GTSRB_Final_Test_GT.zip`.
* CIFAR-10, python version: `cifar-10-python.tar.gz`.
* Indian traffic signs: `Indian-Traffic-Sign-Classification.zip` from the Hugging Face dataset repository
  `kannanwisen/Indian-Traffic-Sign-Classification`, revision `89ba50c970706109f500449354c142cd28da6a6b`.

## Steps

```
python code/prep_sources.py
python code/prep_itsc.py raw/Indian-Traffic-Sign-Classification.zip data/itsc32.npz
python code/prep_data.py
python code/prep_itsc_split.py
python code/itsc_leakage.py
python code/queue_runner.py gtsrb 0,1,2 runs/gtsrb     # several hours on two CPU cores; run two copies in parallel
python code/queue_runner.py itsc 0,1,2 runs/itsc
python code/gates.py runs/gtsrb gtsrb 0,1,2 results/gates_gtsrb.json
python code/gates.py runs/itsc itsc 0,1,2 results/gates_itsc.json
python code/rollout.py runs/gtsrb gtsrb 0,1,2 results/rollout_gtsrb.json
python code/rollout.py runs/itsc itsc 0,1,2 results/rollout_itsc.json
python code/analysis.py && python code/make_tables.py
python code/fig_pipeline.py && python code/fig_results.py
python code/device_analysis.py device/esp32_log.txt results/device.json
python code/check_numbers.py      # checks every number stated in the manuscript
```

The analysis steps (`gates.py` onwards) run on the included `runs/` folder without retraining.

## Device experiment

1. Copy `esp32/SafetyGatedOTA_v2/config_template.h` to `config.h` and enter the Wi-Fi name, password and laptop IP.
2. Build the releases: `python esp32/make_releases_v2.py --A <round-15 model> --B <round-20 model> --C <shift round-25 model>
   --T <targeted round-25 model> --D <fault-free round-40 model> --out esp32/www` (seed 0 of dataset A).
3. Serve `esp32/www` with `python esp32/ota_server.py` (port 8765), upload the sketch with the Arduino IDE (board "ESP32S3 Dev Module"),
   and collect `esp32_log.txt`.

Software used: Python 3.11, PyTorch 2 (CPU), NumPy, SciPy, Pillow, Matplotlib; Arduino IDE 2 with the ESP32 core 3.x
(ESP-IDF 5.5.5 reported by the board).

## Licence

The code, firmware and generated results are released under the MIT License (see `LICENSE`). The licence does not cover
the manuscript figures or the third-party datasets, which keep their own terms (GTSRB, CIFAR-10; Indian traffic signs: CC BY 4.0).
Images from the datasets that are embedded in `esp32/` for the device test remain under the terms of their datasets.
