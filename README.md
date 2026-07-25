#ADS: Anomaly Detection for Space transientss
Ultra-Low Latency Level-1 Anomaly Trigger Pipeline

[![FPGA Synthesis](https://img.shields.io/badge/HLS-hls4ml-blue.svg)](https://github.com/fastmachinelearning/hls4ml)
[![Framework](https://img.shields.io/badge/DL-TensorFlow%20%2F%20Keras-orange.svg)](https://tensorflow.org)
[![Target Latency](https://img.shields.io/badge/Latency-%3C100%20ns-green.svg)](#)

An ultra-low latency, real-time Level-1 (L1) trigger pipeline for detecting transient astronomical anomalies in ZTF (Zwicky Transient Facility) light curve data. The pipeline employs a lightweight Autoencoder to perform reconstruction error-based anomaly detection, compiled directly to synthesizable C++ FPGA firmware using `hls4ml`.

---

##  System Architecture

The pipeline ingests raw ZTF light curves, aggregates statistical features, scales the input features, processes them through an Autoencoder on an FPGA, and triggers if the reconstruction Mean Squared Error (MSE) exceeds a predefined threshold.

```mermaid
graph TD
    A[ZTF Stream / ALeRCE API] -->|data_loader.py| B(ZTFLightCurve Features CSV)
    B -->|Feature Columns| C[StandardScaler]
    C -->|Scaled Features| D[Lightweight Autoencoder]
    D -->|Training & Weights| E[(Trained Model & Scaler)]
    E -->|hls_convert.py| F[hls4ml Compiler]
    F -->|C++ FPGA Firmware| G[FPGA / Level-1 Trigger]
    G -->|Compare Reconstruction MSE| H{Trigger Threshold}
    H -->|MSE > Threshold| I[ Trigger Alert - Anomaly Detected]
    H -->|MSE <= Threshold| J[Keep Event]
```

### Data Flow & Feature Extraction
We extract a 5-dimensional feature representation from ZTF light curves:
1. `mag_mean` (Mean magnitude)
2. `mag_std` (Standard deviation of magnitude)
3. `mag_min` (Minimum magnitude)
4. `mag_max` (Maximum magnitude)
5. `n_detections` (Number of detections)

---

##  Model Architecture

The anomaly detector is a **Lightweight Autoencoder** optimized for FPGA deployment:

| Layer Name | Type | Output Shape | Activation | Description |
| :--- | :--- | :---: | :---: | :--- |
| `enc_dense1` | Dense | `(None, 8)` | ReLU | Dimensionality expansion |
| `enc_bn` | Batch Normalization | `(None, 8)` | - | Input stabilization |
| `bottleneck` | Dense | `(None, 2)` | ReLU | Low-dimensional compression |
| `dec_dense1` | Dense | `(None, 8)` | ReLU | Dimensionality expansion |
| `output_reconstruction` | Dense | `(None, 5)` | Linear | Reconstructed input features |

Total trainable parameters: **151** (604 Bytes).

---

##  FPGA Synthesis & Precision Configuration

To achieve sub-microsecond latency, the model is compiled into C++ code using `hls4ml` targeting Xilinx UltraScale+ FPGAs:

* **Bit-width Precision**: `ap_fixed<16,6>` (16-bit total width, 6-bit integer part, 10-bit fractional part). This precision maximizes accuracy while minimizing resource utilization (DSPs, LUTs).
* **Latency Target**: `< 100 ns` at a clock frequency of `200 MHz`.
* **Initiation Interval (II)**: `1` (Allows processing a new event every clock cycle for fully pipelined execution).
* **Synthesizable Entry Point**: `hls_output/fpga_trigger_prj/firmware/myproject.cpp`
* **Configuration Parameters**: `hls_output/fpga_trigger_prj/firmware/parameters.h`

---

##  Evaluation & Performance Results

### Anomaly Reconstruction separation
Normal stars yield highly accurate reconstructions, leading to low MSE scores. When synthetic transient anomalies are injected (extreme flux fluctuations and sudden magnitude spikes/drops), the Autoencoder cannot reconstruct them accurately, leading to high MSE scores.

* **Normal Stars Mean MSE**: `0.4930`
* **Anomalous Events Mean MSE**: `283.3533`

### Visualizations

#### 1. Anomaly Score (MSE) Distribution
The plot below illustrates the separation between normal stars and injected anomalies. A threshold based on the 95th percentile of normal stars acts as our Level-1 trigger decision boundary.

![Anomaly Score Distribution](plots/anomaly_distribution.png)

#### 2. Level-1 Trigger ROC Curve
Our evaluation demonstrates excellent classification performance with an Area Under the Curve (AUC) of `1.0000`, confirming robust classification boundaries.

![Level-1 Trigger ROC Curve](plots/roc_curve.png)

---

##  Getting Started

### 1. Environment Setup
Create a virtual environment and install the required dependencies:
```bash
python3 -m venv cern-env
source cern-env/bin/activate
pip install -r requirements.txt
# Install tf-keras and hls4ml dependencies
```

### 2. Run Data Loading
Fetch baseline light curves from the ALeRCE API:
```bash
python src/data_loader.py
```

### 3. Run Training
Train the lightweight autoencoder and fit the standardizer:
```bash
python src/model.py
```

### 4. Compile to FPGA C++ Firmware
Convert the trained Keras model into C++ firmware using `hls4ml`:
```bash
python src/hls_convert.py
```

### 5. Interactive Demo & Plotting
Open and run all cells in the Jupyter notebook `notebooks/01_pipeline_demo.ipynb` to evaluate and visualize results.
