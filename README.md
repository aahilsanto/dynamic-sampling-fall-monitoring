# Dynamic Sampling Rate Adaptation for Fall Monitoring

## 1. Project Overview

Wearable fall-monitoring systems use inertial sensors to identify falls and activities of daily living (ADL). Continuously collecting sensor data at a high sampling rate can produce a large amount of data, including during periods of low movement.

This project investigates **dynamic sampling rate adaptation** for wearable fall monitoring. It compares conventional fixed 10 Hz sampling with an acceleration-change-based adaptive policy that selects among 10 Hz, 50 Hz, and 200 Hz.

The objective is to examine the trade-off between recording-level fall-classification performance and the number of sensor samples retained.

> **Research scope:** The experiments use offline replay of previously recorded SisFall signals. The adaptive controller does not physically switch a sensor's sampling rate, and this study does not directly measure power consumption or battery savings.

## 2. Project Objectives

- Process inertial sensor recordings for fall monitoring.
- Calculate acceleration magnitude and identify changes in movement.
- Simulate adaptive sampling based on movement intensity.
- Extract statistical features from sampled sensor signals.
- Classify recordings as fall or ADL using a Random Forest model.
- Compare adaptive sampling with fixed 10 Hz sampling.
- Evaluate classification performance and sample-count reduction.

## 3. System Workflow
![System architecture](Outputs/image.png)

The project follows these main stages:

1. Load the SisFall sensor recordings.
2. Preprocess the nine-channel sensor data.
3. Calculate sensor magnitudes.
4. Apply either fixed 10 Hz sampling or the Adaptive v2 policy.
5. Extract statistical features from the sampled signals.
6. Train and evaluate a Random Forest classifier.
7. Compare classification metrics and sample-count reduction.

## 4. Dataset Description

**Dataset:** SisFall

The study uses a subset of the SisFall dataset containing recordings from 24 subjects:

- Subjects: SA01–SA23 and SE06
- Total recordings: 3,691
- Fall-labelled recordings: 1,798
- Activities of Daily Living (ADL): 1,893
- Original sampling frequency used in the experiment: 200 Hz
- Sensor channels: 9

### Sensor configuration

| Sensor | Measurements |
|---|---|
| ADXL345 accelerometer | X, Y and Z axes |
| ITG3200 gyroscope | X, Y and Z axes |
| MMA8451Q accelerometer | X, Y and Z axes |

The dataset is **not included** in this repository. Users must obtain it from the dataset provider and follow the applicable dataset terms.

<<<<<<< HEAD
**Dataset paper:** A. Sucerquia, J. D. López, and J. F. Vargas-Bonilla, “SisFall: A fall and movement dataset,” *Sensors*, vol. 17, no. 1, Art. no. 198, 2017.  
https://doi.org/10.3390/s17010198
=======
- Fall activities
- Activities of Daily Living (ADL)


**Dataset location:** Not included in this public repository. Follow the dataset download instructions before running the notebook.
>>>>>>> 15be8e4b36cb2245e003dffca854f0f25e094e80

## 5. Technologies Used

| Category | Technology |
|---|---|
| Programming language | Python |
| Development environment | Google Colab / Jupyter Notebook |
| Numerical processing | NumPy |
| Data handling | Pandas |
| Visualization | Matplotlib |
<<<<<<< HEAD
| Machine learning | Scikit-learn |
| Statistical testing | SciPy |
| Dataset | SisFall |
| Version control | Git and GitHub |
=======
| Version Control | Git and GitHub |
>>>>>>> 15be8e4b36cb2245e003dffca854f0f25e094e80

## 6. Sampling Methods

### 6.1 Fixed 10 Hz Sampling

The original recordings are treated as 200 Hz signals. Fixed 10 Hz sampling retains one sample for every 20 original samples.

The theoretical sample-count reduction is 95%.

### 6.2 Adaptive v2 Sampling

Adaptive v2 selects among three sampling rates:

| Movement condition | Selected sampling rate |
|---|---:|
| Low activity | 10 Hz |
| Moderate activity | 50 Hz |
| High activity | 200 Hz |

The controller uses acceleration-magnitude changes, exponential moving average smoothing, thresholds, and hold durations to determine the sampling rate.

The experiment generates selected sample indices by replaying the original 200 Hz recordings. It is therefore a software-based simulation of adaptive sampling.

## 7. Feature Extraction and Classification

Twelve statistical features are extracted from each sampled recording. For each of the three sensor magnitudes, the features are:

- Mean
- Standard deviation
- Minimum
- Maximum

A Random Forest classifier is used to classify each recording as **fall** or **ADL**.

Main classifier configuration:

- Number of trees: 300
- Class weights: Balanced
- Random seed: 42

### Evaluation strategy

The study uses **24-fold Leave-One-Subject-Out (LOSO) cross-validation**. In each fold, recordings from 23 subjects are used for training and the remaining subject is used for testing. Each of the 24 subjects is held out once.

## 8. Experimental Results

### 8.1 Pooled Classification Performance

| Metric | Fixed 10 Hz | Adaptive v2 |
|---|---:|---:|
| Accuracy | 92.41% | 95.26% |
| Fall precision | 90.94% | 94.96% |
| Fall recall | 93.77% | 95.33% |
| Fall F1-score | 92.33% | 95.14% |

### 8.2 Mean Performance Across Held-Out Subjects

| Metric | Fixed 10 Hz | Adaptive v2 |
|---|---:|---:|
| Mean accuracy | 92.42% | 95.27% |
| Mean precision | 91.35% | 95.13% |
| Mean fall recall | 93.77% | 95.33% |
| Mean F1-score | 92.39% | 95.10% |

### 8.3 Sample-Count Reduction

<<<<<<< HEAD
| Measure | Fixed 10 Hz | Adaptive v2 |
|---|---:|---:|
| Overall sample-count reduction | 95.00% | 75.68% |

Adaptive v2 retains more samples than fixed 10 Hz sampling while achieving higher classification metrics in this experiment. Sample-count reduction is used as an indicator of sampling efficiency; it is **not a direct measurement of energy consumption**.

### 8.4 Result Figures
=======
>>>>>>> 15be8e4b36cb2245e003dffca854f0f25e094e80

The following figures are included in this repository:

![Pooled confusion matrices](Outputs/image-1.png)

![Pooled classification performance](Outputs/image-2.png)

![Subject-wise performance](Outputs/image-3.png)

![Sample-count reduction](Outputs/image-4.png)

![Adaptive sampling example](Outputs/image-5.png)

## 9. Repository Structure

```text
dynamic-sampling-fall-monitoring/
│
├── Code/
│   ├── adaptive_fall_detection.py
│   └── ieee_conference_paper.ipynb
│
├── Outputs/
│   ├── image.png
│   ├── image-1.png
│   ├── image-2.png
│   ├── image-3.png
│   ├── image-4.png
│   └── image-5.png
│
├── LICENSE
└── README.md
```

The notebook contains the implementation and experimental analysis. The image files are used for the system architecture and result visualizations. The dataset itself is not stored in this repository.


## 10. Limitations

<<<<<<< HEAD
- The evaluation uses a subset of one public dataset, SisFall.
- Adaptive v2 parameters were initially selected using four subjects (SA01–SA04), who are also included in the final evaluation. This may introduce parameter-selection bias.
- The classifier performs recording-level classification; continuous real-time fall detection and detection latency are not evaluated.
- The controller uses fixed thresholds and hold durations.
- The adaptive sampling policy has not been implemented on physical sensor hardware.
- Actual power consumption, energy consumption, and battery life have not been measured.
- Further validation using independent datasets and physical hardware is required.

## 11. Future Work

- Validate the approach using additional fall-monitoring datasets.
- Investigate the sensitivity of the controller to its thresholds and hold durations.
- Evaluate continuous or real-time fall detection and detection latency.
- Implement adaptive sampling on wearable sensor hardware.
- Measure actual power consumption and battery performance.

## 12. Team Details

**Project title:** Dynamic Sampling Rate Adaptation for Fall Monitoring: A Comparative Study Against Fixed Low-Rate Sampling

**Institution:** Saveetha Engineering College, Chennai  
**Department:** Computer Science and Engineering

**Team members:**
- P Sankar
- Hemavathy P
- S Sathish Babu
- Ahil Santo A
- Dhanussh Elango
- Pravish J

## 13. References
=======

## 11. References
>>>>>>> 15be8e4b36cb2245e003dffca854f0f25e094e80

1. A. Sucerquia, J. D. López, and J. F. Vargas-Bonilla, “SisFall: A fall and movement dataset,” *Sensors*, vol. 17, no. 1, Art. no. 198, 2017. https://doi.org/10.3390/s17010198
2. J. A. Santoyo-Ramón, E. Casilari, and J. M. Cano-García, “A study of the influence of the sensor sampling frequency on the performance of wearable fall detectors,” *Measurement*, vol. 193, Art. no. 110945, 2022. https://doi.org/10.1016/j.measurement.2022.110945
3. K.-C. Liu, C.-Y. Hsieh, S. J. Hsu, and C.-T. Chan, “Impact of sampling rate on wearable-based fall detection systems based on machine learning models,” *IEEE Sensors Journal*, vol. 18, no. 23, pp. 9882–9890, 2018. https://doi.org/10.1109/JSEN.2018.2872835
4. T. Nguyen Gia et al., “Energy efficient wearable sensor node for IoT-based fall detection systems,” *Microprocessors and Microsystems*, vol. 56, pp. 34–46, 2018. https://doi.org/10.1016/j.micpro.2017.10.014
5. L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. https://doi.org/10.1023/A:1010933404324

<<<<<<< HEAD
## 14. License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. See the `LICENSE` file for the complete license text.
=======
>>>>>>> 15be8e4b36cb2245e003dffca854f0f25e094e80
