# AI-Based District-Wise High-Yielding Paddy Variety Adoption Forecasting Using ANN, AIS and PSO

## Project Overview

The AI-Based District-Wise High-Yielding Paddy Variety Adoption Forecasting project is a machine learning and deep learning framework designed to analyze historical agricultural adoption patterns and forecast the percentage of area under High-Yielding Varieties (HYV) of paddy across different districts of Punjab, India.

The project integrates Artificial Neural Networks (ANN), Artificial Immune Systems (AIS), and Particle Swarm Optimization (PSO) to develop and compare predictive models for agricultural adoption forecasting.

Using historical agricultural data from 1976 to 2022, the system generates district-wise adoption forecasts for the period 2023–2030.

The framework can support agricultural research, historical trend analysis, agricultural development planning, and the identification of districts with potential adoption gaps.

---

## Project Visualization

![Model Accuracy Graph](accuracy_graph.png)

The accuracy graph represents the predictive performance of the Artificial Neural Network model.

Accuracy is defined as the percentage of predictions falling within five percentage points of the actual adoption percentage.

---

## Table of Contents

- Project Overview
- Problem Statement
- Project Objectives
- Dataset Description
- Key Features
- System Architecture
- Technologies Used
- Data Preprocessing
- Feature Engineering
- Artificial Neural Network
- Artificial Immune System
- Particle Swarm Optimization
- Mathematical Formulations
- Model Training
- Performance Evaluation
- Future Forecasting
- Agricultural Adoption Gap Analysis
- Project Structure
- Installation
- Execution Instructions
- Generated Output Files
- Applications
- Research Contributions
- Limitations
- Future Enhancements
- Conclusion

---

## Problem Statement

High-Yielding Varieties of paddy have contributed significantly to agricultural development and food production in India.

However, the adoption of these varieties can differ across districts due to factors such as agricultural infrastructure, irrigation facilities, technological awareness, environmental conditions, and resource availability.

Traditional agricultural analysis primarily focuses on historical statistical records and may not provide automated predictive insights into future adoption patterns.

This project addresses the problem by developing an AI-based forecasting framework capable of:

- Analyzing historical district-wise HYV paddy adoption.
- Identifying long-term agricultural adoption patterns.
- Predicting future adoption percentages.
- Comparing conventional and optimized deep learning models.
- Identifying potential agricultural adoption gaps.
- Supporting data-driven agricultural planning.

---

## Project Objectives

1. Analyze historical HYV paddy adoption data from 1976 to 2022.
2. Develop an Artificial Neural Network for adoption forecasting.
3. Implement Artificial Immune System-based hyperparameter optimization.
4. Implement Particle Swarm Optimization-based hyperparameter optimization.
5. Compare ANN, AIS-ANN, PSO-ANN, and persistence baseline performance.
6. Generate district-wise adoption forecasts from 2023 to 2030.
7. Identify districts with potential adoption gaps.
8. Generate comprehensive agricultural data visualizations.
9. Evaluate predictive performance using regression metrics.
10. Export trained models in H5, PKL, YAML, and JSON formats.
11. Support agricultural research and data-driven decision-making.

---

## Dataset Description

### Dataset Name

Percentage of Area Under HYV of Paddy to Total Cropped Area

### Dataset File

`PercentageofAreaUnderHYVofPaddytoTotalCropped.csv`

### Dataset Information

| Attribute | Description |
|---|---|
| Geographical Region | Punjab, India |
| Dataset Type | Historical Agricultural Time Series |
| Starting Year | 1976 |
| Ending Year | 2022 |
| Historical Duration | 47 Years |
| Number of Districts | 22 |
| Original Rows | 23 |
| Original Columns | 48 |
| Target Variable | HYV Paddy Adoption Percentage |
| Forecast Period | 2023–2030 |
| Problem Type | Regression and Time Series Forecasting |
| Data Format | CSV |

The original dataset contains district-wise annual agricultural observations and a Punjab-level aggregate row.

The aggregate row is excluded from district-level model training to avoid mixing state-level and district-level observations.

### Districts Included

- Amritsar
- Barnala
- Bathinda
- Faridkot
- Fatehgarh Sahib
- Fazilka
- Ferozepur
- Gurdaspur
- Hoshiarpur
- Jalandhar
- Kapurthala
- Ludhiana
- Mansa
- Moga
- Pathankot
- Patiala
- Rupnagar
- Sangrur
- SAS Nagar
- SBS Nagar
- Sri Muktsar Sahib
- Tarn Taran

---

## Key Features

- AI-based agricultural adoption forecasting
- Artificial Neural Network regression
- Artificial Immune System optimization
- Particle Swarm Optimization
- Historical agricultural trend analysis
- District-wise adoption prediction
- Automated data preprocessing
- Missing value handling
- Invalid percentage detection
- Time series feature engineering
- Chronological dataset splitting
- Automated hyperparameter optimization
- Persistence baseline comparison
- Recursive multi-year forecasting
- Agricultural adoption gap analysis
- Correlation heatmap generation
- Optimization convergence analysis
- District-wise performance evaluation
- Automated CSV report generation
- Trained model serialization
- High-resolution graphical visualizations

---

## System Architecture

```mermaid
flowchart TD
    A[Historical HYV Paddy Dataset] --> B[Data Collection]
    B --> C[Data Cleaning]
    C --> D[Missing and Invalid Value Handling]
    D --> E[Time Series Feature Engineering]
    E --> F[Chronological Data Splitting]
    F --> G[Feature Scaling and District Encoding]

    G --> H[Conventional ANN]
    G --> I[Artificial Immune System]
    G --> J[Particle Swarm Optimization]
    G --> K[Persistence Baseline]

    I --> L[AIS Optimized ANN]
    J --> M[PSO Optimized ANN]

    H --> N[Model Evaluation]
    L --> N
    M --> N
    K --> N

    N --> O[Performance Comparison]
    O --> P[Future Adoption Forecasting]
    P --> Q[District Wise Adoption Gap Analysis]
    Q --> R[Graphs and CSV Reports]
    R --> S[Model Export]
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core Programming Language |
| TensorFlow | Deep Learning Framework |
| Keras | Neural Network Development |
| NumPy | Numerical Computation |
| Pandas | Data Processing and Analysis |
| Scikit-learn | Preprocessing and Evaluation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Joblib | Preprocessor and Metadata Serialization |
| PyYAML | Configuration Management |
| H5Py | HDF5 Model Storage |
| JSON | Model Architecture and Metadata |
| Jupyter Notebook | Development Environment |
| Artificial Immune System | Hyperparameter Optimization |
| Particle Swarm Optimization | Swarm-Based Optimization |

---

## Data Preprocessing

Data preprocessing prepares the historical agricultural dataset for machine learning and deep learning operations.

### Preprocessing Operations

- Load the historical CSV dataset.
- Standardize column names.
- Convert annual observations into numerical values.
- Remove the Punjab aggregate row.
- Convert wide-format data into long-format time series data.
- Sort observations according to district and year.
- Identify invalid percentage values.
- Treat values outside the range of 0–100 as missing.
- Preserve missing observations instead of replacing them with zero.
- Remove incomplete training observations.
- Generate historical lag features.
- Apply numerical feature standardization.
- Perform district-wise categorical encoding.

### Original Dataset Format

| District | 2022 | 2021 | 2020 | ... | 1976 |
|---|---|---|---|---|---|
| District A | Value | Value | Value | ... | Value |
| District B | Value | Value | Value | ... | Value |

### Transformed Dataset Format

| District | Year | HYV_Percentage |
|---|---|---|
| District A | 1976 | Historical Value |
| District A | 1977 | Historical Value |
| District B | 1976 | Historical Value |

The above tables illustrate the dataset transformation rather than actual agricultural observations.

---

## Feature Engineering

Feature engineering transforms historical observations into meaningful predictive variables.

| Feature | Description |
|---|---|
| District | District identification |
| Year | Observation year |
| Lag_1 | Adoption percentage from the previous year |
| Lag_2 | Adoption percentage from two years earlier |
| Lag_3 | Adoption percentage from three years earlier |
| Rolling_Mean_3 | Mean adoption over the previous three years |
| Rolling_Std_3 | Standard deviation over the previous three years |
| Previous_Growth | Difference between the previous two annual observations |

### Lag Feature

```math
Lag_k(t) = Y_{t-k}
```

### Rolling Mean

```math
RM_t = \frac{Y_{t-1}+Y_{t-2}+Y_{t-3}}{3}
```

### Rolling Standard Deviation

```math
RS_t =
\sqrt{
\frac{1}{3}
\sum_{i=1}^{3}(Y_{t-i}-RM_t)^2
}
```

### Previous Growth

```math
G_t = Y_{t-1}-Y_{t-2}
```

Only previous-year observations are used to construct predictive lag and rolling features, preventing direct leakage of the current target value.

---

## Dataset Splitting

The dataset is divided chronologically to preserve its temporal structure.

| Dataset | Period | Purpose |
|---|---|---|
| Training | Up to 2014 | Model Learning |
| Validation | 2015–2018 | Hyperparameter Optimization |
| Testing | 2019–2022 | Independent Model Evaluation |
| Forecasting | 2023–2030 | Future Adoption Estimation |

Random splitting is avoided because it may introduce temporal information leakage.

The numerical scaler and categorical encoder are fitted only on the training dataset.

---

## Artificial Neural Network

An Artificial Neural Network is a computational model inspired by biological neural networks.

In this project, the ANN learns nonlinear relationships between historical agricultural adoption percentages, district information, and temporal features.

### Neural Network Architecture

```mermaid
flowchart TD
    A[Input Features] --> B[Input Layer]
    B --> C[Dense Hidden Layer 1]
    C --> D[Dropout Layer]
    D --> E[Dense Hidden Layer 2]
    E --> F[Dropout Layer]
    F --> G[Dense Hidden Layer 3]
    G --> H[Sigmoid Output Layer]
    H --> I[Predicted HYV Percentage]
```

### Model Components

| Component | Description |
|---|---|
| Input Layer | Encoded Agricultural Features |
| Hidden Layers | Fully Connected Dense Layers |
| Hidden Activation | ReLU |
| Output Activation | Sigmoid |
| Optimizer | Adam |
| Loss Function | Mean Squared Error |
| Regularization | L2 Regularization |
| Overfitting Control | Dropout and Early Stopping |
| Output Range | 0–100 Percent |

### ReLU Activation Function

```math
ReLU(x)=\max(0,x)
```

### Sigmoid Activation Function

```math
\sigma(x)=\frac{1}{1+e^{-x}}
```

The target values are scaled to the range of 0–1 during model training.

The predicted values are multiplied by 100 to obtain agricultural adoption percentages.

---

## Artificial Immune System

Artificial Immune System is a bio-inspired optimization technique based on the learning, adaptation, selection, and memory mechanisms of biological immune systems.

This project implements the Clonal Selection Algorithm to optimize ANN hyperparameters.

### AIS Workflow

```mermaid
flowchart TD
    A[Initialize Antibody Population] --> B[Decode ANN Hyperparameters]
    B --> C[Train Candidate Neural Networks]
    C --> D[Evaluate Validation RMSE]
    D --> E[Calculate Antibody Affinity]
    E --> F[Select High Affinity Antibodies]
    F --> G[Clone Selected Antibodies]
    G --> H[Affinity Based Hypermutation]
    H --> I[Evaluate Mutated Clones]
    I --> J[Update Immune Memory]
    J --> K[Maintain Population Diversity]
    K --> L{Maximum Generations Reached?}
    L -->|No| B
    L -->|Yes| M[Best Hyperparameters]
    M --> N[Train Final AIS ANN]
```

### AIS Operations

- Antibody population initialization
- Fitness evaluation
- Affinity calculation
- High-affinity antibody selection
- Antibody cloning
- Affinity-based hypermutation
- Immune memory preservation
- Population diversity maintenance
- Random antibody replacement
- Best solution selection

### AIS Fitness Function

The optimization objective is to minimize validation RMSE.

```math
Fitness(x)=RMSE_{validation}
```

### Antibody Affinity

```math
Affinity(x)=\frac{1}{1+Fitness(x)}
```

Higher affinity represents a lower validation prediction error.

### AIS Hyperparameters

| Parameter | Value |
|---|---|
| Population Size | 8 |
| Number of Generations | 6 |
| Selected Antibodies | 3 |
| Base Clones per Antibody | 3 |
| Random Replacements | 2 |
| Search Epochs | 60 |
| Maximum Final Training Epochs | 300 |
| Fitness Function | Validation RMSE |
| Optimization Method | Clonal Selection |

### AIS Model Visualization

![AIS Accuracy Graph](ais_accuracy_graph.png)

### AIS Optimization Convergence

![AIS Convergence Graph](ais_convergence_graph.png)

### AIS Antibody Affinity

![AIS Affinity Graph](ais_affinity_graph.png)

---

## Particle Swarm Optimization

Particle Swarm Optimization is a population-based optimization algorithm inspired by the collective movement of bird flocks and fish schools.

In this project, each particle represents a possible ANN hyperparameter configuration.

Particles update their positions based on their individual best solutions and the global best solution discovered by the swarm.

### PSO Workflow

```mermaid
flowchart TD
    A[Initialize Particle Swarm] --> B[Initialize Particle Velocities]
    B --> C[Decode ANN Hyperparameters]
    C --> D[Train Candidate Neural Networks]
    D --> E[Calculate Validation RMSE]
    E --> F[Update Personal Best]
    F --> G[Update Global Best]
    G --> H[Update Particle Velocity]
    H --> I[Update Particle Position]
    I --> J{Maximum Iterations Reached?}
    J -->|No| C
    J -->|Yes| K[Optimal Hyperparameters]
    K --> L[Train Final PSO ANN]
```

### Velocity Update Equation

```math
v_i^{t+1}
=
wv_i^t
+
c_1r_1(p_i-x_i^t)
+
c_2r_2(g-x_i^t)
```

### Position Update Equation

```math
x_i^{t+1}=x_i^t+v_i^{t+1}
```

### Adaptive Inertia Weight

```math
w(t)=w_{max}-
(w_{max}-w_{min})
\frac{t}{T-1}
```

### Mathematical Parameters

| Symbol | Description |
|---|---|
| x | Particle Position |
| v | Particle Velocity |
| p | Personal Best Position |
| g | Global Best Position |
| w | Inertia Weight |
| c1 | Cognitive Coefficient |
| c2 | Social Coefficient |
| r1, r2 | Random Numbers Between 0 and 1 |
| T | Maximum Number of Iterations |

### PSO Configuration

| Parameter | Value |
|---|---|
| Number of Particles | 10 |
| Number of Iterations | 9 |
| Maximum Inertia Weight | 0.9 |
| Minimum Inertia Weight | 0.4 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Search Dimensions | 7 |
| Search Epochs | 60 |
| Maximum Final Training Epochs | 300 |
| Fitness Function | Validation RMSE |

### PSO Model Visualization

![PSO Accuracy Graph](pso_accuracy_graph.png)

### PSO Optimization Convergence

![PSO Convergence Graph](pso_convergence_graph.png)

### PSO Swarm Diversity

![PSO Swarm Diversity](pso_swarm_diversity_graph.png)

---

## Hyperparameter Optimization Search Space

Both AIS and PSO optimize the following ANN hyperparameters.

| Hyperparameter | Minimum | Maximum |
|---|---:|---:|
| Hidden Layer 1 Neurons | 32 | 192 |
| Hidden Layer 2 Neurons | 16 | 128 |
| Hidden Layer 3 Neurons | 8 | 64 |
| Learning Rate | 0.0001 | 0.01 |
| Dropout Rate | 0.0 | 0.40 |
| Batch Size | 8 | 64 |
| L2 Regularization | 0.000001 | 0.01 |

Available batch sizes are:

- 8
- 16
- 32
- 64

The optimization algorithms select hyperparameter configurations based on validation prediction performance.

The testing dataset is not used during hyperparameter selection.

---

## Model Training

The project trains three independent neural network models.

### Model 1: Conventional ANN

The conventional ANN serves as the primary deep learning model.

It learns historical agricultural adoption patterns using a predefined neural network architecture.

### Model 2: AIS-Optimized ANN

The Artificial Immune System searches for suitable neural network hyperparameters through antibody selection, cloning, mutation, and immune memory mechanisms.

### Model 3: PSO-Optimized ANN

Particle Swarm Optimization searches for suitable neural network hyperparameters through particle movement, personal best solutions, and global best solutions.

### Persistence Baseline

The persistence baseline predicts that the current year's adoption percentage will remain equal to the previous year's adoption percentage.

```math
\hat{Y}_t=Y_{t-1}
```

The persistence baseline is particularly important because agricultural adoption percentages may remain relatively stable over consecutive years.

---

## Performance Evaluation

The predictive models are evaluated using regression-based performance metrics.

### Mean Absolute Error

MAE measures the average absolute difference between actual and predicted values.

```math
MAE=\frac{1}{n}
\sum_{i=1}^{n}|y_i-\hat{y}_i|
```

Lower MAE indicates better prediction performance.

### Mean Squared Error

MSE measures the average squared prediction error.

```math
MSE=\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
```

Lower MSE indicates smaller prediction errors.

### Root Mean Squared Error

RMSE measures prediction error in the original target units.

```math
RMSE=
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
```

RMSE is also used as the fitness function for AIS and PSO optimization.

### Coefficient of Determination

```math
R^2=
1-
\frac{
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}{
\sum_{i=1}^{n}(y_i-\bar{y})^2
}
```

An R² score closer to 1 generally indicates better predictive performance.

R² is undefined when all actual target values are constant.

### Regression Accuracy

Since the project is a regression problem, conventional classification accuracy is not applicable.

The project defines tolerance-based accuracy as:

```math
Accuracy=
\frac{
\sum_{i=1}^{n}
I(|y_i-\hat{y}_i|\leq 5)
}{
n
}
\times100
```

A prediction is considered accurate when its absolute error is within five percentage points.

---

## Model Performance Comparison

| Model | MAE | MSE | RMSE | R² Score | Accuracy |
|---|---|---|---|---|---|
| Persistence Baseline | Generated | Generated | Generated | Generated | Generated |
| Conventional ANN | Generated | Generated | Generated | Generated | Generated |
| AIS-ANN | Generated | Generated | Generated | Generated | Generated |
| PSO-ANN | Generated | Generated | Generated | Generated | Generated |

Actual performance values are generated after executing the training scripts.

No predefined or fabricated accuracy values are used.

### Conventional ANN Comparison

![Model Comparison](comparison_graph.png)

### AIS Model Comparison

![AIS Comparison](ais_comparison_graph.png)

### ANN vs AIS vs PSO Comparison

![PSO Model Comparison](pso_comparison_graph.png)

### Accuracy Comparison

![Accuracy Comparison](pso_accuracy_comparison_graph.png)

### R² Score Comparison

![R2 Comparison](pso_r2_comparison_graph.png)

Previous model results are included in comparative evaluation when compatible district-year test observations are available.

---

## Exploratory Data Analysis

Exploratory Data Analysis is performed to understand historical agricultural adoption patterns and relationships between predictive variables.

### Feature Correlation Heatmap

![Correlation Heatmap](heatmap.png)

### AIS Feature Correlation Heatmap

![AIS Correlation Heatmap](ais_heatmap.png)

### PSO Feature Correlation Heatmap

![PSO Correlation Heatmap](pso_heatmap.png)

### Historical District-Wise Adoption

![Historical Adoption Heatmap](pso_historical_heatmap.png)

The historical heatmap provides a visual representation of district-wise HYV paddy adoption across different years.

---

## Actual vs Predicted Results

Actual and predicted values are compared using the independent testing dataset.

### Conventional ANN Results

![ANN Result Graph](result_graph.png)

### AIS-Optimized ANN Results

![AIS Result Graph](ais_result_graph.png)

### PSO-Optimized ANN Results

![PSO Result Graph](pso_result_graph.png)

### Prediction Scatter Plot

![Prediction Scatter Plot](pso_scatter_graph.png)

### Absolute Prediction Error

![Absolute Error Graph](pso_error_graph.png)

### Residual Distribution

![Residual Distribution](pso_residual_graph.png)

### District-Wise Performance

![District Comparison](pso_district_comparison_graph.png)

---

## Future Agricultural Adoption Forecasting

The trained neural network models generate district-wise adoption forecasts for the period 2023–2030.

Recursive forecasting is used to generate multi-year predictions.

The predicted value for one year becomes an input for subsequent forecast years.

### Forecasting Workflow

```mermaid
flowchart TD
    A[Historical Observations Until 2022] --> B[Generate Historical Lag Features]
    B --> C[Trained Neural Network]
    C --> D[Predict 2023]
    D --> E[Update Historical Features]
    E --> F[Predict 2024]
    F --> G[Recursive Forecasting]
    G --> H[Predict Until 2030]
    H --> I[District Wise Forecast Report]
    I --> J[Agricultural Adoption Gap Analysis]
```

### ANN Future Forecast

![ANN Prediction Graph](prediction_graph.png)

### AIS Future Forecast

![AIS Prediction Graph](ais_prediction_graph.png)

### PSO Future Forecast

![PSO Prediction Graph](pso_prediction_graph.png)

### Future Prediction Heatmap

![Future Prediction Heatmap](pso_prediction_heatmap.png)

### Historical and Future Adoption Trends

![Historical Future Graph](pso_historical_future_graph.png)

### Comparative Future Forecast

![Forecast Comparison](pso_forecast_comparison_graph.png)

Forecast values are model-generated estimates based on historical observations ending in 2022.

They should not be interpreted as verified agricultural statistics.

---

## Agricultural Adoption Gap Analysis

The project calculates the difference between complete adoption and predicted adoption percentages.

### Adoption Gap Formula

```math
AdoptionGap=100-PredictedAdoption
```

A larger adoption gap indicates a lower predicted percentage of area under HYV paddy relative to the defined 100% reference.

### Adoption Categories

| Predicted Adoption | Category |
|---|---|
| 95–100% | Very High |
| 80–Below 95% | High |
| 60–Below 80% | Moderate |
| Below 60% | Low |

These thresholds are project-defined analytical categories and are not official agricultural classifications.

### Adoption Gap Visualization

![Adoption Gap Graph](pso_adoption_gap_graph.png)

### Adoption Category Distribution

![Adoption Category Graph](pso_adoption_category_graph.png)

The adoption gap analysis provides descriptive insights that may help identify districts for further agricultural investigation.

It does not establish that 100% HYV adoption is necessarily the most sustainable or desirable agricultural outcome.

---

## Optimization Performance Analysis

### AIS Fitness Evaluations

![AIS Fitness Graph](ais_fitness_graph.png)

### PSO Fitness Evaluations

![PSO Fitness Graph](pso_fitness_graph.png)

### PSO Particle Performance

![Particle Performance](pso_particle_performance_graph.png)

### PSO Adaptive Inertia Weight

![Inertia Weight Graph](pso_inertia_weight_graph.png)

### Training and Validation Loss

![Training Loss](pso_loss_graph.png)

### Training and Validation MAE

![MAE Graph](pso_mae_graph.png)

These visualizations provide insights into optimization convergence, candidate model performance, training stability, and predictive error.

---

## Project Structure

```text
AI-Based District-Wise High-Yielding Paddy Variety Adoption Forecasting/
│
├── PercentageofAreaUnderHYVofPaddytoTotalCropped.csv
├── README.md
│
├── model.h5
├── model.pkl
├── model.yaml
├── model.json
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── result.csv
├── result_graph.png
├── prediction.csv
├── prediction_graph.png
│
├── ais_model.h5
├── ais_model.pkl
├── ais_model.yaml
├── ais_model.json
├── ais_best_parameters.json
├── ais_metrics.json
├── ais_evaluation_summary.json
│
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_result.csv
├── ais_result_graph.png
├── ais_prediction.csv
├── ais_prediction_graph.png
├── ais_convergence_graph.png
├── ais_affinity_graph.png
├── ais_fitness_graph.png
├── ais_loss_graph.png
├── ais_mae_graph.png
├── ais_scatter_graph.png
├── ais_error_graph.png
├── ais_residual_graph.png
├── ais_accuracy_comparison_graph.png
├── ais_r2_comparison_graph.png
├── ais_district_comparison_graph.png
├── ais_historical_heatmap.png
├── ais_prediction_heatmap.png
├── ais_historical_future_graph.png
├── ais_adoption_gap_graph.png
├── ais_adoption_category_graph.png
├── ais_optimization_history.csv
├── ais_fitness_evaluations.csv
├── ais_training_history.csv
├── ais_model_comparison.csv
├── ais_evaluation_metrics.csv
├── ais_preprocessed_dataset.csv
├── ais_district_wise_results.csv
├── ais_correlation_matrix.csv
├── ais_adoption_gap_2030.csv
├── ais_invalid_records.csv
├── ais_historical_average.csv
├── ais_forecast_average.csv
│
├── pso_model.h5
├── pso_model.pkl
├── pso_model.yaml
├── pso_model.json
├── pso_best_parameters.json
├── pso_metrics.json
├── pso_evaluation_summary.json
│
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_result.csv
├── pso_result_graph.png
├── pso_prediction.csv
├── pso_prediction_graph.png
├── pso_convergence_graph.png
├── pso_fitness_graph.png
├── pso_swarm_diversity_graph.png
├── pso_inertia_weight_graph.png
├── pso_particle_performance_graph.png
├── pso_loss_graph.png
├── pso_mae_graph.png
├── pso_scatter_graph.png
├── pso_error_graph.png
├── pso_residual_graph.png
├── pso_accuracy_comparison_graph.png
├── pso_r2_comparison_graph.png
├── pso_district_comparison_graph.png
├── pso_historical_heatmap.png
├── pso_prediction_heatmap.png
├── pso_historical_future_graph.png
├── pso_adoption_gap_graph.png
├── pso_adoption_category_graph.png
├── pso_forecast_comparison_graph.png
├── pso_optimization_history.csv
├── pso_fitness_evaluations.csv
├── pso_particle_history.csv
├── pso_training_history.csv
├── pso_model_comparison.csv
├── pso_evaluation_metrics.csv
├── pso_preprocessed_dataset.csv
├── pso_district_wise_results.csv
├── pso_correlation_matrix.csv
├── pso_adoption_gap_2030.csv
├── pso_invalid_records.csv
├── pso_historical_average.csv
├── pso_forecast_average.csv
└── pso_forecast_comparison.csv
```

The listed output files are generated after successful execution of the respective model pipelines.

---

## Installation

### Prerequisites

- Python 3.10 or 3.11 recommended
- Jupyter Notebook
- pip package manager
- Minimum 8 GB RAM recommended
- Internet connection for dependency installation

A GPU is optional. The models can also be trained using a CPU.

### Install Required Libraries

```bash
pip install numpy pandas tensorflow scikit-learn matplotlib seaborn joblib pyyaml h5py notebook
```

### Install Libraries in Jupyter Notebook

```python
%pip install numpy pandas tensorflow scikit-learn matplotlib seaborn joblib pyyaml h5py
```

### Launch Jupyter Notebook

```bash
jupyter notebook
```

---

## Execution Instructions

### Step 1: Configure the Project Directory

```python
import os

output_dir = (
    r"C:\Users\sagni\Downloads"
    r"\AI-Based District-Wise High-Yielding Paddy Variety Adoption Forecasting"
)

dataset_path = os.path.join(
    output_dir,
    "PercentageofAreaUnderHYVofPaddytoTotalCropped.csv"
)

os.makedirs(output_dir, exist_ok=True)
```

Update the directory path according to your local environment.

### Step 2: Load the Dataset

```python
import pandas as pd

df = pd.read_csv(dataset_path)

print(df.head())
print(df.shape)
print(df.info())
```

### Step 3: Train the Conventional ANN

Execute the original ANN training code in Jupyter Notebook.

The trained model and preprocessing metadata will be exported into the project directory.

### Step 4: Generate ANN Results

Execute the ANN evaluation and visualization code to generate:

- Accuracy graph
- Correlation heatmap
- Comparison graph
- Result CSV
- Result graph
- Prediction CSV
- Prediction graph

### Step 5: Execute AIS Optimization

Run the AIS-based training and evaluation code.

All generated AIS output files will contain the `ais_` prefix.

### Step 6: Execute PSO Optimization

Run the PSO-based training and evaluation code.

All generated PSO output files will contain the `pso_` prefix.

### Step 7: Compare Model Performance

Review the generated evaluation metrics, comparison graphs, and optimization histories.

For the combined ANN, AIS, and PSO comparison, execute the PSO pipeline after generating the original ANN and AIS results.

---

## Generated Model Files

| File Format | Description |
|---|---|
| H5 | Complete Trained Keras Neural Network |
| PKL | Fitted Preprocessor and Model Metadata |
| YAML | Model and Training Configuration |
| JSON | Neural Network Architecture |
| CSV | Evaluation Results and Forecasts |
| PNG | Graphical Visualizations |

### Model Export Summary

| Model | H5 | PKL | YAML | JSON |
|---|---|---|---|---|
| ANN | model.h5 | model.pkl | model.yaml | model.json |
| AIS-ANN | ais_model.h5 | ais_model.pkl | ais_model.yaml | ais_model.json |
| PSO-ANN | pso_model.h5 | pso_model.pkl | pso_model.yaml | pso_model.json |

---

## Loading a Saved Model

The trained neural network can be loaded without repeating the optimization and training process.

### Load the PSO Model

```python
import os
import joblib
from tensorflow.keras.models import load_model

output_dir = (
    r"C:\Users\sagni\Downloads"
    r"\AI-Based District-Wise High-Yielding Paddy Variety Adoption Forecasting"
)

model = load_model(
    os.path.join(output_dir, "pso_model.h5"),
    compile=False
)

model_package = joblib.load(
    os.path.join(output_dir, "pso_model.pkl")
)

preprocessor = model_package["preprocessor"]

feature_columns = model_package["feature_columns"]

print("PSO model loaded successfully.")
```

The same procedure can be applied to the AIS model by replacing the `pso_` prefix with `ais_`.

Only load PKL files from trusted sources.

---

## Generate a Custom Prediction

```python
import numpy as np
import pandas as pd

# Illustrative historical values for demonstration
lag_1 = 98.5
lag_2 = 97.8
lag_3 = 97.2

recent_values = [
    lag_1,
    lag_2,
    lag_3
]

input_data = pd.DataFrame([{
    "District": "Ludhiana",
    "Year": 2027,
    "Lag_1": lag_1,
    "Lag_2": lag_2,
    "Lag_3": lag_3,
    "Rolling_Mean_3": np.mean(recent_values),
    "Rolling_Std_3": np.std(recent_values),
    "Previous_Growth": lag_1 - lag_2
}])

processed_input = preprocessor.transform(
    input_data[feature_columns]
).astype(np.float32)

prediction = model.predict(
    processed_input,
    verbose=0
).flatten()[0] * 100

prediction = np.clip(
    prediction,
    0,
    100
)

print(
    f"Predicted HYV Adoption: {prediction:.2f}%"
)

print(
    f"Adoption Gap: {100 - prediction:.2f}"
)
```

The input lag values above are illustrative and do not represent verified agricultural observations.

For operational forecasting, provide actual or previously forecast adoption values for the corresponding years.

---

## Result CSV Structure

The result CSV files contain actual and predicted adoption percentages for the testing period.

| Column | Description |
|---|---|
| District | District Name |
| Year | Observation Year |
| Actual | Actual Adoption Percentage |
| Predicted | Model-Predicted Adoption |
| Baseline_Predicted | Persistence Prediction |
| Residual | Actual Minus Predicted |
| Absolute_Error | Absolute Prediction Error |
| Squared_Error | Squared Prediction Error |
| Within_5_Percentage_Points | Tolerance-Based Accuracy Indicator |

### Result Files

- `result.csv`
- `ais_result.csv`
- `pso_result.csv`

---

## Prediction CSV Structure

The prediction CSV files contain district-wise forecasts for the period 2023–2030.

| Column | Description |
|---|---|
| District | District Name |
| Year | Forecast Year |
| Predicted_HYV_Percentage | Predicted Adoption Percentage |
| Adoption_Gap | Difference from 100% Adoption |
| Adoption_Category | Project-Defined Adoption Category |
| Model | Forecasting Model |

### Prediction Files

- `prediction.csv`
- `ais_prediction.csv`
- `pso_prediction.csv`

---

## Optimization History Files

### AIS Optimization History

`ais_optimization_history.csv`

Contains:

- Generation number
- Generation best RMSE
- Global best RMSE
- Mean population RMSE
- Best antibody affinity
- Generation execution time

### PSO Optimization History

`pso_optimization_history.csv`

Contains:

- Iteration number
- Iteration best RMSE
- Global best RMSE
- Mean swarm RMSE
- Worst particle RMSE
- Inertia weight
- Swarm diversity
- Iteration execution time

These files support comparative analysis of optimization convergence and computational performance.

---

## Comparison Between ANN, AIS and PSO

| Feature | ANN | AIS-ANN | PSO-ANN |
|---|---|---|---|
| Neural Network Learning | Yes | Yes | Yes |
| Automatic Hyperparameter Search | No | Yes | Yes |
| Bio-Inspired Optimization | No | Yes | Yes |
| Clonal Selection | No | Yes | No |
| Antibody Hypermutation | No | Yes | No |
| Swarm Intelligence | No | No | Yes |
| Personal Best Tracking | No | No | Yes |
| Global Best Tracking | No | Best Immune Memory | Yes |
| Population Diversity | Not Applicable | Yes | Yes |
| Historical Analysis | Yes | Yes | Yes |
| Future Forecasting | Yes | Yes | Yes |
| Model Export | Yes | Yes | Yes |
| Adoption Gap Analysis | Supported | Yes | Yes |
| Optimization Convergence Analysis | No | Yes | Yes |

The project evaluates whether bio-inspired optimization can improve predictive performance compared with conventional neural network training and persistence forecasting.

---

## Applications

### Agricultural Planning

Supports the analysis of historical and predicted HYV paddy adoption patterns across districts.

### Agricultural Development Research

Helps researchers investigate long-term agricultural technology adoption trends.

### Government Decision Support

Provides analytical information that may support agricultural development studies and planning.

### Precision Agriculture Research

Contributes to the development of data-driven agricultural forecasting systems.

### District-Wise Agricultural Analysis

Identifies geographical differences in historical and predicted agricultural adoption.

### Agricultural Resource Planning

Provides supplementary information for investigating potential agricultural infrastructure and resource requirements.

### Machine Learning Research

Supports comparative studies involving neural networks, evolutionary computation, and swarm intelligence.

### Academic Projects

Suitable for:

- B.Tech Major Projects
- M.Tech Research Projects
- Machine Learning Projects
- Deep Learning Projects
- Artificial Intelligence Projects
- Agricultural Data Analytics Projects
- Bio-Inspired Optimization Research

---

## Research Contributions

The project provides the following methodological contributions:

1. An integrated agricultural adoption forecasting framework using historical district-wise data.

2. A temporal feature engineering approach based on historical lag values, rolling statistics, and previous growth.

3. Application of Artificial Immune System-based hyperparameter optimization to agricultural adoption forecasting.

4. Application of Particle Swarm Optimization-based hyperparameter optimization to neural network regression.

5. Comparative evaluation of conventional ANN, AIS-ANN, PSO-ANN, and persistence forecasting.

6. District-wise recursive adoption forecasting for the period 2023–2030.

7. Agricultural adoption gap estimation and descriptive categorization.

8. Automated generation of optimization convergence graphs, evaluation reports, and agricultural visualizations.

9. Export of reusable trained models and preprocessing configurations.

10. A reproducible experimental framework for studying bio-inspired optimization in agricultural forecasting.

These contributions describe the implemented framework. Claims of research novelty or superiority require additional literature review and experimental validation.

---

## Advantages

- Automated agricultural data analysis
- Historical trend identification
- District-wise predictive modeling
- Nonlinear pattern learning
- Automated neural network hyperparameter search
- Comparative optimization analysis
- Reusable trained neural network models
- Reproducible experimental configurations
- High-resolution graphical reports
- Scalable forecasting methodology
- Data-driven agricultural research support

---

## Limitations

- The historical dataset ends in 2022.
- Missing historical observations reduce the number of usable training samples.
- District boundary changes may affect historical comparability.
- Invalid percentages require preprocessing.
- The dataset does not directly include crop yield, rainfall, soil quality, irrigation, fertilizer usage, or economic variables.
- Many districts have already reached near-saturation adoption levels.
- A persistence baseline may outperform complex models when adoption remains stable.
- High tolerance-based accuracy does not necessarily indicate strong forecasting capability.
- Recursive forecasting can accumulate prediction errors over time.
- Historical testing uses observed lag values for one-year-ahead evaluation.
- Multi-year recursive forecasting performance requires separate validation.
- AIS and PSO require additional computational resources.
- Optimized models are not guaranteed to outperform the conventional ANN.
- Forecasts do not establish causal relationships.
- District averages are unweighted unless agricultural area weights are provided.
- Predictions do not measure crop productivity, profitability, or environmental sustainability.
- Forecasts are estimates rather than verified future agricultural observations.

---

## Future Enhancements

- Hybrid AIS-PSO optimization
- Long Short-Term Memory networks
- Gated Recurrent Unit networks
- Transformer-based time series forecasting
- Genetic Algorithm optimization
- Differential Evolution optimization
- Bayesian hyperparameter optimization
- Random Forest and XGBoost regression
- Explainable Artificial Intelligence using SHAP
- Rolling-origin time series cross-validation
- Multi-step forecast backtesting
- Prediction uncertainty estimation
- Multiple random seed experiments
- Statistical significance testing
- Agricultural satellite data integration
- Weather and rainfall data integration
- Soil quality analysis
- Irrigation infrastructure analysis
- Crop productivity forecasting
- Geographic Information System visualization
- District-wise interactive dashboards
- Streamlit web application
- Flask or FastAPI deployment
- Cloud-based agricultural analytics
- Automated agricultural decision support systems

---

## Sustainable Development Goals

The project is potentially relevant to the following United Nations Sustainable Development Goals.

| SDG | Description |
|---|---|
| SDG 2 | Zero Hunger |
| SDG 8 | Decent Work and Economic Growth |
| SDG 9 | Industry, Innovation and Infrastructure |
| SDG 12 | Responsible Consumption and Production |
| SDG 13 | Climate Action |

The framework provides analytical support for agricultural research and planning.

Its actual contribution to sustainable development depends on appropriate agricultural policies, environmental considerations, and real-world implementation.

---

## Reproducibility

The project uses a fixed random seed to improve experimental reproducibility.

```python
SEED = 42
```

The following components use controlled random initialization:

- Python random number generation
- NumPy random number generation
- TensorFlow model initialization
- AIS antibody population generation
- AIS hypermutation
- PSO particle initialization
- PSO velocity and position updates

Exact results may vary depending on hardware, TensorFlow versions, numerical libraries, and computational environments.

For research publication, experiments should be repeated using multiple random seeds and comparable computational budgets.

---

## References

1. Kennedy, J., and Eberhart, R. (1995). Particle Swarm Optimization. Proceedings of the IEEE International Conference on Neural Networks.

2. de Castro, L. N., and Von Zuben, F. J. (2002). Learning and Optimization Using the Clonal Selection Principle. IEEE Transactions on Evolutionary Computation, 6(3), 239–251.

3. Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization. International Conference on Learning Representations.

4. Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT Press.

5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

6. TensorFlow Documentation: https://www.tensorflow.org/

7. Keras Documentation: https://keras.io/

8. Scikit-learn Documentation: https://scikit-learn.org/

9. Pandas Documentation: https://pandas.pydata.org/

10. NumPy Documentation: https://numpy.org/

11. Matplotlib Documentation: https://matplotlib.org/

12. Seaborn Documentation: https://seaborn.pydata.org/

13. Dataset: Percentage of Area Under HYV of Paddy to Total Cropped Area, Punjab, 1976–2022. Original dataset publisher and licensing information should be added after verification.

---

## Conclusion

The AI-Based District-Wise High-Yielding Paddy Variety Adoption Forecasting project presents a comprehensive machine learning and deep learning framework for historical agricultural analysis and district-wise adoption forecasting.

The integration of Artificial Neural Networks, Artificial Immune Systems, and Particle Swarm Optimization enables the systematic investigation of conventional and bio-inspired optimization approaches.

The framework generates agricultural adoption forecasts, district-wise performance reports, optimization convergence visualizations, correlation heatmaps, and adoption gap analyses.

By comparing optimized neural networks against conventional ANN and persistence forecasting, the project provides an experimental foundation for evaluating the effectiveness of intelligent optimization techniques in agricultural time series forecasting.

The proposed framework can serve as a foundation for future agricultural analytics systems, intelligent decision support platforms, and interdisciplinary research involving artificial intelligence and agriculture.

---

## License

The project is intended for educational and research purposes.

A software license should be selected before public redistribution.

The original dataset remains subject to its respective publisher's licensing and usage conditions.

---

## Keywords

Artificial Intelligence, Machine Learning, Deep Learning, Artificial Neural Network, Artificial Immune System, Particle Swarm Optimization, Clonal Selection Algorithm, Agricultural Forecasting, HYV Paddy, High-Yielding Varieties, Punjab Agriculture, Time Series Forecasting, Regression Analysis, Swarm Intelligence, Bio-Inspired Optimization, Agricultural Data Analytics, Hyperparameter Optimization, Precision Agriculture, Sustainable Agriculture, District-Wise Forecasting.

---

## Project Status

- [x] Project Design
- [x] Dataset Structure Analysis
- [x] Data Preprocessing Implementation
- [x] Feature Engineering Implementation
- [x] ANN Model Implementation
- [x] AIS Optimization Implementation
- [x] PSO Optimization Implementation
- [x] Model Evaluation Code
- [x] Future Forecasting Code
- [x] Adoption Gap Analysis Code
- [x] Visualization Code
- [x] Model Export Code
- [x] Project Documentation
- [ ] Local Execution and Result Verification
- [ ] Multiple-Seed Experimental Validation
- [ ] Hybrid AIS-PSO Optimization
- [ ] Web Application Deployment

---

## Project Visualization Summary

![AI-Based HYV Paddy Adoption Forecasting](accuracy_graph.png)

**Artificial Intelligence | Agricultural Analytics | Artificial Immune System | Particle Swarm Optimization | Deep Learning**

---

**If you find this project useful for agricultural analytics, artificial intelligence, or academic research, consider giving the repository a star.**
