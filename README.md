# ML DevOps Robotics POC

An end-to-end MLOps platform for robotics AI systems, demonstrating CI/CD pipeline automation, model lifecycle management, drift detection, and infrastructure-as-code for deploying ML models to robotic fleets.

## Architecture

```
ml-devops-robotics-poc/
├── ml_pipeline/           # ML training pipeline automation
│   ├── experiment_tracker.py    - Experiment run tracking, metrics, artifacts
│   ├── model_registry.py        - Versioned model storage, lifecycle stages
│   └── hyperparameter_tuner.py  - Grid/random search with early stopping
├── model_serving/         # API-driven model inference
│   ├── inference_server.py      - Prediction API with A/B testing, validation
│   └── scaling_config.py        - Auto-scaling policies, K8s HPA generation
├── drift_monitor/         # Data & concept drift detection
│   └── drift_detector.py        - PSI-based drift detection, performance tracking
├── data_pipeline/         # Data ingestion & feature store
│   └── data_ingestion.py        - Sensor data validation, preprocessing, features
├── infra_automation/      # Deployment & CI/CD
│   └── deployment_config.py     - K8s manifests, GitHub Actions, Terraform vars
└── tests/                 # Comprehensive test suite (30+ tests)
```

## Key Features

### ML Pipeline Automation
- **Experiment tracking** with metrics logging, parameter tracking, and artifact management
- **Model registry** with lifecycle stages (development → staging → production → archived)
- **Automated promotion** gated by metric thresholds (accuracy, latency)
- **Hyperparameter tuning** with grid search, random search, and early stopping

### Model Serving
- **Inference server** with request validation, health checks, and serving metrics
- **A/B testing** via traffic-weighted routing between model versions
- **Auto-scaling** based on CPU, GPU, latency, and queue depth metrics
- **Kubernetes HPA** configuration generation

### Drift Detection
- **Data drift** detection using Population Stability Index (PSI)
- **Concept drift** monitoring via performance degradation tracking
- **Multi-feature** monitoring with severity classification
- Statistical tests: mean shift, variance ratio, PSI

### Data Pipeline
- **Multi-modal sensor ingestion** (LiDAR, camera, IMU, GPS, depth, force/torque)
- **Schema-based validation** with range and type checking
- **Configurable preprocessing** pipeline with chainable transforms
- **Feature store** with entity-based organisation and feature groups

### Infrastructure Automation
- **Kubernetes manifests** for GPU-accelerated ML deployments with health probes
- **CI/CD pipelines** for GitHub Actions and GitLab CI
- **Terraform variables** for multi-cloud ML infrastructure
- Support for cloud (AWS, GCP, Azure) and on-prem environments

## Robotics Context

This platform is designed for robotics ML workloads:
- **Perception models**: Object detection, depth estimation for robot vision
- **Navigation models**: Path planning, obstacle avoidance, SLAM
- **Control models**: Motor control, grasping, manipulation
- **Fleet management**: Monitoring and updating models across robot fleets
- **Sensor fusion**: Combining LiDAR, camera, IMU data for robust perception

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
pytest -q

# Run with verbose output
pytest -v
```

## Tech Stack

- **Python 3.11+** with type hints
- **pytest** for testing
- **PyYAML** for Kubernetes/CI manifest generation
- **Flask** for model serving API
- **scikit-learn**, **numpy**, **pandas** for ML workflows
- **Docker** + **Kubernetes** for containerised deployment
- **Terraform** for infrastructure provisioning
