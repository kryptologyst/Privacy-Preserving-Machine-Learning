# Privacy-Preserving Machine Learning

A comprehensive research and educational framework for privacy-preserving machine learning techniques, including differential privacy, federated learning, and privacy-utility trade-off analysis.

## Privacy & Security Disclaimer

**IMPORTANT**: This project is designed for **research and educational purposes only**. It demonstrates defensive privacy-preserving techniques and is **NOT intended for production security operations or exploitation**. The synthetic data and models are for illustrative purposes only.

## Features

- **Differential Privacy (DP-SGD)**: Implement privacy-preserving training with measurable privacy guarantees
- **Federated Learning**: Train models across distributed clients without sharing raw data
- **Membership Inference Attacks**: Evaluate model privacy through attack simulations
- **Privacy-Utility Trade-off Analysis**: Analyze the balance between privacy protection and model performance
- **Comprehensive Evaluation**: Privacy metrics, utility metrics, and risk assessment
- **Interactive Demo**: Streamlit-based web interface for experimentation
- **Synthetic Data Generation**: Realistic datasets for privacy research

## Requirements

- Python 3.10+
- PyTorch 2.0+
- See `requirements.txt` for complete dependencies

## Installation

1. **Clone the repository**:
```bash
git clone https://github.com/kryptologyst/Privacy-Preserving-Machine-Learning.git
cd Privacy-Preserving-Machine-Learning
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Install in development mode** (optional):
```bash
pip install -e .
```

## Quick Start

### 1. Interactive Demo

Launch the Streamlit demo for an interactive experience:

```bash
streamlit run demo/app.py
```

The demo provides:
- Synthetic data generation
- Model training with privacy protection
- Privacy analysis and visualization
- Privacy-utility trade-off exploration

### 2. Command Line Training

Train a privacy-preserving model:

```bash
python scripts/train.py --config configs/default.yaml --output-dir outputs
```

### 3. Model Evaluation

Evaluate a trained model:

```bash
python scripts/evaluate.py --model-path outputs/model.pth --output-dir evaluation_results
```

## Dataset Schemas

### Synthetic Classification Data
- **Features**: Numerical features (configurable count)
- **Target**: Binary or multi-class labels
- **Privacy**: Optional PII columns (email, phone, IP)

### Medical Data
- **Features**: Age, blood pressure, cholesterol, glucose, BMI, etc.
- **Target**: Disease risk prediction
- **Privacy**: Patient IDs, insurance information

### Financial Data
- **Features**: Transaction amount, time, location, merchant category
- **Target**: Fraud detection
- **Privacy**: Account numbers, transaction IDs

## Configuration

The project uses YAML configuration files. Key settings:

```yaml
# Privacy settings
privacy:
  enabled: true
  method: "differential_privacy"  # or "federated_learning"
  differential_privacy:
    epsilon: 1.0
    delta: 1e-5
    noise_multiplier: 1.0
    max_grad_norm: 1.0

# Model settings
model:
  type: "mlp"
  hidden_sizes: [64, 32]
  dropout: 0.1

# Training settings
training:
  batch_size: 32
  learning_rate: 0.01
  n_epochs: 10
```

## Evaluation Metrics

### Privacy Metrics
- **Differential Privacy**: ε (epsilon), δ (delta) parameters
- **Membership Inference Risk**: Attack accuracy, AUC, risk score
- **Privacy Budget Utilization**: Track privacy consumption

### Utility Metrics
- **Classification**: Accuracy, Precision, Recall, F1, AUC
- **Regression**: MSE, MAE, RMSE, R²
- **Privacy-Utility Trade-off**: Curves and optimal parameters

### Risk Assessment
- **Privacy Risk Score**: 0-1 scale (lower is better)
- **Risk Levels**: Low (< 0.3), Medium (0.3-0.6), High (> 0.6)

## Visualizations

The framework provides comprehensive visualizations:

- **Privacy-Utility Curves**: Trade-off between privacy and performance
- **Membership Inference Results**: Attack performance and risk assessment
- **Federated Learning Analysis**: Client participation and communication overhead
- **Interactive Dashboards**: Plotly-based interactive visualizations

## Project Structure

```
privacy-preserving-ml/
├── src/                    # Source code
│   ├── data/              # Data generation and loading
│   ├── models/            # Model architectures and training
│   ├── eval/              # Evaluation metrics and analysis
│   ├── viz/               # Visualization utilities
│   └── utils/             # Utility functions
├── configs/               # Configuration files
├── scripts/               # Training and evaluation scripts
├── demo/                  # Streamlit demo application
├── tests/                 # Unit tests
├── assets/                # Generated plots and reports
└── outputs/               # Model outputs and results
```

## Research Applications

### Differential Privacy
- **DP-SGD**: Differentially private stochastic gradient descent
- **Privacy Accounting**: Track privacy budget consumption
- **Noise Calibration**: Optimize noise parameters for target privacy

### Federated Learning
- **FedAvg**: Federated averaging algorithm
- **Client Heterogeneity**: Handle non-IID data distributions
- **Communication Efficiency**: Analyze bandwidth requirements

### Privacy Attacks
- **Membership Inference**: Test model vulnerability to membership attacks
- **Property Inference**: Evaluate information leakage
- **Model Inversion**: Assess reconstruction risks

## Usage Examples

### Basic Differential Privacy Training

```python
from src.models.differential_privacy import DPTrainer
from src.models.base_models import MLP

# Create model
model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)

# Set up DP training
dp_trainer = DPTrainer(
    model=model,
    optimizer=optimizer,
    data_loader=train_loader,
    noise_multiplier=1.0,
    max_grad_norm=1.0
)

# Train with privacy
for epoch in range(10):
    metrics = dp_trainer.train_epoch(criterion, epoch)
    print(f"Epoch {epoch}: ε={metrics['epsilon']:.4f}")
```

### Privacy-Utility Analysis

```python
from src.eval.privacy_utility import PrivacyUtilityAnalyzer

analyzer = PrivacyUtilityAnalyzer()

# Analyze trade-off
results = analyzer.analyze_differential_privacy_tradeoff(
    model_factory, train_loader, test_loader, criterion
)

# Generate report
report = analyzer.generate_privacy_utility_report()
```

### Membership Inference Attack

```python
from src.models.membership_inference import MembershipInferenceAttack

# Perform attack
attack = MembershipInferenceAttack(target_model)
results = attack.evaluate_privacy_risk(member_loader, non_member_loader)

# Generate privacy report
report = attack.generate_privacy_report(results)
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Opacus**: PyTorch library for differential privacy
- **PyTorch**: Deep learning framework
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualization library

## Links

- **GitHub**: [github.com/kryptologyst](https://github.com/kryptologyst)
- **Documentation**: [Link to documentation]
- **Issues**: [Link to issues]

## Important Notes

- **Data Privacy**: All synthetic data is generated and contains no real personal information
- **Model Security**: Models are for research purposes and should not be used in production
- **Privacy Guarantees**: Privacy parameters are illustrative and may not provide real-world guarantees
- **Compliance**: Users are responsible for ensuring compliance with applicable privacy regulations

## Support

For questions, issues, or contributions, please:
1. Check the documentation
2. Search existing issues
3. Create a new issue with detailed information
4. Contact the maintainers

---

**Remember**: This is a research and educational tool. Always ensure proper privacy protections and compliance with applicable regulations when working with real data.
# Privacy-Preserving-Machine-Learning
