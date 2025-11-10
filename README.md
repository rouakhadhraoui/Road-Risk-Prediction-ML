# Vehicle Risk Predictor - Machine Learning Module

**Real-time road risk prediction using IoT data and machine learning in the browser**

This project is the AI/ML module of a comprehensive IoT system for connected vehicles. It uses machine learning models trained on historical accident and environmental data to predict road risk levels in real-time directly in a web browser.

## Features

- **Real-time Risk Prediction**: Instant risk assessment based on current conditions
- **Multi-factor Analysis**: Temperature, humidity, and GPS location consideration
- **Browser-based ML**: TensorFlow.js models running client-side
- **Interactive Dashboard**: Clean and intuitive web interface
- **Firebase Integration**: Optional real-time data streaming
- **Lightweight**: No server required for predictions

## Technologies Used

### Machine Learning
- **TensorFlow.js** - Model inference in browser
- **Python** - Model training and data preprocessing
- **Scikit-learn** - Traditional ML models
- **Pandas & NumPy** - Data manipulation

### Frontend & Web
- **HTML5/CSS3/JavaScript** - Core web technologies
- **Chart.js** - Data visualization
- **Google Maps API** - Location visualization
- **Firebase SDK** - Real-time data handling

### Data Sources
- **Kaggle US Accidents Dataset** (2016-2023)
- **Real-time IoT sensor data** (Temperature, Humidity, GPS)
- **Historical weather data**

  ## Machine Learning Models
The system supports several predictive algorithms:

| Algorithm | Description | Use Case |
|------------|--------------|----------|
| **Decision Tree** | Splits data by conditions to classify risk | Good for small datasets |
| **Random Forest** | Ensemble of decision trees for higher accuracy | Best overall performance |

---

## Installation & Quick Start

### Prerequisites
- Modern web browser (Chrome, Firefox, Safari, Edge)
- Python 3.8+ (for model training)

### Running the Application

 **Clone the repository**
git clone https://github.com/your-username/vehicle-risk-predictor-ml.git
cd vehicle-risk-predictor-ml
