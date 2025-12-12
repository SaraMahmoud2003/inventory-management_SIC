# 📦 Inventory Management System with AI Sales Forecasting

An intelligent inventory management system that combines **data analytics**, **machine learning**, and a **web-based dashboard** to support data-driven inventory planning.  
The system uses an **LSTM neural network** to forecast next-month sales per product based on historical time-series data.

---

## 🎯 Project Objectives

- Analyze historical sales and inventory data
- Predict future product demand using AI
- Visualize sales trends and forecasting performance
- Assist businesses in reducing overstock and stock-outs

---

## 🚀 Key Features

### 📊 Sales Analytics
- Total revenue and profit calculation
- Top-selling and most profitable products
- Category-level demand and profit analysis
- Visual charts and summaries

### 🤖 AI Sales Forecasting
- Time-series forecasting using **LSTM (Long Short-Term Memory)**
- Predicts **next-month sales quantity per product**
- Trained on historical monthly sales data
- Model evaluation using RMSE, MAE, MAPE, and Accuracy

### 📈 Forecast Visualization
- Actual vs predicted sales plots
- Automatically generated during training
- Displayed in the web interface

### 🖥️ Web Dashboard
- Built with **Flask**
- Clean and responsive UI
- Integrated analytics and AI predictions

---

## 🧠 Machine Learning Model

| Component | Description |
|---------|------------|
| Model | LSTM Neural Network |
| Framework | TensorFlow / Keras |
| Input | Historical sales (`quantity_sold`) |
| Output | Next-month sales forecast |
| Scaling | MinMaxScaler |
| Metrics | RMSE, MAE, MAPE, Accuracy |
| Training | Google Colab |
| Deployment | Loaded into Flask backend |

---

## 🏗️ System Architecture

1. **Data Preprocessing**
   - Clean and sort time-series data
   - Group by product and date
   - Scale target variable

2. **Model Training**
   - Sliding window sequence generation
   - LSTM training and validation
   - Forecast evaluation and visualization

3. **Deployment**
   - Model saved as `trained_model.pkl`
   - Flask loads model and scaler
   - UI communicates via REST endpoints

---

## 📁 Project Structure

