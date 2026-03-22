<div align="center">

# 📈 Stock Price Prediction with LSTM

### *A Beginner-Friendly Deep Learning Project*

---

**Presented by**

## 🚀 KKR GenAI Innovations
*At the Forefront of AI Innovation — Empowering Tomorrow's Leaders Today*

[![Website](https://img.shields.io/badge/Website-kkrgenaiinnovations.com-blue?style=for-the-badge&logo=google-chrome)](https://kkrgenaiinnovations.com)
[![Twitter](https://img.shields.io/badge/Twitter-@kkr__genai__-1DA1F2?style=for-the-badge&logo=twitter)](https://x.com/kkr_genai_)
[![Facebook](https://img.shields.io/badge/Facebook-kkrgenaiinnovations-1877F2?style=for-the-badge&logo=facebook)](https://www.facebook.com/kkrgenaiinnovations)
[![Instagram](https://img.shields.io/badge/Instagram-@kkrgenaiinnovations-E4405F?style=for-the-badge&logo=instagram)](https://www.instagram.com/kkrgenaiinnovations/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-KKR_GenAI-0077B5?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/company/kkr-genai-innovations/about/)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-+1_470--861--6312-25D366?style=for-the-badge&logo=whatsapp)](https://wa.me/14708616312)

---

</div>

## 🎯 Project Overview

This project demonstrates how to use **LSTM (Long Short-Term Memory)** neural networks to predict stock prices. It is designed as a **hands-on learning experience** for students and beginners who want to explore the intersection of **Deep Learning** and **Financial Data Analysis**.

We use real stock data from **Infosys (INFY)** — one of India's top IT companies — and walk through every step from data download to future price forecasting.

> **LSTM** is a special type of Recurrent Neural Network that can remember patterns over long sequences of time — making it perfect for time series data like stock prices!

---

## 🗂️ Project Structure

```
stock-price-prediction-lstm/
│
├── 📓 stock_price_prediction_lstm.ipynb   ← Main notebook (run this!)
├── 📋 requirements.txt                    ← Python library dependencies
└── 📖 README.md                           ← This file
```

Output files generated when you run the notebook:
```
├── 📊 stock_price_history.png             ← Price & volume charts
├── 🔥 correlation_heatmap.png             ← Feature correlation heatmap
├── 📉 training_history.png                ← Training loss curves
├── 📈 predictions_vs_actual.png           ← Prediction accuracy chart
├── 🎯 scatter_actual_vs_predicted.png     ← Scatter plot of predictions
└── 💾 lstm_infy_model.keras               ← Saved trained model
```

---

## 📚 What You Will Learn

| # | Topic |
|---|-------|
| 1 | What LSTM is and why it works for time series |
| 2 | How to download real stock data using `yfinance` |
| 3 | Exploratory Data Analysis (EDA) and visualization |
| 4 | Data preprocessing: scaling and sequence creation |
| 5 | Building a multi-layer LSTM model with TensorFlow/Keras |
| 6 | Training with early stopping to prevent overfitting |
| 7 | Evaluating with RMSE, MAE, and R² metrics |
| 8 | Predicting next-day and 30-day future prices |
| 9 | Saving and loading a trained model |

---

## ⚙️ Step-by-Step Setup Instructions

Follow these steps **exactly** to get the project running on your computer.

### Prerequisites

Make sure you have the following installed:
- ✅ **Python 3.8 or higher** — [Download Python](https://www.python.org/downloads/)
- ✅ **Jupyter Notebook or JupyterLab** — included in Anaconda
- ✅ **Git** — [Download Git](https://git-scm.com/)

**Recommended (easiest way):** Install [Anaconda](https://www.anaconda.com/download) — it includes Python, Jupyter, and many scientific libraries.

---

### Step 1: Clone the Repository

Open your **Terminal** (Mac/Linux) or **Anaconda Prompt / Command Prompt** (Windows) and run:

```bash
git clone https://github.com/KKRGENAI/stock-price-prediction-lstm.git
```

Then navigate into the project folder:

```bash
cd stock-price-prediction-lstm
```

---

### Step 2: (Recommended) Create a Virtual Environment

A virtual environment keeps this project's libraries separate from other projects.

**Using conda (recommended if you have Anaconda):**
```bash
conda create -n lstm-stock python=3.10 -y
conda activate lstm-stock
```

**Using Python venv (alternative):**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

> You should see `(lstm-stock)` or `(venv)` at the start of your terminal prompt.

---

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

This installs all libraries listed in `requirements.txt`. Wait for the installation to complete.

**If you don't want to use requirements.txt**, you can install manually:
```bash
pip install yfinance numpy pandas matplotlib seaborn scikit-learn tensorflow plotly jupyter
```

---

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

A browser window will open. You will see the project folder. Click on:

```
📓 stock_price_prediction_lstm.ipynb
```

---

### Step 5: Run the Notebook

Inside the notebook, run cells **one by one** in order (top to bottom).

**How to run a cell:**
- Click inside a cell
- Press **`Shift + Enter`** to run it and move to the next cell
- Or press **`Ctrl + Enter`** to run it and stay on the same cell

> **⚠️ Important:** Always run cells in order! Each cell depends on the previous ones.

The first time, **Step 1** will install libraries — this may take a few minutes.

---

### Step 6: Change the Stock (Optional!)

To predict a different company's stock, find this line near the top of the notebook:

```python
STOCK_TICKER = 'INFY'        # Change this!
COMPANY_NAME = 'Infosys'     # Change this too!
```

Replace with any of these:

| Company | Ticker | Exchange |
|---------|--------|----------|
| Infosys | `INFY` | NASDAQ |
| Apple | `AAPL` | NASDAQ |
| TCS | `TCS.NS` | NSE India |
| Reliance | `RELIANCE.NS` | NSE India |
| Google | `GOOGL` | NASDAQ |
| Tesla | `TSLA` | NASDAQ |
| Microsoft | `MSFT` | NASDAQ |
| Amazon | `AMZN` | NASDAQ |

---

## 🧠 Model Architecture

```
Input Layer: (60 days × 5 features)
      ↓
LSTM Layer 1: 128 units + Dropout(0.2)
      ↓
LSTM Layer 2: 64 units + Dropout(0.2)
      ↓
Dense Layer: 32 units (ReLU activation)
      ↓
Output Layer: 1 unit (predicted Close price)
```

**Training Configuration:**
| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Batch Size | 32 |
| Max Epochs | 50 |
| Early Stopping | Patience = 10 epochs |
| Lookback Window | 60 days |

---

## 📊 Expected Results

After running the full notebook, you can expect:
- **R² Score:** > 0.90 (model explains 90%+ of price variation)
- **Prediction charts** showing actual vs predicted prices
- **30-day future forecast** with interactive Plotly chart
- **Saved model** file you can reuse without retraining

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `yfinance` download fails | Check your internet connection; try a different ticker |
| Notebook runs slowly | Reduce `epochs=50` to `epochs=20` for faster training |
| TensorFlow installation error | Try `pip install tensorflow-cpu` instead |
| Kernel not found | In Jupyter: Kernel → Change Kernel → Python 3 |
| Out of memory | Reduce `LOOKBACK_DAYS` from 60 to 30 |

---

## 📦 Libraries Used

| Library | Version | Purpose |
|---------|---------|---------|
| `yfinance` | 0.2.28 | Download stock data |
| `numpy` | 1.24.3 | Numerical operations |
| `pandas` | 2.0.3 | Data manipulation |
| `matplotlib` | 3.7.2 | Static visualizations |
| `seaborn` | 0.12.2 | Statistical plots |
| `scikit-learn` | 1.3.0 | Data scaling, metrics |
| `tensorflow` | 2.13.0 | LSTM model |
| `plotly` | 5.15.0 | Interactive charts |

---

## ⚠️ Disclaimer

> **This project is for EDUCATIONAL PURPOSES ONLY.**
>
> Stock price prediction is inherently uncertain. Machine learning models cannot reliably predict future stock prices. This project should **NEVER** be used as the basis for real financial investment decisions.
>
> Always consult a qualified financial advisor before making investment decisions. Past performance of a model does not guarantee future results.

---

## 🎓 About KKR GenAI Innovations

**KKR GenAI Innovations** is a leading global IT solutions provider committed to revolutionizing the way businesses operate through innovative design, cutting-edge technology, and intelligent, data-driven solutions.

### What We Offer:
- 🤖 **AI Solutions** — Custom AI/ML solutions for businesses
- 📊 **Data Analytics** — Turn data into actionable insights
- 🎓 **AI Training** — Corporate and individual training programs
- 👦 **Kids AI Learning** — Fun, interactive AI education for children
- 💻 **Software Development** — End-to-end software solutions
- ☁️ **Cloud Management** — Scalable cloud infrastructure

### Technologies We Teach:
**Programming & Data Tools:** Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-Learn, TensorFlow, Keras, Jupyter, Anaconda, Power BI, Tableau, MySQL, Streamlit

**Generative AI Tools:** OpenAI, Hugging Face, BERT, Google Colab, Gradio, LangChain, RAG Systems

### Why Choose KKR GenAI?
- ✅ Over a decade of proven expertise
- ✅ Customer-centric, personalized approach
- ✅ Competitive pricing
- ✅ 24/7 customer support
- ✅ Certificate of Completion awarded
- ✅ Hands-on, practical training

### Client Testimonials:
> *"Motivating experience... Sandeep has been a great instructor, very patient."*
> — **Savita Singh**, Director Engineering, Target Technology Services

> *"Highly interactive course, well structured, covering Big Data in width and depth."*
> — **Dr. Makhan Virdi**, Researcher, NASA

> *"Excellent course and Sandeep gets into the practical approach for training."*
> — **Sampoorna Hegde**, Program Manager, IBM

---

## 📞 Contact Us

| Channel | Details |
|---------|---------|
| 🌐 Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com) |
| 📧 General | info@kkrgenaiinnovations.com |
| 📧 Support | support@kkrgenaiinnovations.com |
| 📞 India | +91 6300591685 |
| 💬 WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| 🐦 Twitter | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📘 Facebook | [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📸 Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 💼 LinkedIn | [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |

**India Office:**
6-35 Ijjupeta Village, Laveru Mandal, Srikakulam District, Andhra Pradesh, 532168

---

<div align="center">

**[👉 Enroll in Our AI Courses Today!](https://kkrgenaiinnovations.com)**

*Get Free Career Counseling — Contact us to decide your next career step in AI!*

---

*Copyright © 2025 KKR GenAI Innovations. All Rights Reserved.*

</div>
