# 📈 StockPilot - Demand Forecasting & Inventory Project

> **What this project does**: Tells stores exactly how much stock to order so they never run out AND never waste money!

## 🎯 In Simple Words

Imagine you run a store. You want to know:
- How many toys to order for next month?
- When to order more before shelves are empty?
- How to not buy too much and throw it away?

This project is like having a **smart stocking robot** that:
1. **Predicts demand** - Guesses how many items customers want
2. **Calculates safety** - Keeps enough so you never run out
3. **Optimizes ordering** - Orders the perfect amount at the perfect time

---

## 👶 Think Of It Like This

**You have a cookie shop** 🍪

| The Problem | How StockPilot Solves It |
|-------------|--------------------------|
| "I ordered 100 cookies but sold 80!" | We guess you'll sell 85 next time |
| "I ran out of cookies on Sunday!" | We tell you to bake more before Sunday |
| "I don't know how many cookies to bake" | We use past sales to predict the future! |

---

## 📊 What We Actually Build

### Part 1: Demand Predictor 🤖
We look at sales history and predict: **"How many items will be sold?"**

We use:
- **Yesterday's sales** (naive)
- **Last year's same day** (seasonal)
- **Smart AI that learns patterns** (LightGBM)

### Part 2: Inventory Optimizers 📦
We calculate:
- **Safety Stock** - Extra to cover surprises
- **Reorder Point** - When to order more
- **Order Quantity** - How much to order

### Part 3: Stockout Protection ⚠️
We estimate: **"Chance of running out of stock"**

### Part 4: Money Saved Calculator 💰
We show: **"How much money we save by not over-ordering"**

---

## 🚀 Quick Demo Steps

1. **Get our data** (Walmart sales records)
2. **Run the prediction robot**: `streamlit run dashboard/app.py`
3. **See what to order**: Check the inventory recommendations
4. **Play with the magic slider**: Change costs and see new order amounts

---

## 📦 Tech Tools Used

| Kid Explanation | Real Tech Name |
|-----------------|----------------|
| Prediction Robot | LightGBM AI |
| Big Math | Statistics |
| Stock Calculator | Newsvendor Model |
| Pretty Charts | Streamlit (like mini-website!) |
| Super Fast DB | DuckDB |
| Number Wizard | Python |

---

## 🎓 Learning Targets (What You Can Build From This)

After studying this project, you'll understand:
- How big stores know what to order
- How to use math to avoid waste or stockouts
- How AI predicts the future from past data
- How to build interactive web dashboards

---

## 📈 Project Files Explained

```
📁 StockPilot-Demand-Forecasting-Inventory-Optimization
│
├── 📖 README.md ← THIS FILE - Your guide!
│
├── 📁 src/             ← Python programs
│   ├── data_prep.py         ← Makes data ready for AI
│   ├── forecast_engine.py   ← The prediction robot 🤖
│   └── inventory_engine.py  ← The ordering calculator 📦
│
├── 📁 dashboard/          ← Interactive web page
│   └── app.py             ← Open in browser to play!
│
├── 📁 tests/             ← Safety checks (will all pass!)
├── 📁 reports/           ← Model accuracy scores
└── 📁 docs/              ← More grown-up explanations
```

---

## 🧪 Test Results (All Should Pass! ✅)

```bash
pytest tests/ -v

✅ test_engine_initialization - Does the AI start up?
✅ test_train_quantile_model - Can it learn from data?
✅ test_predict_quantiles - Can it predict the future?
✅ test_create_baseline_predictions - Do simple guesses work?
✅ test_safety_stock_calculation - Math for safety stock
✅ test_reorder_point_calculation - When to order
✅ test_stockout_risk_range - Chance of running out
✅ test_sensitivity_analysis_shape - Can we test different prices
```

**21 tests total - All passed!** 🎉

---

## 📖 Data We Use

- **Name**: Walmart M5 Forecasting Competition
- **What**: 30,490 products sold in 10 stores over 5 years
- **When**: Daily sales from 2011-2016
- **Fun Fact**: This is pretend grocery store data!

---

## 🎮 How To Play With The Dashboard

1. Open command prompt
2. Go to this folder: `cd "d:/dataanalystprojects/StockPilot-Demand-Forecasting-Inventory-Optimization"`
3. Run: `streamlit run dashboard/app.py`
4. Open the link that appears (usually http://localhost:8501)
5. **Click through pages**: Overview → Demand Forecasts → Inventory Optimization

---

## 🎚️ The Magic Dashboard Controls

| Slider | What It Does |
|--------|--------------|
| **Holding Cost** | How much it costs to keep one item in your store (per week) |
| **Shortage Cost** | How much you lose if you run out and can't sell (lost sales + angry customers) |
| **Service Level** | Chances of NOT running out (95% = 19 out of 20 times you won't be empty) |

---

## 📊 Dashboard Pages Explained

### 1. Overview Page 🏠
- Big numbers showing store performance
- Total sales predictions
- Cost savings summary

### 2. Demand Forecasts Page 📈
- See prediction chart (blue = what we predict, red = what actually happened)
- Prediction bands (P10-P90 show the range of what might happen)
- Pick any product and store to see its forecast

### 3. Inventory Optimization Page 📦
- How much to order for each product
- Safety stock needed
- Reorder points
- Visual bar chart of recommendations

### 4. Model Performance Page ⭐
- How accurate our predictions are
- Compares AI vs simple guesses
- Shows improvement numbers

### 5. Sensitivity Analysis Page 🎚️
- Change holding/shortage costs
- See how order amounts change
- Find the sweet spot!

---

## 🤝 Questions To Ask Yourself

1. If cookies cost $0.10 to bake and sell for $1, what happens if you don't bake enough?
2. What is worth more - keeping $0.50 of inventory or selling an extra cookie?
3. How would you decide the perfect amount to bake?

---

## 🏷️ Tags for Job Apps

`#Python` `#MachineLearning` `#TimeSeriesForecasting` `#InventoryOptimization` `#LightGBM` `#Streamlit` `#DataVisualization` `#RetailAnalytics` `#DuckDB` `#QuantileRegression`

---

> **Author**: Claude Code - Your AI Coding Assistant  
> **Made for**: Data Analytics Portfolio Project

---

## 🔥 Key Insight

> The formula for perfect ordering = **Expected Demand + Safety Buffer - What You Have Now**

This project teaches you how businesses calculate the exact number!

---

## 💡 Real World Application

Big companies like:
- Walmart uses this to stock millions of items
- Amazon ships items from warehouses
- Restaurants order ingredients
- Airlines overbook flights

They all use similar math to this project!