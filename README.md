# 💹 Dynamic Pricing Model – Demand & Profit Optimization

This project demonstrates a complete **Dynamic Pricing** workflow using synthetic (but realistic) e-commerce transaction data.

It includes:

✔ A demand forecasting model  
✔ A profit optimization routine  
✔ A fully interactive **Streamlit dashboard**  
✔ Clean, production-ready code suitable for data science portfolios  

---

## 🚀 Overview

The purpose of this project is to simulate real-world dynamic pricing scenarios and build a model that:

1. **Learns the relationship between price and demand**, considering:
   - Product ID  
   - Day of the week  
   - Unit cost  
   - Random noise reflecting real consumer behavior  

2. **Predicts expected demand** for any candidate price.

3. **Computes expected profit** using:
profit = (price – unit_cost) × predicted_demand

4. **Searches for the optimal price** that maximizes profit.

5. Provides a polished **Streamlit dashboard** where users can:
- Explore products  
- Visualize historical patterns  
- Run automated price optimization  
- View profit/demand curves interactively  

---

## 🧠 Methodology

### 1. Synthetic Data Generation

For each product:

- A **base price** and **base demand** are randomly sampled.  
- Daily observations are generated for a full year.  
- Price fluctuates slightly each day.  
- Demand decreases as price increases.  
- Weekends (Fri/Sat) have higher demand.  
- A constant **unit_cost** is assigned based on the base price.  

The resulting dataset contains:

| Column       | Description |
|--------------|-------------|
| `date`       | Daily timestamp |
| `product_id` | Product code (P1, P2, …) |
| `price`      | Selling price on that day |
| `quantity`   | Simulated units sold |
| `unit_cost`  | Cost per unit |
| `weekday`    | Day of week (0–6) |

---

### 2. Demand Modeling

A `RandomForestRegressor` is trained on:

**Features**
- Price  
- Unit cost  
- One-hot encoded product_id  
- One-hot encoded weekday  

**Target**
- Quantity sold

Model performance is evaluated using:
- **RMSE**  
- **R² score**

The model typically achieves strong performance, making it suitable for profit optimization.

---

### 3. Profit Optimization

Given a product and target date:

1. A range of candidate prices is defined.  
2. For each price:
- Predict demand  
- Compute profit  
3. Identify the **optimal selling price**.  
4. Plot:
- Profit vs Price  
- Demand vs Price  
- Shaded historical price range for realism  

The optimizer is constrained to a **realistic price interval**, avoiding unstable predictions at extreme prices.

---

## 🖥 Streamlit App

**Main file:** `app_dynamic_pricing.py`

### Features

### 🔹 Overview Page
- Model metrics (RMSE, R²)  
- Sample of synthetic data  

### 🔹 Exploration Page
- Choose product  
- Price vs Quantity scatter  
- Quantity over time line plot  

### 🔹 Price Optimization Page
- Select:
- Product  
- Target date  
- Price range  
- Returns:
- Optimal price  
- Expected quantity  
- Expected profit  
- Plots:
- Profit vs Price  
- Demand vs Price  
- Historical price range shading  

---

## 🚀 Running the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```
streamlit run app_dynamic_pricing.py
Windows + Anaconda users:
C:\Users\pc\anaconda3\python.exe -m streamlit run app_dynamic_pricing.py

📁 Project Structure
dynamic_pricing/
│
├── app_dynamic_pricing.py      # Streamlit dashboard
├── dynamic_pricing.ipynb       # (Optional) notebook version
├── requirements.txt            # Project dependencies
└── README.md                   # This documentation

🧑‍💻 Author

Ege Bakalım
Data Scientist