import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

sns.set(style="whitegrid")
st.set_page_config(page_title="Dynamic Pricing Dashboard", layout="wide")


# ============================================================
# 1. DATA GENERATION & MODEL TRAINING (CACHED)
# ============================================================

@st.cache_data
def generate_pricing_data(n_products=5, n_days=365, seed=42):
    np.random.seed(seed)

    product_ids = [f"P{i+1}" for i in range(n_products)]
    data = []

    for pid in product_ids:
        base_price = np.random.uniform(5, 50)      # base price per product
        base_demand = np.random.randint(50, 300)   # average quantity

        for day in range(n_days):
            date = pd.Timestamp("2023-01-01") + pd.Timedelta(days=day)

            # Simulate dynamic price with some noise
            price = base_price + np.random.normal(scale=2)
            price = max(1, price)  # no negative or zero

            # Demand curve: higher price → lower demand, with seasonality
            weekday = date.weekday()
            seasonal_factor = 1.2 if weekday in [4, 5] else 1.0  # Fri/Sat

            demand = (
                base_demand * seasonal_factor
                - 3 * (price - base_price)        # price sensitivity
                + np.random.normal(scale=10)      # noise
            )
            demand = max(0, demand)

            unit_cost = base_price * 0.4

            data.append({
                "date": date,
                "product_id": pid,
                "price": round(price, 2),
                "quantity": round(demand),
                "unit_cost": round(unit_cost, 2),
                "weekday": weekday
            })

    df = pd.DataFrame(data)
    return df


@st.cache_resource
def train_demand_model(df: pd.DataFrame):
    # One-hot encode product and weekday
    df_model = pd.get_dummies(df, columns=["product_id", "weekday"], drop_first=True)

    feature_cols = [c for c in df_model.columns if c not in ["date", "quantity"]]
    X = df_model[feature_cols]
    y = df_model["quantity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    metrics = {"rmse": rmse, "r2": r2}
    return model, df_model, feature_cols, metrics


df = generate_pricing_data()
model, df_model, feature_cols, metrics = train_demand_model(df)

product_ids = sorted(df["product_id"].unique())


# ============================================================
# 2. HELPER FUNCTIONS FOR SIMULATION & OPTIMIZATION
# ============================================================

def simulate_demand(product_id: str, price: float, date: pd.Timestamp) -> float:
    """
    Use the trained model to predict demand for a given product, price, and date.
    """
    weekday = date.weekday()

    # Start with all zeros for all features
    row = {feat: 0 for feat in feature_cols}

    # Set core numeric features
    row["price"] = price
    row["unit_cost"] = float(df[df["product_id"] == product_id]["unit_cost"].iloc[0])

    # Set product dummy if exists (due to drop_first there may be no column for first product)
    prod_col = f"product_id_{product_id}"
    if prod_col in row:
        row[prod_col] = 1

    # Set weekday dummy if exists
    weekday_col = f"weekday_{weekday}"
    if weekday_col in row:
        row[weekday_col] = 1

    row_df = pd.DataFrame([row])[feature_cols]
    demand_pred = model.predict(row_df)[0]
    return max(0.0, float(demand_pred))


def profit_for_price(product_id: str, price: float, date: pd.Timestamp) -> float:
    """
    Compute expected profit for a given product and price.
    """
    quantity_pred = simulate_demand(product_id, price, date)
    unit_cost = float(df[df["product_id"] == product_id]["unit_cost"].iloc[0])
    profit = (price - unit_cost) * quantity_pred
    return float(profit)


def find_optimal_price(
    product_id: str,
    date: pd.Timestamp,
    price_min: float,
    price_max: float,
    n_points: int = 50
):
    """
    Brute-force search over a range of prices to find the price
    that maximizes expected profit.
    """
    prices = np.linspace(price_min, price_max, n_points)
    profits = []
    demands = []

    for p in prices:
        q = simulate_demand(product_id, p, date)
        pi = profit_for_price(product_id, p, date)
        demands.append(q)
        profits.append(pi)

    best_idx = int(np.argmax(profits))
    best_price = float(prices[best_idx])
    best_profit = float(profits[best_idx])
    best_demand = float(demands[best_idx])

    result = {
        "prices": prices,
        "profits": profits,
        "demands": demands,
        "best_price": best_price,
        "best_profit": best_profit,
        "best_demand": best_demand,
    }
    return result


# ============================================================
# 3. STREAMLIT UI
# ============================================================

st.sidebar.title("Dynamic Pricing")
section = st.sidebar.radio(
    "Go to:",
    ["Overview", "Exploration", "Price Optimization"]
)

# -------------------- Overview --------------------
if section == "Overview":
    st.title("💹 Dynamic Pricing Model – Demand & Profit Optimization")

    st.markdown(
        """
        This app demonstrates a **dynamic pricing** workflow:

        - Synthetic but realistic **price–demand data** for multiple products  
        - A **Random Forest** demand model trained on price, product, weekday, and cost  
        - A **profit optimization** routine to find the best price for a given product and date  

        Use the left navigation to explore the data and run pricing simulations.
        """
    )

    st.subheader("Model Performance")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("RMSE (units)", f"{metrics['rmse']:.2f}")
    with col2:
        st.metric("R² (test set)", f"{metrics['r2']:.3f}")

    st.markdown("---")

    st.subheader("Sample of Raw Data")
    st.dataframe(df.head())


# -------------------- Exploration --------------------
if section == "Exploration":
    st.title("📊 Price & Demand Exploration")

    col_top = st.columns(2)
    with col_top[0]:
        product_choice = st.selectbox(
            "Select a product:",
            options=product_ids,
            index=0
        )

    sample_df = df[df["product_id"] == product_choice]

    st.write(f"Data summary for **{product_choice}**")
    st.dataframe(sample_df.head())

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Price vs Quantity")
        fig, ax = plt.subplots()
        sns.scatterplot(data=sample_df, x="price", y="quantity", ax=ax, alpha=0.7)
        ax.set_xlabel("Price")
        ax.set_ylabel("Quantity")
        st.pyplot(fig)

    with col2:
        st.write("### Quantity over Time")
        fig, ax = plt.subplots()
        sample_df_sorted = sample_df.sort_values("date")
        ax.plot(sample_df_sorted["date"], sample_df_sorted["quantity"])
        ax.set_xlabel("Date")
        ax.set_ylabel("Quantity")
        fig.autofmt_xdate()
        st.pyplot(fig)


# -------------------- Price Optimization --------------------
if section == "Price Optimization":
    st.title("🧮 Price Optimization")

    # Basic inputs
    col_inputs = st.columns(3)

    with col_inputs[0]:
        product_choice = st.selectbox(
            "Product",
            options=product_ids,
            index=0
        )

    # Historical price range for the selected product
    hist = df[df["product_id"] == product_choice]
    hist_min_price = float(hist["price"].min())
    hist_max_price = float(hist["price"].max())

    with col_inputs[1]:
        target_date = st.date_input(
            "Target date",
            value=pd.Timestamp("2023-06-15").date()
        )
        target_ts = pd.Timestamp(target_date)

    with col_inputs[2]:
        st.write("Search price range")
        user_min = st.number_input(
            "Min price",
            min_value=0.5,
            max_value=300.0,
            value=max(1.0, round(hist_min_price * 0.8, 2)),
            step=0.5,
            key="price_min_input"
        )
        user_max = st.number_input(
            "Max price",
            min_value=1.0,
            max_value=300.0,
            value=round(hist_max_price * 1.2, 2),
            step=0.5,
            key="price_max_input"
        )

    st.caption(
        f"⚠ Historical price range for {product_choice}: "
        f"{hist_min_price:.2f} – {hist_max_price:.2f}"
    )

    st.markdown("---")

    if st.button("Run Optimization"):
        # Clamp search range to historical-ish range
        search_min = max(user_min, hist_min_price * 0.8)
        search_max = min(user_max, hist_max_price * 1.2)

        if search_max <= search_min:
            st.error(
                f"Search range is invalid. Try values between "
                f"{hist_min_price*0.8:.2f} and {hist_max_price*1.2:.2f}."
            )
        else:
            with st.spinner("Running optimization..."):
                opt = find_optimal_price(
                    product_id=product_choice,
                    date=target_ts,
                    price_min=search_min,
                    price_max=search_max,
                    n_points=60
                )

            col_res1, col_res2, col_res3 = st.columns(3)
            with col_res1:
                st.metric("Optimal price", f"{opt['best_price']:.2f}")
            with col_res2:
                st.metric("Expected demand", f"{opt['best_demand']:.1f} units")
            with col_res3:
                st.metric("Expected profit", f"{opt['best_profit']:.2f}")

            # Profit vs Price
            st.markdown("### Profit vs Price")
            fig, ax = plt.subplots()
            ax.plot(opt["prices"], opt["profits"], label="Profit curve")
            ax.axvline(opt["best_price"], color="red", linestyle="--", label="Optimal price")

            # Shade historical range
            ax.axvspan(hist_min_price, hist_max_price, color="gray", alpha=0.15,
                       label="Historical price range")

            ax.set_xlabel("Price")
            ax.set_ylabel("Expected Profit")
            ax.legend()
            st.pyplot(fig)

            # Demand vs Price
            st.markdown("### Demand vs Price")
            fig2, ax2 = plt.subplots()
            ax2.plot(opt["prices"], opt["demands"], label="Demand curve")
            ax2.axvline(opt["best_price"], color="red", linestyle="--", label="Optimal price")
            ax2.axvspan(hist_min_price, hist_max_price, color="gray", alpha=0.15,
                        label="Historical price range")
            ax2.set_xlabel("Price")
            ax2.set_ylabel("Expected Demand")
            ax2.legend()
            st.pyplot(fig2)
