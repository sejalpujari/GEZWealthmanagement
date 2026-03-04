import numpy as np
import os
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

         
MODEL_PATH = "investmentski_model.pkl"

FEATURE_COLUMNS = [
    "age_range",
    "country",
    "monthly_investment",
    "primary_goal",
    "time_horizon",
    "market_reaction",
    "risk_style",
    "experience",
    "existing_investments",
    "preferences"
]


# =========================================================
# Generate Training Data
# =========================================================
def generate_training_data(n_samples=2000):
    np.random.seed(42)

    age_ranges = ["18-24","25-34","35-44","45-54","55+"]
    countries = ["India","United States","United Kingdom","Canada","Australia","Singapore","Other"]

    monthly = [
        "₹5,000 – ₹20,000",
        "₹20,000 – ₹50,000",
        "₹50,000 – ₹1,00,000",
        "₹1,00,000 – ₹2,50,000",
        "More than ₹2,50,000",
        "It varies a lot"
    ]

    goals = [
        "Financial freedom / long-term wealth",
        "Retirement planning",
        "Buying a home or property",
        "Education (self or children)",
        "Generate passive income",
        "Short-term goal (car, travel, wedding, etc.)"
    ]

    horizons = [
        "Less than 3 years",
        "3–7 years",
        "7–12 years",
        "12–20 years",
        "20+ years (very long term)"
    ]

    reactions = [
        "Sell everything to stop the losses",
        "Sell some to reduce risk",
        "Hold steady — markets recover",
        "Buy more — it’s a discount",
        "I wouldn’t even check for months"
    ]

    risk = [
        "Very conservative (safety first)",
        "Conservative",
        "Moderate (balanced)",
        "Aggressive",
        "Very aggressive (high growth focus)"
    ]

    exp = [
        "Complete beginner — first time investing",
        "Beginner — tried small amounts",
        "Intermediate (know basics of stocks/MF/crypto)",
        "Advanced (actively manage portfolio)",
        "Very experienced / professional level"
    ]

    existing = [
        "None — only savings / FD / RD",
        "Mostly fixed deposits / recurring deposits",
        "Mutual funds and/or stocks",
        "Crypto or alternative assets",
        "Already diversified (stocks + MF + gold + others)"
    ]

    pref = [
        "Lowest possible fees & costs",
        "Ethical / sustainable / ESG focus",
        "Highest possible growth potential",
        "Capital preservation & low volatility",
        "Tax efficiency & optimization"
    ]

    X = np.array([
        np.random.choice(age_ranges,n_samples),
        np.random.choice(countries,n_samples),
        np.random.choice(monthly,n_samples),
        np.random.choice(goals,n_samples),
        np.random.choice(horizons,n_samples),
        np.random.choice(reactions,n_samples),
        np.random.choice(risk,n_samples),
        np.random.choice(exp,n_samples),
        np.random.choice(existing,n_samples),
        np.random.choice(pref,n_samples)
    ]).T


    # =========================================================
    # Smart Target Logic (realistic portfolio behavior)
    # =========================================================
    risk_score = np.array([risk.index(v) for v in X[:,6]])
    horizon_score = np.array([horizons.index(v) for v in X[:,4]])
    exp_score = np.array([exp.index(v) for v in X[:,7]])

    stocks = np.clip(40 + risk_score*8 + horizon_score*3 + exp_score*4 + np.random.normal(0,5,n_samples),0,100)
    bonds = np.clip(50 - risk_score*7 - horizon_score*2 + np.random.normal(0,5,n_samples),0,100)
    crypto = np.clip(2 + risk_score*3 + exp_score*2 + np.random.normal(0,2,n_samples),0,30)
    esg = np.clip(5 + (X[:,9]=="Ethical / sustainable / ESG focus")*25 + np.random.normal(0,4,n_samples),0,40)
    realestate = np.clip(10 + horizon_score*2 + np.random.normal(0,3,n_samples),0,30)
    gold = np.clip(8 + (risk_score<2)*10 + np.random.normal(0,3,n_samples),0,25)

    total = stocks+bonds+crypto+esg+realestate+gold
    cash = np.clip(100-total,0,40)

    y = np.column_stack([stocks,bonds,crypto,esg,realestate,gold,cash])

    return X,y

import numpy as npzz
import numpy as np

def detect_outliers_zscore(y):
    mean = y.mean(axis=0)
    std = y.std(axis=0)

    # replace zeros to prevent divide by zero
    std_safe = np.where(std == 0, 1e-8, std)

    z = np.abs((y - mean) / std_safe)

    outliers = (z > 3)

    print("Std per column:", std)
    print("Total outlier values:", np.sum(outliers))
    print("Rows containing outliers:", np.sum(np.any(outliers, axis=1)))


# =========================================================
# Build Model Pipeline
# =========================================================
def build_pipeline():

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(range(10)))
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", MultiOutputRegressor(
            GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            )
        ))
    ])

    return model


# =========================================================
# Evaluate Model
# =========================================================
def evaluate_model(model, X_test, y_test):

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("\n📊 MODEL EVALUATION")
    print("--------------------")
    print("MAE:", round(mae,3))
    print("MSE:", round(mse,3))
    print("R² :", round(r2,3))

def detect_outliers_zscore(y):
    z = np.abs((y - y.mean(axis=0)) / y.std(axis=0))
    outliers = (z > 3)
    print("Total outlier values:", np.sum(outliers))
    print("Rows containing outliers:", np.sum(np.any(outliers, axis=1)))


# =========================================================
# Load or Train Model
# =========================================================
def load_and_train_model():

    global model, ASSET_NAMES, ASSET_COLORS

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("✅ Loaded saved model")

    else:
        print("🚀 Training new model...")

        X,y = generate_training_data()
        detect_outliers_zscore(y)
        

        X_train,X_test,y_train,y_test = train_test_split(
            X,y,test_size=0.2,random_state=42
        )

        model = build_pipeline()
        model.fit(X_train,y_train)

        evaluate_model(model,X_test,y_test)

        joblib.dump(model,MODEL_PATH)
        print("💾 Model saved")
    


    # Metadata
    ASSET_NAMES = [
        "Stocks/ETFs",
        "Bonds",
        "Cryptocurrency",
        "ESG Assets",
        "Real Estate",
        "Gold",
        "Cash/Savings"
    ]

    ASSET_COLORS = [
        "#3b82f6",
        "#10b981",
        "#f59e0b",
        "#8b5cf6",
        "#ec4899",
        "#eab308",
        "#6b7280"
    ]

# =========================================================
# Run standalone
# =========================================================
if __name__ == "__main__":
    load_and_train_model()
