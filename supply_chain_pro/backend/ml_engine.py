"""backend/ml_engine.py — XGBoost forecasting + Isolation Forest anomaly detection"""
import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.ensemble import IsolationForest, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer time-series + contextual features."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # time features
    df["day_of_week"]  = df["Date"].dt.dayofweek
    df["day_of_month"] = df["Date"].dt.day
    df["month"]        = df["Date"].dt.month
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)

    # festival encoding
    fest_map = {"None":0, "Holi":1, "Eid":2, "Diwali":3, "Christmas":2}
    df["festival_enc"] = df["Festival"].fillna("None").map(fest_map).fillna(0).astype(int)

    # contextual
    for col in ["Temperature","Daily_Customers","Items_Avail","Area"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median() if col in df.columns else 0)
        else:
            df[col] = 0

    # lag features
    daily = df.groupby("Date")["Sales"].sum().reset_index()
    daily = daily.sort_values("Date")
    for lag in [1, 3, 7]:
        daily[f"lag_{lag}"] = daily["Sales"].shift(lag)
    daily["rolling_7"] = daily["Sales"].rolling(7, min_periods=1).mean()
    daily["rolling_14"]= daily["Sales"].rolling(14, min_periods=1).mean()
    df = df.merge(daily[["Date","lag_1","lag_3","lag_7","rolling_7","rolling_14"]], on="Date", how="left")
    df = df.bfill().ffill().fillna(0)
    return df


FEATURE_COLS = [
    "day_of_week","day_of_month","month","week_of_year","is_weekend",
    "festival_enc","Temperature","Daily_Customers","Items_Avail",
    "lag_1","lag_3","lag_7","rolling_7","rolling_14",
]


def train_forecast_model(df: pd.DataFrame, forecast_days: int = 30,
                         model_type: str = "XGBoost") -> dict:
    df_feat = _build_features(df)
    daily   = df_feat.groupby("Date").agg({
        "Sales":"sum",
        **{c:"mean" for c in FEATURE_COLS if c in df_feat.columns},
    }).reset_index().sort_values("Date")

    available_features = [c for c in FEATURE_COLS if c in daily.columns]
    X = daily[available_features].fillna(0).values
    y = daily["Sales"].values

    # train / test split (last 20% as test)
    split = max(int(len(X) * 0.8), 1)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if model_type == "XGBoost":
        model = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08,
            max_depth=4, subsample=0.85,
            random_state=42,
        )
    else:
        model = LinearRegression()

    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test) if len(X_test) > 0 else y_train

    mae  = mean_absolute_error(y_test, y_pred_test) if len(y_test) > 0 else 0
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test)) if len(y_test) > 0 else 0
    r2   = r2_score(y_test, y_pred_test) if len(y_test) > 0 else 0

    # generate future rows (simple extrapolation of features)
    last_date  = daily["Date"].max()
    last_row   = daily[available_features].iloc[-1].values
    future_preds, future_dates = [], []
    for i in range(1, forecast_days + 1):
        fd = last_date + timedelta(days=i)
        future_dates.append(fd)
        future_preds.append(float(model.predict(last_row.reshape(1, -1))[0]))

    # confidence interval (simple ±RMSE heuristic)
    std_est = rmse if rmse > 0 else np.std(y) * 0.15
    upper = [v + 1.96 * std_est for v in future_preds]
    lower = [max(0, v - 1.96 * std_est) for v in future_preds]

    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        feature_importance = dict(zip(available_features, model.feature_importances_.round(4)))

    return {
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2},
        "actual_dates":   daily["Date"].tolist(),
        "actual_vals":    daily["Sales"].tolist(),
        "forecast_dates": future_dates,
        "forecast_vals":  future_preds,
        "upper": upper,
        "lower": lower,
        "feature_importance": feature_importance,
    }


def predict_demand(df: pd.DataFrame, days: int = 7) -> float:
    result = train_forecast_model(df, forecast_days=days)
    return float(np.mean(result["forecast_vals"]))


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Isolation Forest anomaly detection on daily sales."""
    df_feat = _build_features(df)
    daily   = df_feat.groupby("Date").agg({
        "Sales":"sum",
        "festival_enc":"max",
        "Temperature":"mean",
    }).reset_index()

    features = ["Sales","festival_enc","Temperature"]
    X = daily[features].fillna(0).values

    clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
    preds = clf.fit_predict(X)
    daily["anomaly"] = (preds == -1).astype(int)

    # merge back product info
    daily = daily.merge(
        df[["Date","Product"]].drop_duplicates("Date"), on="Date", how="left"
    )
    return daily
