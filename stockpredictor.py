# -*- coding: utf-8 -*-

"""

# 1) INSTALL LIBRARIES (run once per runtime)
!pip install -U yfinance mplfinance pandas numpy scikit-learn matplotlib

# 2) IMPORT LIBRARIES
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import mplfinance as mpf

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")
pd.options.display.width = 180

# 3) USER SETTINGS (EDIT THESE)
stock_code = "AAPL"                # examples: "AAPL", "MSFT", "TSLA", "RELIANCE.NS", "INFY.NS"
start_date = "2018-01-01"
end_date = None                    # None = today
test_rows = 200                    # last N rows used as test (time-based split)
days_ahead = 5                     # forecast next N business days
save_files = True                  # save CSV/PNG files
out_folder = Path("outputs")
out_folder.mkdir(exist_ok=True)

# 4) DOWNLOAD DATA FROM YAHOO + QUICK LOOK
def get_data(code, start, end=None):
    end = end or datetime.today().strftime("%Y-%m-%d")
    data = yf.download(code, start=start, end=end, progress=False, auto_adjust=False)
    if data.empty:
        raise ValueError("No data downloaded. Check the stock code or date range.")
    data.index = pd.to_datetime(data.index)
    return data.sort_index()

print(f"Downloading data for: {stock_code}")
raw = get_data(stock_code, start_date, end_date)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.droplevel(1)
print("Date range:", raw.index[0].date(), "to", raw.index[-1].date())
print("\nHead:")
print(raw.head(3))
print("\nColumns:", list(raw.columns))

# 5) MAKE FEATURES (simple, readable)
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()

    # basic returns
    x["ret_1"] = x["Close"].pct_change(1)
    x["ret_5"] = x["Close"].pct_change(5)
    x["ret_10"] = x["Close"].pct_change(10)

    # moving averages and std
    for w in [5, 10, 20, 50, 100, 200]:
        x[f"ma_{w}"] = x["Close"].rolling(w).mean()
        x[f"std_{w}"] = x["Close"].rolling(w).std()

    # EMA
    for w in [12, 26]:
        x[f"ema_{w}"] = x["Close"].ewm(span=w, adjust=False).mean()

    # RSI(14)
    change = x["Close"].diff()
    up = change.clip(lower=0)
    down = -1 * change.clip(upper=0)
    rs = up.rolling(14).mean() / (down.rolling(14).mean() + 1e-9)
    x["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    macd_fast = x["Close"].ewm(span=12, adjust=False).mean()
    macd_slow = x["Close"].ewm(span=26, adjust=False).mean()
    x["macd"] = macd_fast - macd_slow
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()

    # Bollinger
    ma20 = x["Close"].rolling(20).mean().astype(float)
    sd20 = x["Close"].rolling(20).std().astype(float)
    x["bb_up"] = (ma20 + 2*sd20).astype(float)
    x["bb_down"] = (ma20 - 2*sd20).astype(float)
    x["bb_w"] = ((x["bb_up"] - x["bb_down"]) / (ma20 + 1e-9)).astype(float)

    # position in window
    for w in [20, 60, 120, 252]:
        min_w = x["Close"].rolling(w).min()
        max_w = x["Close"].rolling(w).max()
        x[f"pos_{w}"] = (x["Close"] - min_w) / (max_w - min_w + 1e-9)

    # intraday spreads + gap
    if {"High","Low","Open"}.issubset(x.columns):
        x["hl_spread"] = (x["High"] - x["Low"]) / (x["Close"] + 1e-9)
        x["oc_gap"] = (x["Open"] - x["Close"].shift(1)) / (x["Close"].shift(1) + 1e-9)

    # ATR(14)
    if {"High","Low"}.issubset(x.columns):
        prev_close = x["Close"].shift(1)
        tr = pd.concat([
            x["High"] - x["Low"],
            (x["High"] - prev_close).abs(),
            (x["Low"] - prev_close).abs()
        ], axis=1).max(axis=1)
        x["atr_14"] = tr.rolling(14).mean()

    # volume features
    if "Volume" in x.columns:
        move = np.sign(x["Close"].diff()).fillna(0.0)
        x["obv"] = (move * x["Volume"]).fillna(0).cumsum()
        x["vol_ma20"] = x["Volume"].rolling(20).mean()
        x["vol_chg5"] = x["Volume"].pct_change(5)

    # target: next-day close
    x["target"] = x["Close"].shift(-1)

    return x.dropna()

feat = make_features(raw)
feature_names = [c for c in feat.columns if c != "target"]

# 6) TRAIN / TEST SPLIT (time-based)
def split_xy(df_feat: pd.DataFrame, test_rows: int):
    X = df_feat[feature_names].values
    y = df_feat["target"].values
    split = len(df_feat) - test_rows
    if split <= 0:
        raise ValueError("test_rows too large for the dataset.")
    return X[:split], y[:split], X[split:], y[split:], split

X_train, y_train, X_test, y_test, split_idx = split_xy(feat, test_rows)

# 7) TRAIN MODELS (RF + GBDT)
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred=rf.predict(X_test)

gb = GradientBoostingRegressor(random_state=42)
gb.fit(X_train, y_train)
y_pred=gb.predict(X_test)

# 8) EVALUATE MODELS
def evaluate(model, Xtr, ytr, Xte, yte, name="model"):
    y_pred = model.predict(Xte)
    mae = mean_absolute_error(yte, y_pred)
    r2 = r2_score(yte, y_pred)
    print(f"{name}: MAE={mae:.4f}, R2={r2:.4f}")
    return y_pred, mae, r2

y_pred_rf, mae_rf, r2_rf = evaluate(rf, X_train, y_train, X_test, y_test, "RandomForest")
y_pred_gb, mae_gb, r2_gb = evaluate(gb, X_train, y_train, X_test, y_test, "GBDT")

best_model = rf if mae_rf <= mae_gb else gb
best_name = "RandomForest" if best_model is rf else "GBDT"
print(f"\nBest model selected: {best_name}")

# 9) FORECAST NEXT N BUSINESS DAYS (stable + simple)
def forecast_next_days(model, df_raw: pd.DataFrame, days: int, feat_cols) -> pd.DataFrame:
    future_df = df_raw.copy()
    preds = []
    for _ in range(days):
        local_feat = make_features(future_df)
        missing = [c for c in feat_cols if c not in local_feat.columns]
        if missing:
            raise ValueError(f"Missing features during forecast: {missing}")
        x_last = local_feat[feat_cols].iloc[-1:].values
        next_close = float(model.predict(x_last)[0])
        preds.append(next_close)

        # build next row from last row; set O/H/L/C to predicted close (simple choice)
        last_row = future_df.iloc[-1].to_dict()
        last_row["Close"] = next_close
        for col in ["Open","High","Low","Adj Close"]:
            if col in last_row:
                last_row[col] = next_close

        next_date = future_df.index[-1] + pd.tseries.offsets.BDay(1)
        new_row = pd.DataFrame([last_row], index=[next_date])
        new_row = new_row[future_df.columns] # keep same column order
        future_df = pd.concat([future_df, new_row]) # append
    idx = [df_raw.index[-1] + pd.tseries.offsets.BDay(i) for i in range(1, days+1)]
    return pd.DataFrame({"Predicted_Close": preds}, index=pd.to_datetime(idx))

future = forecast_next_days(best_model, raw, days_ahead, feature_names)
print(f"\nNext {days_ahead} business days forecast:\n")
print(future)

# 10) PLOT: PREDICTION vs ACTUAL (test part)
plt.figure(figsize=(10,5))
plt.plot(feat.index[split_idx:], y_test, label="Actual (Test)")
plt.plot(feat.index[split_idx:], (y_pred_rf if best_model is rf else y_pred_gb), label=f"Predicted ({best_name})")
plt.title(f"{stock_code} — Test Actual vs Predicted")
plt.xlabel("Date"); plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
if save_files:
    plt.savefig(out_folder / f"{stock_code}_test_pred_vs_actual.png", dpi=150)
plt.show()

# 11) PLOT CANDLESTICK + FORECAST OVERLAY
last_days = 60   # show last 60 days only
data = raw.tail(last_days).copy()   # pick last 60 days from raw data
print("y_pred length: ",len(y_pred))
future_days = 60

# make future dates for forecast
future_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1),
                             periods=future_days,
                             freq="B")   # B = business days (no weekends)
print("future_dates length ",len(future_dates))

# put forecast values into a series with these future dates
forecast_series = pd.Series(y_pred[:future_days], index=future_dates)

# extend the data index with future dates(so mplfinance can align properly)
data_extended = pd.concat([data,pd.DataFrame(index=future_dates)])

# plot candlestick first
ap = [mpf.make_addplot(forecast_series, type="line", color="red", marker="o")]

mpf.plot(data,
         type="candle",
         style="yahoo",
         volume=True,
         addplot=ap,
         title=f"{stock_code} - Last {last_days} days with Forecast",
         figsize=(12,8))

# 12) SAVE CSVs + SUMMARY REPORT
if save_files:
    # features (all)
    feat.to_csv(out_folder / f"{stock_code}_features.csv")
    # test predictions
    pd.DataFrame({
        "Date": feat.index[split_idx:],
        "Actual_Close": y_test,
        "Predicted_Close": (y_pred_rf if best_model is rf else y_pred_gb)
    }).to_csv(out_folder / f"{stock_code}_test_predictions.csv", index=False)
    # future forecast
    future.to_csv(out_folder / f"{stock_code}_forecast_next_{days_ahead}d.csv")
    print(f"\nSaved CSV/PNG files to: {out_folder.resolve()}")

print("\n================ SUMMARY ================ ")
print(f"Stock : {stock_code}")
print(f"Data range : {raw.index[0].date()} to {raw.index[-1].date()}")
print(f"Best model : {best_name}")
print(f"Test MAE : {(mae_rf if best_model is rf else mae_gb):.4f}")
print(f"Test R2 : {(r2_rf if best_model is rf else r2_gb):.4f}")
print("Next day forecast : {:.2f}".format(future['Predicted_Close'].iloc[0]))
print("==========================================")
