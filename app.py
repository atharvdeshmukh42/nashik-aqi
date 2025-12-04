import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Modeling Libraries
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -------------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------------
st.set_page_config(page_title="Air Quality Forecaster", layout="wide")

# -------------------------------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------------------------------

def calc_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Avoid division by zero for MAPE
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        mape = np.nan_to_num(mape)  # replace nan/inf with 0
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mae, mape


def create_lag_features(series, n_lags=14):
    df_lag = pd.DataFrame({'y': series})
    for lag in range(1, n_lags + 1):
        df_lag[f'lag_{lag}'] = df_lag['y'].shift(lag)
    df_lag = df_lag.dropna()
    return df_lag


@st.cache_data
def load_data(file):
    try:
        df = pd.read_excel(file)
        # Ensure required columns exist
        required_cols = ['dt_time', 'pm2.5cnc', 'pm10cnc']
        if not all(col in df.columns for col in required_cols):
            return None, f"Excel file must contain columns: {required_cols}"
        
        # Basic preprocessing
        df = df[required_cols].copy()
        df['dt_time'] = pd.to_datetime(df['dt_time'])
        df = df.sort_values('dt_time').set_index('dt_time')
        df = df.dropna()
        return df, None
    except Exception as e:
        return None, str(e)


# -------------------------------------------------------------------------
# MODELING PIPELINE
# -------------------------------------------------------------------------

def train_and_evaluate(series, target_name, n_lags=14, test_size=30):
    """
    Trains multiple models on the series, evaluates them on a test set,
    and returns a metrics dataframe + a model_store used later for forecasting.
    """

    # -------- LENGTH CHECK (important!) --------
    min_len = test_size + n_lags + 1
    if len(series) < min_len:
        raise ValueError(
            f"Not enough data for {target_name}. "
            f"Need at least {min_len} rows, but got {len(series)}."
        )

    train_series = series.iloc[:-test_size]
    test_series = series.iloc[-test_size:]

    results = []
    model_store = {}

    # y_true for all models
    y_true = test_series.values

    # 1. Naive (Last Value)
    try:
        y_pred_naive = series.shift(1).iloc[-test_size:].values
        rmse, mae, mape = calc_metrics(y_true, y_pred_naive)
        results.append({"Model": "Naive (Last Value)", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store["Naive (Last Value)"] = {"type": "naive"}
    except Exception as e:
        st.warning(f"[{target_name}] Naive model failed: {e}")

    # 2. Moving Average (7)
    try:
        window = 7
        y_pred_ma = series.shift(1).rolling(window).mean().iloc[-test_size:].values
        rmse, mae, mape = calc_metrics(y_true, y_pred_ma)
        results.append({"Model": f"Moving Avg ({window})", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store[f"Moving Avg ({window})"] = {"type": "ma", "window": window}
    except Exception as e:
        st.warning(f"[{target_name}] Moving Average model failed: {e}")

    # 3. ARIMA
    try:
        arima_order = (2, 1, 2)
        arima_model = ARIMA(train_series, order=arima_order)
        arima_res = arima_model.fit()
        arima_pred = arima_res.forecast(steps=test_size)
        rmse, mae, mape = calc_metrics(y_true, arima_pred.values)
        results.append({"Model": "ARIMA(2,1,2)", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store["ARIMA(2,1,2)"] = {"type": "arima", "order": arima_order}
    except Exception as e:
        st.warning(f"[{target_name}] ARIMA failed: {e}")

    # 4. Prophet
    try:
        df_prophet = pd.DataFrame({'ds': train_series.index, 'y': train_series.values})
        m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        m.fit(df_prophet)
        future = m.make_future_dataframe(periods=test_size, freq='D')
        forecast = m.predict(future)
        prophet_pred = forecast['yhat'].values[-test_size:]
        rmse, mae, mape = calc_metrics(y_true, prophet_pred)
        results.append({"Model": "Prophet", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store["Prophet"] = {"type": "prophet"}
    except Exception as e:
        st.warning(f"[{target_name}] Prophet failed: {e}")

    # ---- ML Data Prep ----
    try:
        df_lag = create_lag_features(series, n_lags=n_lags)
        X = df_lag.drop('y', axis=1).values
        y = df_lag['y'].values

        # Check again to avoid empty splits
        if len(df_lag) <= test_size:
            raise ValueError(
                f"After creating lags, not enough data for ML models. "
                f"Got {len(df_lag)} rows for {target_name}, need more than test_size={test_size}."
            )

        X_train_ml, X_test_ml = X[:-test_size], X[-test_size:]
        y_train_ml, y_test_ml = y[:-test_size], y[-test_size:]
    except Exception as e:
        st.warning(f"[{target_name}] ML data prep failed: {e}")
        # If ML prep fails, just return what we have so far
        results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
        return results_df, model_store

    # 5. Random Forest
    try:
        rf = RandomForestRegressor(n_estimators=200, random_state=42)
        rf.fit(X_train_ml, y_train_ml)
        rf_pred = rf.predict(X_test_ml)
        rmse, mae, mape = calc_metrics(y_test_ml, rf_pred)
        results.append({"Model": "Random Forest", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store["Random Forest"] = {"type": "rf", "model": rf, "n_lags": n_lags}
    except Exception as e:
        st.warning(f"[{target_name}] Random Forest failed: {e}")

    # 6. XGBoost
    try:
        xgb = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='reg:squarederror',
            random_state=42,
        )
        xgb.fit(X_train_ml, y_train_ml)
        xgb_pred = xgb.predict(X_test_ml)
        rmse, mae, mape = calc_metrics(y_test_ml, xgb_pred)
        results.append({"Model": "XGBoost", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store["XGBoost"] = {"type": "xgb", "model": xgb, "n_lags": n_lags}
    except Exception as e:
        st.warning(f"[{target_name}] XGBoost failed: {e}")

    # 7. LSTM
    try:
        X_train_lstm = X_train_ml.reshape((X_train_ml.shape[0], n_lags, 1))
        X_test_lstm = X_test_ml.reshape((X_test_ml.shape[0], n_lags, 1))

        lstm_model = Sequential()
        lstm_model.add(LSTM(50, input_shape=(n_lags, 1)))
        lstm_model.add(Dense(1))
        lstm_model.compile(optimizer='adam', loss='mse')

        # Fewer epochs for speed inside Streamlit
        lstm_model.fit(X_train_lstm, y_train_ml, epochs=30, batch_size=16, verbose=0)

        lstm_pred = lstm_model.predict(X_test_lstm, verbose=0).flatten()
        rmse, mae, mape = calc_metrics(y_test_ml, lstm_pred)
        results.append({"Model": "LSTM", "RMSE": rmse, "MAE": mae, "MAPE": mape})
        model_store["LSTM"] = {"type": "lstm", "model": lstm_model, "n_lags": n_lags}
    except Exception as e:
        st.warning(f"[{target_name}] LSTM failed: {e}")

    if len(results) == 0:
        st.error(f"No models were successfully trained for {target_name}.")
        return pd.DataFrame(columns=["Model", "RMSE", "MAE", "MAPE"]), model_store

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    return results_df, model_store


def generate_forecasts(series, model_store, n_days=30):
    """
    Generates n_days future forecast for all trained models.
    Re-fits stat models on full data. Uses recursive strategy for ML models.
    """
    last_date = series.index.max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=n_days, freq='D')

    forecast_data = {'Date': future_dates}

    for name, info in model_store.items():
        m_type = info['type']
        preds = []

        try:
            if m_type == 'naive':
                last_val = series.iloc[-1]
                preds = [last_val] * n_days

            elif m_type == 'ma':
                win = info['window']
                last_avg = series.tail(win).mean()
                preds = [last_avg] * n_days

            elif m_type == 'arima':
                full_mod = ARIMA(series, order=info['order']).fit()
                preds = full_mod.forecast(steps=n_days).values

            elif m_type == 'prophet':
                df_full = pd.DataFrame({'ds': series.index, 'y': series.values})
                m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
                m.fit(df_full)
                fut = m.make_future_dataframe(periods=n_days, freq='D')
                fcst = m.predict(fut)
                preds = fcst['yhat'].values[-n_days:]

            elif m_type in ['rf', 'xgb', 'lstm']:
                model = info['model']
                n_lags = info['n_lags']
                history = list(series.values)

                curr_preds = []
                for _ in range(n_days):
                    if len(history) < n_lags:
                        # not enough history: break early
                        break

                    input_seq = np.array(history[-n_lags:])

                    if m_type == 'lstm':
                        x_in = input_seq.reshape(1, n_lags, 1)
                        val = model.predict(x_in, verbose=0)[0, 0]
                    else:
                        x_in = input_seq.reshape(1, -1)
                        val = model.predict(x_in)[0]

                    curr_preds.append(val)
                    history.append(val)

                preds = np.array(curr_preds)

            else:
                # unknown type, skip
                continue

            if len(preds) == 0:
                continue

            # Ensure length n_days (pad/truncate if needed)
            if len(preds) < n_days:
                preds = list(preds) + [preds[-1]] * (n_days - len(preds))
            preds = np.array(preds[:n_days])

            forecast_data[name] = preds

        except Exception as e:
            st.warning(f"Forecast generation failed for {name}: {e}")

    fcst_df = pd.DataFrame(forecast_data).set_index('Date')
    return fcst_df


# -------------------------------------------------------------------------
# APP UI
# -------------------------------------------------------------------------

st.title("🏭 Air Quality Forecasting App")
st.markdown(
    "Upload your Excel sheet containing `dt_time`, `pm2.5cnc`, and `pm10cnc` "
    "columns to generate forecasts."
)

# Upload
uploaded_file = st.file_uploader("Upload Excel File", type=['xlsx'])

if uploaded_file:
    df, err = load_data(uploaded_file)

    if err:
        st.error(err)
    else:
        st.success("File uploaded successfully!")

        # Show data summary
        with st.expander("View Raw Data", expanded=False):
            st.dataframe(df.head(), width="stretch")
            st.write(f"Date Range: {df.index.min().date()} to {df.index.max().date()}")
            st.write(f"Total Rows: {len(df)}")

        # Historical plot
        st.subheader("Historical Data Overview")
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=df.index, y=df['pm2.5cnc'], name='PM2.5'))
        fig_hist.add_trace(go.Scatter(x=df.index, y=df['pm10cnc'], name='PM10'))
        fig_hist.update_layout(
            title="PM2.5 and PM10 Concentration Over Time",
            xaxis_title="Date",
            yaxis_title="Concentration",
        )
        st.plotly_chart(fig_hist, width="stretch")

        # Training button
        if st.button("Train Models & Forecast (30 Days)", type="primary"):
            targets = ['pm2.5cnc', 'pm10cnc']
            target_labels = ['PM2.5', 'PM10']

            tabs = st.tabs(["PM2.5 Forecasts", "PM10 Forecasts"])

            for i, target in enumerate(targets):
                label = target_labels[i]

                with tabs[i]:
                    st.markdown(f"### Analysis for {label}")

                    try:
                        with st.spinner(f"Training models for {label}..."):
                            metrics_df, model_store = train_and_evaluate(
                                df[target], label, n_lags=14, test_size=30
                            )
                            if metrics_df.empty:
                                st.error(f"No metrics available for {label} (all models failed).")
                                continue

                            forecast_df = generate_forecasts(df[target], model_store, n_days=30)
                            if forecast_df.shape[1] == 0:
                                st.error(f"No forecasts generated for {label}.")
                                continue
                    except ValueError as ve:
                        # Catches "Not enough data" and similar
                        st.error(str(ve))
                        continue
                    except Exception as e:
                        st.error(f"Unexpected error while training {label} models: {e}")
                        continue

                    # 1. Metrics table
                    st.markdown("#### 1. Model Accuracy (Test Set)")
                    best_model = metrics_df.iloc[0]['Model']
                    st.info(f"🏆 Best performing model for {label}: **{best_model}**")

                    # Format only numeric columns to 2 decimal places (avoid the error you saw)
                    metrics_display = metrics_df.copy()
                    num_cols = metrics_display.select_dtypes(include="number").columns
                    metrics_display[num_cols] = metrics_display[num_cols].round(2)
                    st.dataframe(metrics_display, width="stretch")

                    # 2. Forecast plot
                    st.markdown("#### 2. 30-Day Forecast Visualization")
                    fig_fcst = go.Figure()

                    # Historical (last 60 days)
                    history_slice = df[target].iloc[-60:]
                    fig_fcst.add_trace(go.Scatter(
                        x=history_slice.index,
                        y=history_slice.values,
                        name='Historical (Last 60 days)',
                    ))

                    # Forecasts
                    for col in forecast_df.columns:
                        # Best model stands out
                        if col == best_model:
                            line_width = 3
                            dash = 'solid'
                            visible = True
                        else:
                            line_width = 1
                            dash = 'dot'
                            visible = "legendonly"

                        fig_fcst.add_trace(go.Scatter(
                            x=forecast_df.index,
                            y=forecast_df[col],
                            name=f"{col} (Forecast)",
                            line=dict(width=line_width, dash=dash),
                            visible=visible,
                        ))

                    fig_fcst.update_layout(
                        title=f"{label} - 30 Day Forecast Comparison",
                        xaxis_title="Date",
                        yaxis_title="Concentration",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig_fcst, width="stretch")

                    # 3. Forecast table
                    st.markdown("#### 3. Forecast Data")
                    forecast_display = forecast_df.copy()
                    num_cols_fc = forecast_display.select_dtypes(include="number").columns
                    forecast_display[num_cols_fc] = forecast_display[num_cols_fc].round(2)
                    st.dataframe(forecast_display, width="stretch")
