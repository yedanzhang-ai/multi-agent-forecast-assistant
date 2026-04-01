# Lessons Learned

* Statistical models such as ARIMA, SARIMA, and Prophet do not scale well because they are local models — one model must be trained per time series. Using automatic parameter search (such as auto-ARIMA) to find the best seasonality parameters for each series makes training extremely slow across large portfolios. Parallel jobs help but the overall process is still time-consuming.



* Machine learning models and deep learning models scale better because they are global models — one model is trained across all time series simultaneously, learning shared patterns while using series-level features to differentiate individual behavior.



* Machine learning models such as LightGBM and XGBoost can outperform deep learning models when time series have limited history or when the portfolio is not large enough for deep learning models to learn generalizable patterns. Feature engineering quality becomes the primary driver of accuracy in this regime.



* TCN can struggle when time series in the portfolio have very different patterns, seasonalities, and properties. Its convolutional filters learn fixed-length patterns that may not generalize well across highly heterogeneous series. TFT handles heterogeneity better through its variable selection network and attention mechanism, but even TFT requires sufficient data to learn which variables matter for each series type.



* Unit-free metrics such as SMAPE, MASE, and RMSSE are appropriate for comparing model performance across multiple time series with different scales. Metrics like RMSE are scale-dependent and cannot be meaningfully averaged across series with very different demand volumes.

