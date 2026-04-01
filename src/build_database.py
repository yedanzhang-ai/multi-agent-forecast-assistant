"""ETL script to build the SQLite database from CSV forecast data and JSON hyperparameters."""

import sqlite3
import pandas as pd
import numpy as np
import json
from config import PATHS


class SqlDb:
    """Loads forecast CSVs and hyperparameter JSON into a SQLite database."""

    def __init__(self) -> None:
        self.db_path = PATHS['database']
        self.data_dir = PATHS['data_dir']   

    def store_forecasts(self, conn) -> None:
        """Load backtest and test forecast CSVs into the 'forecast' table."""
        backtest_forecast_df = pd.read_csv(f"{self.data_dir}/tuned_models_backtest_forecasts.csv")
        test_forecast_df = pd.read_csv(f"{self.data_dir}/best_model_test_forecasts.csv")
        backtest_forecast_df['forecast_type'] = 'backtest'
        test_forecast_df['forecast_type'] = 'test'

        forecasts_df = pd.concat([backtest_forecast_df, test_forecast_df])
        forecasts_df['actual'] = forecasts_df['actual'].astype('float')
        forecasts_df['forecast'] = forecasts_df['forecast'].astype('float')
        forecasts_df['date'] = pd.to_datetime(forecasts_df['date'])    
        forecasts_df = forecasts_df[['dept_id', 'store_id', 'date', 'actual', 'model_name', 'forecast_type', 'forecast']]
        forecasts_df.to_sql(name='forecast', con=conn, if_exists='replace')
        
    def store_performance(self, conn) -> None:
        """Load and pivot performance CSVs into the 'model_performance' table."""
        tuned_model_performance_df = pd.read_csv(f"{self.data_dir}/tuned_models_backtest_performance.csv")
        best_model_performance_df = pd.read_csv(f"{self.data_dir}/best_model_test_performance.csv")
        model_performance_df = pd.concat([tuned_model_performance_df, best_model_performance_df])
        model_performance_df.rename(columns={'model_score_type': 'test_type'}, inplace=True)
        model_performance_df_t = model_performance_df.melt(
            id_vars = ['model_type', 'model_name', 'test_type'],
            var_name = 'test_score', 
            value_name = 'test_score_value'
        )
        model_performance_df_t['test_score_value'] = np.round(model_performance_df_t['test_score_value'].astype('float'), 4)
        model_performance_df_t = model_performance_df_t[['model_type', 'model_name', 'test_type', 'test_score', 'test_score_value']]
        model_performance_df_t.to_sql(name='model_performance', con=conn, if_exists='replace')
        
    def store_hp(self, conn) -> None:
        """Load LightGBM best hyperparameters JSON into the 'model_tuned_hp' table."""
        with open(f"{self.data_dir}/lightgbm_best_params.json") as f:
            params = json.load(f)
        df = pd.DataFrame(params.items(), columns=['param_name', 'param_value'])
        df['model_type'] = 'ml'
        df['model_name'] = 'lightgbm'
        df = df[['model_type', 'model_name', 'param_name', 'param_value']]
        df.to_sql(name='model_tuned_hp', con=conn, if_exists='replace')
    
def main() -> None:
    """Build the SQLite database from all data sources."""
    
    db = SqlDb()
    conn = sqlite3.connect(db.db_path)
    db.store_forecasts(conn)
    db.store_performance(conn)
    db.store_hp(conn)
    conn.close()
    
if __name__ == '__main__':
    main()