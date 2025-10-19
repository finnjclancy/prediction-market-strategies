"""
basic tests for weekend volatility analysis functions
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
import sys
import os

# add parent directory to path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import functions as f
import config


class TestDataFunctions:
    """test data fetching and caching"""
    
    def test_save_and_load_cache(self, tmp_path):
        """test saving and loading data cache"""
        # create sample data
        df = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [101, 102, 103],
            'low': [99, 100, 101],
            'close': [100.5, 101.5, 102.5],
            'volume': [1000, 1100, 1200]
        }, index=pd.date_range('2024-01-01', periods=3, freq='1min'))
        df.index.name = 'timestamp'
        
        # save cache
        cache_path = tmp_path / "test_cache.csv"
        f.save_data_cache(df, str(cache_path))
        
        # load cache
        loaded_df = f.load_data_cache(str(cache_path))
        
        assert loaded_df is not None
        assert len(loaded_df) == len(df)
        assert list(loaded_df.columns) == list(df.columns)
    
    def test_load_nonexistent_cache(self):
        """test loading cache that doesn't exist"""
        result = f.load_data_cache("nonexistent_file.csv")
        assert result is None


class TestWeekendIdentification:
    """test weekend period identification"""
    
    def test_identify_weekends(self):
        """test that weekends are correctly identified"""
        # create sample data spanning a weekend
        start = datetime(2024, 1, 5, 17, 0)  # friday 5pm
        est = pytz.timezone('America/New_York')
        start = est.localize(start)
        
        # create 1-minute data for 4 days
        dates = pd.date_range(start, periods=4*24*60, freq='1min', tz='America/New_York')
        df = pd.DataFrame({
            'open': np.random.uniform(40000, 42000, len(dates)),
            'high': np.random.uniform(40000, 42000, len(dates)),
            'low': np.random.uniform(40000, 42000, len(dates)),
            'close': np.random.uniform(40000, 42000, len(dates)),
            'volume': np.random.uniform(1000, 2000, len(dates))
        }, index=dates.tz_convert('UTC'))
        
        # ensure high is actually highest and low is lowest
        df['high'] = df[['open', 'close', 'high']].max(axis=1)
        df['low'] = df[['open', 'close', 'low']].min(axis=1)
        
        weekends = f.identify_weekends(df)
        
        assert len(weekends) >= 1
        assert 'start' in weekends[0]
        assert 'end' in weekends[0]
        assert 'open' in weekends[0]
        assert 'high' in weekends[0]
        assert 'low' in weekends[0]
        assert 'close' in weekends[0]
        assert 'range_pct' in weekends[0]


class TestStatistics:
    """test statistical calculations"""
    
    def test_calculate_percentile_time(self):
        """test percentile time calculation"""
        # create sample weekend data
        prices = [100, 105, 110, 105, 100, 95, 100, 105]
        df = pd.DataFrame({
            'open': prices,
            'high': [p + 1 for p in prices],
            'low': [p - 1 for p in prices],
            'close': prices,
            'volume': [1000] * len(prices)
        }, index=pd.date_range('2024-01-01', periods=len(prices), freq='1h'))
        
        result = f.calculate_percentile_time(df, 100)
        
        assert isinstance(result, dict)
        # should have some distribution across percentiles
        assert len(result) > 0
    
    def test_calculate_hit_probabilities(self):
        """test barrier hit probability calculation"""
        # create sample weekends
        weekends = [
            {
                'open': 100,
                'high': 105,
                'low': 95,
                'high_move_pct': 5.0,
                'low_move_pct': -5.0
            },
            {
                'open': 100,
                'high': 102,
                'low': 98,
                'high_move_pct': 2.0,
                'low_move_pct': -2.0
            }
        ]
        
        barriers = [1.0, 3.0, 6.0]
        result = f.calculate_hit_probabilities(weekends, barriers)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(barriers)
        assert 'barrier_pct' in result.columns
        assert 'prob_up' in result.columns
        assert 'prob_down' in result.columns
        assert all(result['prob_up'] >= 0) and all(result['prob_up'] <= 1)


class TestMonteCarlo:
    """test monte carlo simulation"""
    
    def test_run_monte_carlo(self):
        """test monte carlo simulation"""
        weekends = [
            {'return_pct': 1.5, 'high_move_pct': 3.0, 'low_move_pct': -2.0},
            {'return_pct': -1.0, 'high_move_pct': 2.5, 'low_move_pct': -3.5},
            {'return_pct': 0.5, 'high_move_pct': 1.8, 'low_move_pct': -1.5},
        ]
        
        result = f.run_monte_carlo(weekends, n_simulations=1000)
        
        assert 'returns' in result
        assert 'high_moves' in result
        assert 'low_moves' in result
        assert len(result['returns']) == 1000
        assert 'mean_return' in result
        assert 'std_return' in result


class TestOptionPricing:
    """test option pricing functions"""
    
    def test_price_one_touch_option(self):
        """test one-touch option pricing"""
        spot = 100
        upper_barrier = 105
        lower_barrier = 95
        time_to_expiry = 2.5 / 365  # 2.5 days
        volatility = 0.80  # 80% annual vol
        
        # test upper barrier
        price_up, prob_up = f.price_one_touch_option(
            spot, upper_barrier, time_to_expiry, volatility
        )
        assert 0 <= price_up <= 1
        assert 0 <= prob_up <= 1
        
        # test lower barrier
        price_down, prob_down = f.price_one_touch_option(
            spot, lower_barrier, time_to_expiry, volatility
        )
        assert 0 <= price_down <= 1
        assert 0 <= prob_down <= 1
    
    def test_calculate_one_touch_probabilities(self):
        """test one-touch probability calculation"""
        weekends = [
            {'return_pct': 1.5, 'high_move_pct': 3.0, 'low_move_pct': -2.0},
            {'return_pct': -1.0, 'high_move_pct': 2.5, 'low_move_pct': -3.5},
        ]
        
        barriers = [1.0, 2.0, 3.0]
        result = f.calculate_one_touch_probabilities(weekends, barriers)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(barriers)
        assert 'upper_touch_prob' in result.columns
        assert 'lower_touch_prob' in result.columns
        assert all(result['upper_touch_prob'] >= 0)
        assert all(result['upper_touch_prob'] <= 1)


def test_config_values():
    """test that config has required values"""
    assert hasattr(config, 'SYMBOL')
    assert hasattr(config, 'TIMEFRAME')
    assert hasattr(config, 'WEEKEND_START_DAY')
    assert hasattr(config, 'WEEKEND_START_HOUR')
    assert hasattr(config, 'WEEKEND_END_DAY')
    assert hasattr(config, 'WEEKEND_END_HOUR')
    assert hasattr(config, 'BARRIER_LEVELS')
    assert isinstance(config.BARRIER_LEVELS, list)
    assert len(config.BARRIER_LEVELS) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

