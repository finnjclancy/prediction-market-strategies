"""
core functions for weekend bitcoin volatility analysis
"""

import pandas as pd
import numpy as np
import ccxt
from datetime import datetime, timedelta
import pytz
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict
import os

import config


def fetch_btc_data(start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    fetch historical 1-minute btc/usdt data from binance
    
    args:
        start_date: start date in 'YYYY-MM-DD' format (optional)
        end_date: end date in 'YYYY-MM-DD' format (optional)
    
    returns:
        dataframe with ohlcv data
    """
    print(f"[debug] initializing {config.EXCHANGE} exchange...")
    print(f"[debug] fetching {config.SYMBOL} data from {config.EXCHANGE}...")
    
    try:
        exchange = ccxt.binance({
            'enableRateLimit': True,
        })
        print("[debug] exchange initialized successfully")
    except Exception as e:
        print(f"[error] failed to initialize exchange: {e}")
        raise
    
    # convert dates to timestamps
    if start_date:
        since = exchange.parse8601(f"{start_date}T00:00:00Z")
    else:
        # default to 2 years ago
        since = exchange.parse8601((datetime.now() - timedelta(days=730)).strftime("%Y-%m-%dT00:00:00Z"))
    
    all_candles = []
    current_since = since
    
    # binance limits to 1000 candles per request
    while True:
        try:
            candles = exchange.fetch_ohlcv(
                config.SYMBOL,
                timeframe=config.TIMEFRAME,
                since=current_since,
                limit=1000
            )
            
            if not candles:
                break
            
            all_candles.extend(candles)
            
            # update since to last candle timestamp
            current_since = candles[-1][0] + 60000  # add 1 minute in ms
            
            # check if we've reached end_date
            if end_date:
                end_ts = exchange.parse8601(f"{end_date}T23:59:59Z")
                if current_since > end_ts:
                    break
            
            # check if we've caught up to present
            if current_since > exchange.milliseconds():
                break
            
            print(f"fetched {len(all_candles)} candles so far...")
            
        except Exception as e:
            print(f"error fetching data: {e}")
            break
    
    # convert to dataframe
    df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    
    print(f"total candles fetched: {len(df)}")
    print(f"date range: {df.index[0]} to {df.index[-1]}")
    
    return df


def identify_weekends(df: pd.DataFrame) -> List[Dict]:
    """
    identify all weekend periods in the dataset
    weekend = friday 5pm EST to monday 5am EST
    
    args:
        df: dataframe with price data
    
    returns:
        list of dicts containing weekend period info
    """
    print("identifying weekend periods...")
    
    # convert to EST timezone
    est = pytz.timezone(config.TIMEZONE)
    df_est = df.copy()
    df_est.index = df_est.index.tz_localize('UTC').tz_convert(est)
    
    weekends = []
    
    # find all fridays at 5pm
    friday_5pm = df_est[
        (df_est.index.dayofweek == config.WEEKEND_START_DAY) & 
        (df_est.index.hour == config.WEEKEND_START_HOUR) &
        (df_est.index.minute == 0)
    ]
    
    for start_time in friday_5pm.index:
        # calculate end time (monday 5am)
        end_time = start_time + timedelta(days=3, hours=12)  # fri 5pm + 3.5 days = mon 5am
        
        # get weekend data
        weekend_data = df_est[(df_est.index >= start_time) & (df_est.index <= end_time)]
        
        if len(weekend_data) > 0:
            open_price = weekend_data['open'].iloc[0]
            high_price = weekend_data['high'].max()
            low_price = weekend_data['low'].min()
            close_price = weekend_data['close'].iloc[-1]
            
            range_pct = ((high_price - low_price) / open_price) * 100
            return_pct = ((close_price - open_price) / open_price) * 100
            high_move_pct = ((high_price - open_price) / open_price) * 100
            low_move_pct = ((low_price - open_price) / open_price) * 100
            
            weekends.append({
                'start': start_time,
                'end': end_time,
                'open': open_price,
                'high': high_price,
                'low': low_price,
                'close': close_price,
                'range_pct': range_pct,
                'return_pct': return_pct,
                'high_move_pct': high_move_pct,
                'low_move_pct': low_move_pct,
                'data': weekend_data
            })
    
    print(f"found {len(weekends)} weekend periods")
    return weekends


def calculate_percentile_time(weekend_data: pd.DataFrame, open_price: float) -> Dict:
    """
    calculate time spent at different percentiles of the weekend range
    
    args:
        weekend_data: price data for the weekend
        open_price: starting price
    
    returns:
        dict with time percentages at different price levels
    """
    high = weekend_data['high'].max()
    low = weekend_data['low'].min()
    range_size = high - low
    
    if range_size == 0:
        return {}
    
    # calculate what percentile of the range each close price is at
    percentiles = ((weekend_data['close'] - low) / range_size) * 100
    
    # bin into deciles (0-10%, 10-20%, etc)
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    labels = [f"{bins[i]}-{bins[i+1]}%" for i in range(len(bins)-1)]
    
    percentile_bins = pd.cut(percentiles, bins=bins, labels=labels, include_lowest=True)
    time_distribution = percentile_bins.value_counts(normalize=True).sort_index() * 100
    
    return time_distribution.to_dict()


def calculate_hit_probabilities(weekends: List[Dict], barriers: List[float]) -> pd.DataFrame:
    """
    calculate empirical probability of hitting price barriers during weekends
    
    args:
        weekends: list of weekend period data
        barriers: list of barrier levels as % from starting price
    
    returns:
        dataframe with hit probabilities for each barrier level
    """
    print("calculating empirical hit probabilities...")
    
    results = []
    
    for barrier_pct in barriers:
        up_barrier_hit = 0
        down_barrier_hit = 0
        both_hit = 0
        neither_hit = 0
        
        for weekend in weekends:
            open_price = weekend['open']
            high_move = weekend['high_move_pct']
            low_move = weekend['low_move_pct']
            
            up_hit = high_move >= barrier_pct
            down_hit = low_move <= -barrier_pct
            
            if up_hit and down_hit:
                both_hit += 1
            elif up_hit:
                up_barrier_hit += 1
            elif down_hit:
                down_barrier_hit += 1
            else:
                neither_hit += 1
        
        total = len(weekends)
        
        results.append({
            'barrier_pct': barrier_pct,
            'up_only': up_barrier_hit,
            'down_only': down_barrier_hit,
            'both': both_hit,
            'neither': neither_hit,
            'prob_up': (up_barrier_hit + both_hit) / total,
            'prob_down': (down_barrier_hit + both_hit) / total,
            'prob_both': both_hit / total,
            'prob_neither': neither_hit / total
        })
    
    return pd.DataFrame(results)


def run_monte_carlo(weekends: List[Dict], n_simulations: int = None) -> Dict:
    """
    run monte carlo simulations based on historical weekend volatility
    
    args:
        weekends: list of weekend period data
        n_simulations: number of simulations to run
    
    returns:
        dict with simulation results
    """
    if n_simulations is None:
        n_simulations = config.MONTE_CARLO_SIMULATIONS
    
    print(f"running {n_simulations} monte carlo simulations...")
    
    np.random.seed(config.RANDOM_SEED)
    
    # calculate historical statistics
    returns = [w['return_pct'] for w in weekends]
    high_moves = [w['high_move_pct'] for w in weekends]
    low_moves = [w['low_move_pct'] for w in weekends]
    
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    mean_high = np.mean(high_moves)
    std_high = np.std(high_moves)
    mean_low = np.mean(low_moves)
    std_low = np.std(low_moves)
    
    # simulate weekend outcomes
    simulated_returns = np.random.normal(mean_return, std_return, n_simulations)
    simulated_highs = np.random.normal(mean_high, std_high, n_simulations)
    simulated_lows = np.random.normal(mean_low, std_low, n_simulations)
    
    # ensure highs are positive and lows are negative
    simulated_highs = np.abs(simulated_highs)
    simulated_lows = -np.abs(simulated_lows)
    
    return {
        'returns': simulated_returns,
        'high_moves': simulated_highs,
        'low_moves': simulated_lows,
        'mean_return': mean_return,
        'std_return': std_return,
        'mean_high': mean_high,
        'std_high': std_high,
        'mean_low': mean_low,
        'std_low': std_low
    }


def price_one_touch_option(
    spot: float,
    barrier: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float = None
) -> Tuple[float, float]:
    """
    price a one-touch barrier option using analytical formula
    
    args:
        spot: current price
        barrier: barrier price level
        time_to_expiry: time to expiry in years
        volatility: annualized volatility
        risk_free_rate: risk-free rate
    
    returns:
        tuple of (option_price, implied_probability)
    """
    if risk_free_rate is None:
        risk_free_rate = config.RISK_FREE_RATE
    
    # convert to log returns
    h = np.log(barrier / spot)
    
    # barrier option pricing formula
    mu = risk_free_rate - 0.5 * volatility ** 2
    lambda_param = (mu + np.sqrt(mu**2 + 2 * risk_free_rate * volatility**2)) / (volatility**2)
    
    # probability of hitting barrier
    if h > 0:  # upper barrier
        prob = (spot / barrier) ** (lambda_param - 1)
    else:  # lower barrier
        prob = (spot / barrier) ** (lambda_param + 1)
    
    # option price (discounted payout)
    option_price = prob * np.exp(-risk_free_rate * time_to_expiry)
    
    return option_price, prob


def calculate_one_touch_probabilities(
    weekends: List[Dict],
    barriers: List[float]
) -> pd.DataFrame:
    """
    calculate one-touch option implied probabilities for different barriers
    
    args:
        weekends: list of weekend period data
        barriers: list of barrier levels as % from starting price
    
    returns:
        dataframe with one-touch probabilities
    """
    print("calculating one-touch option probabilities...")
    
    # calculate historical volatility (annualized)
    returns = [w['return_pct'] for w in weekends]
    weekly_vol = np.std(returns) / 100  # convert % to decimal
    annual_vol = weekly_vol * np.sqrt(52)  # annualize (52 weeks per year)
    
    # weekend is ~2.5 days = 2.5/365 years
    time_to_expiry = 2.5 / 365
    
    results = []
    
    for barrier_pct in barriers:
        # assume starting at 100 for easier calculation
        spot = 100
        upper_barrier = spot * (1 + barrier_pct / 100)
        lower_barrier = spot * (1 - barrier_pct / 100)
        
        # price upper and lower one-touch options
        upper_price, upper_prob = price_one_touch_option(
            spot, upper_barrier, time_to_expiry, annual_vol
        )
        lower_price, lower_prob = price_one_touch_option(
            spot, lower_barrier, time_to_expiry, annual_vol
        )
        
        results.append({
            'barrier_pct': barrier_pct,
            'upper_touch_prob': upper_prob,
            'lower_touch_prob': lower_prob,
            'either_touch_prob': upper_prob + lower_prob - (upper_prob * lower_prob),
            'upper_option_price': upper_price,
            'lower_option_price': lower_price,
            'volatility': annual_vol
        })
    
    return pd.DataFrame(results)


def generate_visualizations(
    weekends: List[Dict],
    hit_probs: pd.DataFrame,
    mc_results: Dict,
    one_touch_probs: pd.DataFrame,
    output_dir: str
):
    """
    generate all visualizations for the analysis
    
    args:
        weekends: list of weekend period data
        hit_probs: empirical hit probabilities
        mc_results: monte carlo simulation results
        one_touch_probs: one-touch option probabilities
        output_dir: directory to save charts
    """
    print("generating visualizations...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 1. weekend returns distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    returns = [w['return_pct'] for w in weekends]
    ax.hist(returns, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(returns), color='red', linestyle='--', label=f'mean: {np.mean(returns):.2f}%')
    ax.set_xlabel('weekend return (%)')
    ax.set_ylabel('frequency')
    ax.set_title('distribution of weekend btc returns')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/weekend_returns_distribution.png", dpi=config.CHART_DPI)
    plt.close()
    
    # 2. weekend range distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ranges = [w['range_pct'] for w in weekends]
    ax.hist(ranges, bins=50, edgecolor='black', alpha=0.7, color='orange')
    ax.axvline(np.mean(ranges), color='red', linestyle='--', label=f'mean: {np.mean(ranges):.2f}%')
    ax.set_xlabel('weekend range (%)')
    ax.set_ylabel('frequency')
    ax.set_title('distribution of weekend btc price ranges')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/weekend_range_distribution.png", dpi=config.CHART_DPI)
    plt.close()
    
    # 3. barrier hit probabilities comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    x = hit_probs['barrier_pct']
    ax.plot(x, hit_probs['prob_up'], marker='o', label='empirical up')
    ax.plot(x, hit_probs['prob_down'], marker='s', label='empirical down')
    ax.plot(x, one_touch_probs['upper_touch_prob'], marker='^', linestyle='--', label='one-touch up')
    ax.plot(x, one_touch_probs['lower_touch_prob'], marker='v', linestyle='--', label='one-touch down')
    ax.set_xlabel('barrier level (% from start)')
    ax.set_ylabel('probability')
    ax.set_title('probability of hitting price barriers during weekends')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/barrier_probabilities.png", dpi=config.CHART_DPI)
    plt.close()
    
    # 4. monte carlo simulation results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].hist(mc_results['returns'], bins=50, edgecolor='black', alpha=0.7, color='green')
    axes[0].axvline(mc_results['mean_return'], color='red', linestyle='--', label='mean')
    axes[0].set_xlabel('simulated return (%)')
    axes[0].set_ylabel('frequency')
    axes[0].set_title('monte carlo: weekend returns')
    axes[0].legend()
    
    axes[1].hist(mc_results['high_moves'], bins=50, edgecolor='black', alpha=0.7, color='blue')
    axes[1].axvline(mc_results['mean_high'], color='red', linestyle='--', label='mean')
    axes[1].set_xlabel('simulated high move (%)')
    axes[1].set_ylabel('frequency')
    axes[1].set_title('monte carlo: high moves')
    axes[1].legend()
    
    axes[2].hist(mc_results['low_moves'], bins=50, edgecolor='black', alpha=0.7, color='purple')
    axes[2].axvline(mc_results['mean_low'], color='red', linestyle='--', label='mean')
    axes[2].set_xlabel('simulated low move (%)')
    axes[2].set_ylabel('frequency')
    axes[2].set_title('monte carlo: low moves')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/monte_carlo_simulations.png", dpi=config.CHART_DPI)
    plt.close()
    
    # 5. time series of weekend ranges
    fig, ax = plt.subplots(figsize=(14, 6))
    dates = [w['start'] for w in weekends]
    ranges = [w['range_pct'] for w in weekends]
    ax.plot(dates, ranges, marker='o', linestyle='-', alpha=0.6)
    ax.axhline(np.mean(ranges), color='red', linestyle='--', label=f'mean: {np.mean(ranges):.2f}%')
    ax.set_xlabel('date')
    ax.set_ylabel('range (%)')
    ax.set_title('weekend price ranges over time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/range_time_series.png", dpi=config.CHART_DPI)
    plt.close()
    
    print(f"saved {5} charts to {output_dir}")


def export_results(
    weekends: List[Dict],
    hit_probs: pd.DataFrame,
    one_touch_probs: pd.DataFrame,
    mc_results: Dict,
    output_dir: str
):
    """
    export analysis results to csv files
    
    args:
        weekends: list of weekend period data
        hit_probs: empirical hit probabilities
        one_touch_probs: one-touch option probabilities
        mc_results: monte carlo simulation results
        output_dir: directory to save csvs
    """
    print("exporting results to csv...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. weekend summary
    weekend_summary = pd.DataFrame([{
        'start': w['start'],
        'end': w['end'],
        'open': w['open'],
        'high': w['high'],
        'low': w['low'],
        'close': w['close'],
        'range_pct': w['range_pct'],
        'return_pct': w['return_pct'],
        'high_move_pct': w['high_move_pct'],
        'low_move_pct': w['low_move_pct']
    } for w in weekends])
    weekend_summary.to_csv(f"{output_dir}/weekend_summary.csv", index=False)
    
    # 2. empirical probabilities
    hit_probs.to_csv(f"{output_dir}/empirical_probabilities.csv", index=False)
    
    # 3. one-touch probabilities
    one_touch_probs.to_csv(f"{output_dir}/one_touch_probabilities.csv", index=False)
    
    # 4. monte carlo summary
    mc_summary = pd.DataFrame({
        'metric': ['mean_return', 'std_return', 'mean_high', 'std_high', 'mean_low', 'std_low'],
        'value': [
            mc_results['mean_return'],
            mc_results['std_return'],
            mc_results['mean_high'],
            mc_results['std_high'],
            mc_results['mean_low'],
            mc_results['std_low']
        ]
    })
    mc_summary.to_csv(f"{output_dir}/monte_carlo_summary.csv", index=False)
    
    # 5. overall statistics
    stats = {
        'total_weekends': len(weekends),
        'avg_range_pct': np.mean([w['range_pct'] for w in weekends]),
        'median_range_pct': np.median([w['range_pct'] for w in weekends]),
        'avg_return_pct': np.mean([w['return_pct'] for w in weekends]),
        'median_return_pct': np.median([w['return_pct'] for w in weekends]),
        'max_range_pct': np.max([w['range_pct'] for w in weekends]),
        'min_range_pct': np.min([w['range_pct'] for w in weekends]),
        'pct_positive_returns': sum([1 for w in weekends if w['return_pct'] > 0]) / len(weekends) * 100,
        'pct_negative_returns': sum([1 for w in weekends if w['return_pct'] < 0]) / len(weekends) * 100,
    }
    stats_df = pd.DataFrame([stats])
    stats_df.to_csv(f"{output_dir}/overall_statistics.csv", index=False)
    
    print(f"saved {5} csv files to {output_dir}")


def save_weekend_data_files(weekends: List[Dict], output_dir: str):
    """
    save individual weekend price data to separate csv files
    
    args:
        weekends: list of weekend period data
        output_dir: directory to save weekend files
    """
    print(f"saving individual weekend data files...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for weekend in weekends:
        # format filename with start date
        start_date = weekend['start'].strftime('%Y-%m-%d')
        filename = f"weekend_{start_date}.csv"
        filepath = os.path.join(output_dir, filename)
        
        # save the weekend's price data
        weekend_df = weekend['data'].copy()
        weekend_df.to_csv(filepath)
    
    print(f"saved {len(weekends)} weekend data files to {output_dir}")


def save_data_cache(df: pd.DataFrame, filepath: str):
    """save dataframe to cache"""
    df.to_csv(filepath)
    print(f"saved data cache to {filepath}")


def load_data_cache(filepath: str) -> pd.DataFrame:
    """load dataframe from cache"""
    if os.path.exists(filepath):
        df = pd.read_csv(filepath, parse_dates=['timestamp'], index_col='timestamp')
        print(f"loaded data from cache: {filepath}")
        return df
    return None

