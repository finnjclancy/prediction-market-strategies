"""
main script to run weekend bitcoin volatility analysis
"""

import os
import sys
from datetime import datetime
import config
import functions as f


def main():
    """run the full analysis pipeline"""
    
    print("=" * 60)
    print("weekend bitcoin volatility analysis")
    print("=" * 60)
    print(f"python version: {sys.version}")
    print(f"working directory: {os.getcwd()}")
    print()
    
    # define paths
    data_cache_path = "data/raw/btc_1m_data.csv"
    weekend_data_dir = "data/processed"
    chart_output_dir = "outputs/charts"
    csv_output_dir = "outputs/csv"
    
    # step 1: fetch or load data
    print("\n[step 1/7] fetching bitcoin data...")
    print(f"[debug] checking cache at: {data_cache_path}")
    df = f.load_data_cache(data_cache_path)
    
    if df is None:
        print("[debug] no cache found, fetching from binance...")
        try:
            df = f.fetch_btc_data()
            print(f"[debug] successfully fetched {len(df)} candles")
            f.save_data_cache(df, data_cache_path)
        except Exception as e:
            print(f"[error] failed to fetch data: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        print("[debug] loaded data from cache")
    
    print(f"dataset: {len(df)} candles from {df.index[0]} to {df.index[-1]}")
    
    # step 2: identify weekend periods
    print("\n[step 2/7] identifying weekend periods...")
    weekends = f.identify_weekends(df)
    
    if len(weekends) == 0:
        print("no weekend periods found in the data!")
        return
    
    print(f"analyzing {len(weekends)} weekends")
    
    # save individual weekend data files
    print("\n[step 2.5/7] saving individual weekend price data...")
    f.save_weekend_data_files(weekends, weekend_data_dir)
    
    # step 3: calculate percentile time distributions
    print("\n[step 3/7] calculating time-at-price statistics...")
    for i, weekend in enumerate(weekends[:5]):  # show first 5 as examples
        percentile_dist = f.calculate_percentile_time(weekend['data'], weekend['open'])
        print(f"weekend {i+1} ({weekend['start'].date()}): time distribution calculated")
    
    # step 4: calculate empirical hit probabilities
    print("\n[step 4/7] calculating empirical barrier hit probabilities...")
    hit_probs = f.calculate_hit_probabilities(weekends, config.BARRIER_LEVELS)
    print("\nempirical probabilities:")
    print(hit_probs[['barrier_pct', 'prob_up', 'prob_down', 'prob_both', 'prob_neither']].to_string(index=False))
    
    # step 5: run monte carlo simulations
    print("\n[step 5/7] running monte carlo simulations...")
    mc_results = f.run_monte_carlo(weekends)
    print(f"\nmonte carlo stats:")
    print(f"  mean return: {mc_results['mean_return']:.2f}%")
    print(f"  std return: {mc_results['std_return']:.2f}%")
    print(f"  mean high move: {mc_results['mean_high']:.2f}%")
    print(f"  mean low move: {mc_results['mean_low']:.2f}%")
    
    # step 6: calculate one-touch option probabilities
    print("\n[step 6/7] calculating one-touch option probabilities...")
    one_touch_probs = f.calculate_one_touch_probabilities(weekends, config.BARRIER_LEVELS)
    print("\none-touch probabilities:")
    print(one_touch_probs[['barrier_pct', 'upper_touch_prob', 'lower_touch_prob', 'either_touch_prob']].to_string(index=False))
    
    # step 7: generate outputs
    print("\n[step 7/7] generating visualizations and exporting results...")
    f.generate_visualizations(weekends, hit_probs, mc_results, one_touch_probs, chart_output_dir)
    f.export_results(weekends, hit_probs, one_touch_probs, mc_results, csv_output_dir)
    
    # summary
    print("\n" + "=" * 60)
    print("analysis complete!")
    print("=" * 60)
    print(f"\nkey findings:")
    print(f"  total weekends analyzed: {len(weekends)}")
    print(f"  average weekend range: {sum([w['range_pct'] for w in weekends]) / len(weekends):.2f}%")
    print(f"  average weekend return: {sum([w['return_pct'] for w in weekends]) / len(weekends):.2f}%")
    print(f"\noutputs saved to:")
    print(f"  charts: {chart_output_dir}/")
    print(f"  csv files: {csv_output_dir}/")
    print()


if __name__ == "__main__":
    main()

