"""
configuration settings for weekend bitcoin volatility analysis
"""

# data settings
SYMBOL = "BTC/USDT"
TIMEFRAME = "1m"  # 1-minute candles
EXCHANGE = "binance"

# weekend definition (EST timezone)
WEEKEND_START_DAY = 4  # friday (0=monday, 4=friday)
WEEKEND_START_HOUR = 17  # 5pm
WEEKEND_END_DAY = 0  # monday
WEEKEND_END_HOUR = 5  # 5am
TIMEZONE = "America/New_York"

# analysis settings
MONTE_CARLO_SIMULATIONS = 10000
RANDOM_SEED = 42

# one-touch option pricing
RISK_FREE_RATE = 0.05  # 5% annual risk-free rate

# output settings
CHART_DPI = 300
CHART_STYLE = "seaborn-v0_8-darkgrid"

# barrier levels to test (% from starting price)
BARRIER_LEVELS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]

