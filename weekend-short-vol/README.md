# weekend bitcoin volatility analysis

## what's this about?

so i had this idea: bitcoin probably moves less on weekends than during the week. markets are quieter, fewer people trading, institutions taking time off. if that's true, you could potentially make money on prediction markets by betting *against* big price moves on weekends.

this project tests that hypothesis by looking at actual historical bitcoin data. 

## the basic idea

in options trading, there's a strategy called selling straddles or strangles. you're basically saying "i don't think price is going to move much" and you collect premium from people who think it will. if you're right and price stays calm, you keep the money. if you're wrong and there's a big move, you lose.

polymarket and other prediction markets have similar bets - things like "will btc reach $70k by monday?" or "btc above $65k on sunday?". if weekends are actually lower volatility, you could bet NO on these and win more often than not.

## what this does

this code pulls historical 1-minute bitcoin price data going back as far as binance will give us (usually 2-3 years) and analyzes what happens during "weekends" - defined as friday 5pm EST through monday 5am EST.

for each weekend, we calculate:
- how much did price move up and down from the friday close?
- what was the total range (high to low)?
- how much time was spent at different price levels?
- what's the probability of hitting certain price barriers?

then we use three different methods to estimate probabilities:
1. **empirical/historical** - just count how often it happened in the past
2. **monte carlo simulation** - run thousands of random simulations based on historical patterns
3. **one-touch option pricing** - use fancy math (black-scholes variants) to price barrier options

## how to use this

### setup virtual environment
```bash
cd weekend-short-vol

# create virtual environment
python3 -m venv venv

# activate it
source venv/bin/activate  # on mac/linux
# or on windows: venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```

### run the analysis
```bash
# make sure venv is activated first
python main.py
```

that's it. it'll download the data (takes a few minutes the first time), crunch all the numbers, and spit out csvs and charts.

### what you get

**charts** (in `outputs/charts/`):
- distribution of weekend returns
- distribution of weekend price ranges
- probability curves for hitting different barriers
- monte carlo simulation results
- time series of ranges over time

**csv files** (in `outputs/csv/`):
- `weekend_summary.csv` - every weekend's stats (open, high, low, close, range, etc)
- `empirical_probabilities.csv` - historical hit rates for different barrier levels
- `one_touch_probabilities.csv` - option pricing model probabilities
- `monte_carlo_summary.csv` - simulation statistics
- `overall_statistics.csv` - summary metrics

## configuring stuff

check out `config.py` if you want to tweak:
- barrier levels to test (currently 0.5%, 1%, 1.5%, etc up to 10%)
- number of monte carlo simulations (default 10,000)
- weekend definition (currently fri 5pm to mon 5am EST)
- risk-free rate for option pricing

## interpreting results

here's what you're looking for:

**if the hypothesis is correct**, you'd expect to see:
- smaller average weekend ranges compared to weekday ranges
- lower probabilities of hitting far barriers
- tight distribution of returns around 0%

**if you're wrong**, you'd see:
- weekends just as volatile as weekdays
- high hit rates even for distant barriers
- wide distribution of returns

use the probability tables to figure out if polymarket bets are mispriced. for example, if historically only 20% of weekends see a 3% move up, but polymarket is pricing "btc +3% by monday" at 40%, you could bet NO and expect to profit over time.

## what's next?

some ideas to extend this:
- compare weekend vs weekday volatility directly
- break down by different times of year (holidays, tax season, etc)
- look at other coins (eth, sol, etc)
- calculate actual p&l based on real polymarket pricing
- add more sophisticated volatility models (garch, etc)

## files breakdown

- `config.py` - all the settings
- `functions.py` - where all the real work happens (data fetching, calculations, charts)
- `main.py` - just runs everything in order
- `tests/test_functions.py` - basic tests to make sure nothing's broken

## notes

- data comes from binance and is free (no api key needed)
- first run takes a while because it downloads a ton of 1-minute candles
- data gets cached in `data/raw/` so subsequent runs are fast
- if you want fresh data, just delete the cache and run again

---

built to test if selling vol on bitcoin weekends is actually a thing or just wishful thinking. let the data decide.

