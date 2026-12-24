"""EW v1.1 analytics. Run with python EW_risk_dashboard.py --root PATH_TO_REPO
or place in risk_dashboard/ and run directly. Import build_dashboard(root)
from the presentation script to get a dict of tables. No work runs on import.
Dependencies: pandas, numpy, scipy, statsmodels. Rates/returns are
decimals, captures are percentages. All risk windows exclude evaluation day.
"""
from pathlib import Path
import argparse
import json
from urllib.request import Request, urlopen
from io import BytesIO
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

DAYS = 252
MONTHS = 12
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"


def read_dates(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    idx = frame.index
    if (frame.empty or not isinstance(idx, pd.DatetimeIndex) or
            not idx.is_unique or not idx.is_monotonic_increasing):
        raise ValueError(f"Check dates in {path}")
    frame.index.name = "Date"
    return frame


def daily_rates(dates, annual_percent):
    """DGS3MO annual percent -> daily proxy lagged one trading session."""
    rate = pd.to_numeric(annual_percent, errors="coerce").dropna().sort_index()
    rate = rate.reindex(dates, method="ffill") / 100
    return ((1 + rate) ** (1 / DAYS) - 1).shift(1)


def market_inputs(dates, spy_close=None, fred_percent=None):
    # Optional Series inputs allow repeatable offline runs.
    if spy_close is None:
        url = "https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=10y&interval=1d"
        with urlopen(Request(url, headers={"User-Agent":"Mozilla/5.0"}), timeout=40) as response:
            chart = json.load(response)["chart"]["result"][0]
        index = pd.to_datetime(chart["timestamp"], unit="s", utc=True)
        index = index.tz_convert("America/New_York").tz_localize(None).normalize()
        spy_close = pd.Series(chart["indicators"]["adjclose"][0]["adjclose"], index=index)
        spy_close = spy_close[~spy_close.index.duplicated(keep="last")]
    if fred_percent is None:
        with urlopen(FRED, timeout=45) as response:
            fred_percent = read_dates(BytesIO(response.read()))["DGS3MO"]
    # Align prices first so a missing close cannot create a multi-day return.
    spy = spy_close.reindex(dates).pct_change(fill_method=None)
    return spy, daily_rates(dates, fred_percent)


def ratio(a, b):
    return a / b if abs(b) > 1e-14 else np.nan


def risk_stats(p, b, f):
    """Shared formulas for full-sample and trailing daily observations."""
    x, y, active = p - f, b - f, p - b
    beta = ratio(x.cov(y), y.var())
    te = active.std() * np.sqrt(DAYS)
    excess = x.mean() * DAYS
    q = p.quantile(.05)
    return dict(Correlation=p.corr(b), Beta=beta,
                Alpha=(x.mean() - beta * y.mean()) * DAYS,
                Volatility=p.std() * np.sqrt(DAYS),
                Tracking_Error=te, Information_Ratio=ratio(active.mean()*DAYS, te),
                Sharpe=ratio(excess, x.std()*np.sqrt(DAYS)),
                Sortino=ratio(excess, np.sqrt(x.clip(upper=0).pow(2).mean()*DAYS)),
                VaR95=-q, CVaR95=-p[p <= q].mean())


def rolling_metrics(history, evaluation_dates):
    rows = {}
    for date in evaluation_dates:
        start = date - pd.DateOffset(months=MONTHS)
        window = history.iloc[history.index.searchsorted(start):
                              history.index.searchsorted(date)]
        # Guard against accidentally passing only post-warm-up data.
        if len(window) < 230 or window.index[0] > start + pd.Timedelta(days=7):
            raise ValueError(f"Incomplete trailing history for {date}")
        rows[date] = dict(Start=window.index[0], End=window.index[-1],
                          Observations=len(window),
                          **risk_stats(window.EW, window.SPY, window.RF))
    result = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Date")
    return result.rename(columns={k: "Rolling_"+k for k in result.columns[3:]})


def episodes(wealth):
    """Include initial capital and leave outstanding recoveries open."""
    peak_date, peak = wealth.index[0], wealth.iloc[0]
    low = peak
    rows = []
    for date, value in wealth.items():
        if value >= peak:
            if low < peak:
                rows.append((peak_date, trough, date, low/peak-1))
            peak_date, peak, low = date, value, value
        elif value < low:
            low, trough = value, date
    if low < peak:
        rows.append((peak_date, trough, pd.NaT, low/peak-1))
    out = pd.DataFrame(rows, columns=["Peak","Trough","Recovery","Drawdown"])
    if len(out):
        out["Decline_days"] = (out.Trough-out.Peak).dt.days
        out["Recovery_days"] = (out.Recovery-out.Trough).dt.days
        out["Underwater_days_to_recovery_or_end"] = (
            out.Recovery.fillna(wealth.index[-1])-out.Peak).dt.days
    return out.sort_values("Drawdown")


def capture(months, sign):
    subset = months.loc[months.SPY * sign > 0, ["EW","SPY"]]
    if subset.empty:
        return np.nan
    g = (1+subset).prod() ** (1/len(subset)) - 1
    return 100 * ratio(g.EW, g.SPY)


def rebalance_scenarios(assets):
    """Start at target. Trade after the close for next session, no terminal trade.
    Costs are first-order, per dollar bought or sold, applied to closing NAV.
    """
    rows = []
    for freq in ["Daily", "W-FRI", "M", "Q", "Hold"]:
        target = np.ones(assets.shape[1])/assets.shape[1]
        w = target.copy()
        periods = assets.index.to_period(freq) if freq not in ("Daily","Hold") else None
        returns, traded = [], []
        for i, r in enumerate(assets.to_numpy()):
            ret = w @ r
            returns.append(ret)
            w = w*(1+r)/(1+ret)
            reset = i+1 < len(assets) and (freq == "Daily" or
                     (freq != "Hold" and periods[i] != periods[i+1]))
            traded.append(abs(w-target).sum() if reset else 0.)
            if reset:
                w = target.copy()
        for bps in (0, 5, 10, 20, 50):
            net = (1+np.array(returns))*(1-np.array(traded)*bps/10000)-1
            rows.append(dict(Frequency=freq, Cost_bps=bps,
                             Annual_one_way_turnover=np.mean(traded)*DAYS/2,
                             CAGR=np.prod(1+net)**(DAYS/len(net))-1))
    return pd.DataFrame(rows)


def build_dashboard(root, spy_close=None, fred_percent=None):
    root = Path(root)
    ew = root / "equal_weight"
    data = read_dates(ew / "EW_daily_results_v1.1.csv")
    weights = pd.read_csv(ew / "EW_weights_v1.1.csv").set_index("Asset").Weight
    assets = read_dates(root / "asset data/asset_prices_returns_v1.1.csv").filter(regex="_Return$")
    assets.columns = assets.columns.str.removesuffix("_Return")
    assets = assets.loc[:data.index[-1]]
    if (not weights.index.is_unique or set(weights.index) != set(assets.columns)
            or not np.allclose(weights, 1/len(weights))):
        raise ValueError("Expected matching equal weights and tickers.")
    assets = assets[weights.index]
    if not assets.loc[data.index[0]:].index.equals(data.index):
        raise ValueError("Portfolio and asset calendars disagree.")
    spy, rates = market_inputs(assets.index, spy_close, fred_percent)
    history = pd.DataFrame({"EW":assets.mean(axis=1, skipna=False),
                            "SPY":spy, "RF":rates}).iloc[1:]
    if not np.isfinite(history.to_numpy()).all():
        raise ValueError(f"Check missing history: {history.isna().sum().to_dict()}")
    daily = history.loc[data.index].copy()
    p, b, f = daily.EW, daily.SPY, daily.RF
    for actual, expected in [(p,data.Portfolio_Return), (f,data.Risk_Free_Rate),
                             (p-f,data.Excess_Return)]:
        np.testing.assert_allclose(actual, expected, atol=1e-10,
                                   err_msg="Reconcile EW/FRED inputs with portfolio export")
    rolling = rolling_metrics(history, data.index)
    np.testing.assert_allclose(rolling.Rolling_Volatility, data.Rolling_Volatility,
                               atol=1e-10, err_msg="Check EW estimation windows")
    daily["Active"] = p-b
    daily["Excess"] = p-f
    daily["VaR95_breach"] = p < -rolling.Rolling_VaR95
    base = assets.index[assets.index < data.index[0]][-1]
    growth = (1+daily[["EW","SPY"]]).cumprod()
    growth.loc[base] = 1.
    growth = growth.sort_index()
    drawdown = growth.EW/growth.EW.cummax()-1
    daily["Drawdown"] = drawdown
    monthly = (1+daily[["EW","SPY"]]).resample("ME").prod()-1
    # Conservative: require a literal month-end or evidence of a subsequent month.
    monthly["Complete"] = monthly.index <= p.index[-1]
    complete = monthly[monthly.Complete]
    if complete.empty:
        raise ValueError("No completed monthly observations.")
    up, down = capture(complete, 1), capture(complete, -1)
    summary = risk_stats(p,b,f)
    x, y = p-f, b-f
    model = sm.OLS(x, sm.add_constant(y.rename("SPY"))).fit(
        cov_type="HAC", cov_kwds={"maxlags":5})
    ci = model.conf_int().loc["const"]*DAYS
    cagr = growth.EW.iloc[-1]**(DAYS/len(p))-1
    m2 = DAYS*(f.mean()+x.mean()*ratio(b.std(),p.std()))
    jb = stats.jarque_bera(p)
    summary.update(CAGR=cagr, Total_return=growth.EW.iloc[-1]-1,
        Annual_mean=p.mean()*DAYS, Max_drawdown=drawdown.min(),
        Calmar=ratio(cagr,-drawdown.min()), Omega=ratio(x.clip(lower=0).sum(),-x.clip(upper=0).sum()),
        Treynor=ratio(x.mean()*DAYS,summary["Beta"]), M2=m2, M2_diff=m2-b.mean()*DAYS,
        R_squared=model.rsquared, Alpha_t=model.tvalues["const"],
        Alpha_p=model.pvalues["const"], Beta_p=model.pvalues["SPY"],
        Alpha_low95=ci.iloc[0], Alpha_high95=ci.iloc[1],
        Up_capture_pct=up, Down_capture_pct=down, Up_down=ratio(up,down),
        Best_month=complete.EW.max(), Worst_month=complete.EW.min(),
        Monthly_win_rate=(complete.EW>0).mean(), Batting_average=(complete.EW>complete.SPY).mean(),
        Best_day=p.max(), Worst_day=p.min(), Skew=stats.skew(p),
        Excess_kurtosis=stats.kurtosis(p), JB=jb.statistic, JB_p=jb.pvalue,
        Ljung_Box_p10=acorr_ljungbox(p,lags=[10]).lb_pvalue.iloc[0],
        ARCH_p10=het_arch(p,nlags=10)[1], VaR95_exception_rate=daily.VaR95_breach.mean(),
        VaR99=-p.quantile(.01), CVaR99=-p[p<=p.quantile(.01)].mean(),
        Ulcer_index=np.sqrt(daily.Drawdown.pow(2).mean()))
    sample = assets.loc[data.index]
    cov = sample.cov()*DAYS
    vol = summary["Volatility"]
    marginal = (cov @ weights)/vol
    contributions = pd.DataFrame(dict(Weight=weights, Volatility=sample.std()*np.sqrt(DAYS),
        Marginal=marginal, Contribution=weights*marginal, Risk_share=weights*marginal/vol))
    summary["Diversification_ratio"] = weights @ contributions.Volatility / vol
    summary["Effective_holdings"] = 1/(weights**2).sum()
    # Plot-ready normal quantiles, histogram inputs and equity/drawdown curves.
    theoretical, observed = stats.probplot(p, fit=False)
    return dict(summary=pd.Series(summary,name="Value").to_frame(), daily=daily,
                monthly=monthly, rolling=rolling, equity=growth*10000,
                drawdowns=episodes(growth.EW), contributions=contributions,
                correlations=sample.corr(), scenarios=rebalance_scenarios(sample),
                qq=pd.DataFrame({"Normal":theoretical,"Observed":observed}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--spy", help="CSV indexed by Date with adjusted Close column")
    parser.add_argument("--fred", help="CSV indexed by date with DGS3MO in percent")
    parser.add_argument("--out", type=Path, help="Optional analytics CSV directory")
    args = parser.parse_args()
    tables = build_dashboard(args.root, read_dates(args.spy).Close if args.spy else None,
                             read_dates(args.fred).DGS3MO if args.fred else None)
    print(tables["summary"].to_string())
    print(tables["rolling"].head(2).to_string())
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        for name, table in tables.items():
            table.to_csv(args.out / f"EW_analytics_{name}.csv")
