"""
Replication code for:
"Mean Reversion Meets Trend: A Two-Strategy Portfolio with Crisis Protection" (F. Lo Presti, 2026)

Usage: python code/replicate.py
    (defaults: --inputs data --out output --prices data/prices, relative to the package folder)
Inputs (free, public):
  DTB3.csv                                   FRED 3-month T-bill (secondary market), daily
  F-F_Research_Data_5_Factors_2x3_daily_CSV.zip, F-F_Momentum_Factor_daily_CSV.zip,
  F-F_ST_Reversal_Factor_daily_CSV.zip, F-F_Research_Data_Factors_daily_CSV.zip   Kenneth French Data Library
  Time_Series_Momentum_Factors_Monthly.xlsx  AQR data library
  fomc_dates.txt                             scheduled FOMC announcement dates (one ISO date per line)
Prices are read from the CSV snapshot in data/prices (--prices); without it they are downloaded
from Yahoo Finance (yfinance) and cached in <out>/prices.pkl.
"""
import argparse, json, os, pickle, time, zipfile
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats as st

END_DAY = "2026-12-09"; END_M = "2026-11"; S0 = "2005-08"
ETFS = ["QQQ","SPY","EZU","EWJ","IEF","TLT","GLD","DBC","UUP","FXE","FXY"]
SECT = ["XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY"]

# ---------------------------------------------------------------- data
def read_exact(path):
    """Read a CSV whose first column is a date and convert the other columns to floats exactly
    (Python's own float parsing), so results do not depend on the pandas version."""
    df = pd.read_csv(path, index_col=0, dtype=str)
    df.index = pd.to_datetime(df.index)
    return df.apply(lambda c: pd.to_numeric(c.map(lambda v: float(v) if isinstance(v, str) and v.strip() not in ("", ".") else np.nan)))

def load_prices(out, prices_file=None):
    cache = prices_file or os.path.join(out, "prices.pkl")
    if os.path.isdir(cache):                                     # folder of CSV snapshots (one per ticker)
        px = {}
        for f in sorted(os.listdir(cache)):
            if f.endswith(".csv"):
                t = f[:-4].replace("IDX_", "^"); px[t] = read_exact(os.path.join(cache, f))
        return px
    if os.path.exists(cache):
        with open(cache, "rb") as fh: return pickle.load(fh)
    import yfinance as yf
    px = {}
    for t in ETFS + SECT + ["^NDX", "^VIX"]:
        for _ in range(3):
            d = yf.download(t, start="1985-01-01", end="2026-12-10", auto_adjust=False, progress=False, actions=False)
            if len(d): break
            time.sleep(3)
        if isinstance(d.columns, pd.MultiIndex): d = d.droplevel(1, axis=1)
        px[t] = d
    with open(cache, "wb") as fh: pickle.dump(px, fh)
    return px

def ff_read(path):
    zf = zipfile.ZipFile(path); txt = zf.read(zf.namelist()[0]).decode("latin1").splitlines()
    hdr = [l for l in txt if l.startswith(",")][0].split(",")[1:]
    rows = [l.split(",") for l in txt if len(l.split(",")[0].strip()) == 8 and l.split(",")[0].strip().isdigit()]
    df = pd.DataFrame(rows); df.index = pd.to_datetime(df[0].str.strip())
    df = df.drop(columns=0).astype(float) / 100; df.columns = [h.strip() for h in hdr]; return df

def aqr_read(path):
    a = pd.read_excel(path, "TSMOM Factors", header=None)
    hdr = a.index[a.iloc[:, 1].astype(str).str.strip() == "TSMOM"][0]
    a = a.iloc[hdr + 1:, :6]; a.columns = ["Date", "TSMOM", "CM", "EQ", "FI", "FX"]
    a = a[pd.to_datetime(a.Date, errors="coerce").notna()]
    a.index = pd.to_datetime(a.Date).dt.to_period("M"); return a.drop(columns="Date").astype(float)

mp = lambda s: s.groupby(s.index.to_period("M")).apply(lambda d: (1 + d).prod() - 1)

def stats_ex(x_ex, rf):
    """Sharpe on excess returns; CAGR, drawdown and Calmar on the total-return wealth path."""
    x = x_ex.dropna(); r = rf.reindex(x.index).fillna(0); tot = (1 + x + r).cumprod()
    dd = (tot / tot.cummax() - 1).min(); cagr = tot.iloc[-1] ** (12 / len(x)) - 1
    return dict(cagr_total=cagr, excess_ann=x.mean() * 12, vol=x.std() * 12 ** .5,
                sharpe=x.mean() / x.std() * 12 ** .5, maxdd_total=dd, calmar=cagr / abs(dd), n=len(x), start=str(x.index[0]))

def sharpe(x): x = x.dropna(); return x.mean() / x.std() * 12 ** .5

# ---------------------------------------------------------------- strategies
class Lab:
    def __init__(s, px, tb):
        s.px = {t: d[d.index <= END_DAY] for t, d in px.items()}
        adj = pd.DataFrame({t: s.px[t]["Adj Close"] for t in ETFS}).sort_index(); adj = adj[adj.index >= "1993-01-01"]
        s.rfd = ((1 + tb / 100) ** (1 / 252) - 1).shift(1)          # daily T-bill, lagged one day
        ret = adj.pct_change(fill_method=None)
        s.exr = ret.sub(s.rfd.reindex(ret.index, method="ffill"), axis=0)
        s.rfm = mp(s.rfd.reindex(s.exr.index).fillna(0))
        me = mp(s.exr); s.me = me.where(s.exr.notna().groupby(s.exr.index.to_period("M")).sum() >= 15)
        s.cum = np.log1p(s.me)

    def tsmom(s, lbs=(1, 3, 12), tv=0.40, com=60, cost_bps=5, assets=None, return_w=False):
        a = assets or ETFS; e, m, c = s.exr[a], s.me[a], s.cum[a]
        vol = e.ewm(com=com, min_periods=60).std() * np.sqrt(261); vol = vol.groupby(vol.index.to_period("M")).last()
        sig = sum(np.sign(c.rolling(k, min_periods=k).sum()) for k in lbs) / len(lbs)
        w = sig * tv / vol; valid = w.notna(); n = valid.sum(axis=1)          # assets known at month-end t
        w = w.where(valid).div(n.where(n > 0), axis=0)
        r = (w * m.shift(-1).fillna(0)).sum(axis=1, min_count=1) - w.fillna(0).diff().abs().sum(axis=1) * cost_bps / 1e4
        r.index = r.index + 1; n2 = n.copy(); n2.index = n2.index + 1
        r = r.where(n2 >= 6).dropna().loc[:END_M]
        return (r, w[n >= 6]) if return_w else r

    def ibs(s, t="QQQ", thr=0.2, rule="B", entry="close", cost_bps=2.0, daily=False):
        d = s.px[t]; C, H, L, O = d.Close, d.High, d.Low, d.Open
        ibs = ((C - L) / (H - L)).where(H > L).fillna(1).values
        rc = (d["Adj Close"].pct_change() if "Adj Close" in d else C.pct_change()).values
        ro = (C / O - 1).values; up = (C > C.shift(1)).values
        rf = s.rfd.reindex(d.index).fillna(0).values
        n = len(d); r = np.zeros(n); held = np.zeros(n); inpos = pend = False; c = cost_bps / 1e4; trades = 0
        for i in range(1, n):
            ri = rf[i]; ex = False
            if pend: pend = False; inpos = True; trades += 1; ri = ro[i] - c; held[i] = 1
            elif inpos: ri = rc[i]; held[i] = 1
            if inpos and (rule == "A" or up[i]): inpos = False; ex = True; ri -= c
            if not inpos and not ex and ibs[i] < thr:
                if entry == "close": inpos = True; trades += 1; ri -= c
                else: pend = True
            r[i] = ri
        x = pd.Series(r, index=d.index).iloc[1:]; x = x - s.rfd.reindex(x.index).fillna(0)
        if daily: return x, pd.Series(held, index=d.index).iloc[1:], trades
        return mp(x).loc[:END_M]

def rp(df, lb=36):
    iv = 1 / df.rolling(lb, min_periods=24).std().shift(1); w = iv.div(iv.sum(axis=1), axis=0)
    return (w * df).sum(axis=1, min_count=df.shape[1]).dropna(), w

def zigzag(lvl, thr=0.15):
    eps = []; mode = "up"; pk_t = lvl.index[0]; pk = lvl.iloc[0]; tr_t = pk_t; tr = pk
    for t, v in lvl.items():
        if mode == "up":
            if v > pk: pk, pk_t = v, t
            elif v / pk - 1 <= -thr: mode = "down"; tr, tr_t = v, t
        else:
            if v < tr: tr, tr_t = v, t
            elif v / tr - 1 >= thr: eps.append((pk_t, tr_t, tr / pk - 1)); mode = "up"; pk, pk_t = v, t
    if mode == "down": eps.append((pk_t, tr_t, tr / pk - 1))
    return eps

def psr(r, sr0=0.0):
    r = r.dropna(); s = r.mean() / r.std(); g3 = st.skew(r); g4 = st.kurtosis(r, fisher=False)
    return st.norm.cdf((s - sr0) * np.sqrt(len(r) - 1) / np.sqrt(1 - g3 * s + (g4 - 1) / 4 * s ** 2))

def sbb(T, rng, p=1/6):
    idx = np.empty(T, int); idx[0] = rng.integers(T)
    for i in range(1, T): idx[i] = rng.integers(T) if rng.random() < p else (idx[i - 1] + 1) % T
    return idx


def make_figures(out, fin, L, rfm, EP, QT, G, srs, R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    # Figure 1: wealth and drawdowns
    ex = pd.DataFrame({"fin": fin, "QQQ": L.me["QQQ"], "SPY": L.me["SPY"], "6040": 0.6 * L.me["SPY"] + 0.4 * L.me["IEF"]}).loc[S0:END_M].dropna()
    rf = rfm.reindex(ex.index); k = ex.QQQ.std() / ex.fin.std(); lev = ex.fin * k - (k - 1) * 0.005 / 12
    ser = [("QQQ", ex.QQQ, "#9a9a9a", 1.1), ("SPY", ex.SPY, "#c8c8c8", 1.1), ("60/40", ex["6040"], "#8fa9c9", 1.1),
           ("Portfolio", ex.fin, "#d08a1e", 1.8), (f"Portfolio {k:.1f}x", lev, "#1f3b73", 1.8)]
    fig = plt.figure(figsize=(7.2, 6.0)); g = fig.add_gridspec(2, 1, left=0.1, right=0.74, top=0.94, bottom=0.08, hspace=0.35, height_ratios=[1.6, 1])
    ax = fig.add_subplot(g[0]); axd = fig.add_subplot(g[1], sharex=ax); ends = []
    for lab, s_, c, lw in ser:
        t = (1 + s_ + rf).cumprod() * 100; x = s_.index.to_timestamp(how="end"); ax.plot(x, t, color=c, lw=lw); ends.append((lab, x[-1], t.iloc[-1], c))
        if lab in ("QQQ", "Portfolio"): axd.plot(x, (t / t.cummax() - 1) * 100, color=c, lw=lw)
    ax.set_yscale("log"); ax.set_yticks([100, 200, 500, 1000, 2000, 4000]); ax.set_yticklabels(["100k", "200k", "500k", "1M", "2M", "4M"]); ax.minorticks_off()
    ratio = dict((e[0], e[2]) for e in ends); mult = ratio[f"Portfolio {k:.1f}x"] / ratio["QQQ"]
    ax.set_ylabel("Value of $100k (total return)"); ax.set_title(f"Levered to QQQ's volatility, the portfolio ends at {mult:.1f}x QQQ's wealth", loc="left")
    ends.sort(key=lambda e: e[2]); prev = None
    for lab, x, v, c in ends:
        yv = v if prev is None or np.log(v) - np.log(prev) >= 0.3 else prev * np.exp(0.3); prev = yv
        ax.annotate(f"{lab}: {v/1000:.2f}M" if v >= 1000 else f"{lab}: {v:.0f}k", (x, yv), xytext=(4, 0), textcoords="offset points", va="center", color=c, annotation_clip=False)
    ax.text(-0.1, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)
    dq = ((1 + ex.QQQ + rf).cumprod()); dp = ((1 + ex.fin + rf).cumprod())
    axd.axhline(0, color="#555", lw=0.6); axd.set_ylabel("Drawdown (%)")
    axd.set_title(f"Maximum drawdown: QQQ {(dq/dq.cummax()-1).min()*100:.0f}%, unlevered portfolio {(dp/dp.cummax()-1).min()*100:.0f}%", loc="left")
    axd.text(1.01, 0.05, "QQQ", color="#9a9a9a", transform=axd.transAxes); axd.text(1.01, 0.85, "Portfolio", color="#d08a1e", transform=axd.transAxes)
    axd.text(-0.1, 1.06, "b", transform=axd.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(os.path.join(out, "fig1_performance.png")); plt.close(fig)
    # Figure 2: crisis behaviour
    E = EP.dropna(subset=["tsmom_before_costs"]).reset_index(drop=True)
    fig = plt.figure(figsize=(7.2, 4.4)); g = fig.add_gridspec(1, 2, left=0.2, right=0.98, top=0.9, bottom=0.2, wspace=0.35)
    axb = fig.add_subplot(g[0]); yy = np.arange(len(E))[::-1]
    axb.barh(yy + 0.2, E.tsmom_before_costs * 100, height=0.38, color="#1f3b73"); axb.barh(yy - 0.2, E.ibs * 100, height=0.38, color="#d08a1e")
    axb.set_yticks(yy); axb.set_yticklabels([f"{pd.Timestamp(p):%b %Y} ({q*100:.0f}%)" for p, q in zip(E.peak, E.qqq)])
    axb.axvline(0, color="#555", lw=0.6); axb.set_xlabel("Return over the episode (%)")
    axb.set_title(f"QQQ falls \u226515%: TSMOM up in {int((E.tsmom_before_costs>0).sum())} of {len(E)}", loc="left", fontsize=9)
    axb.text(-0.5, 1.04, "a", transform=axb.transAxes, fontweight="bold", fontsize=10)
    axc = fig.add_subplot(g[1]); xq = np.arange(5); w = 0.27
    axc.bar(xq - w, QT.tsmom, w, color="#1f3b73"); axc.bar(xq, QT.aqr, w, color="#8fa9c9"); axc.bar(xq + w, QT.ibs, w, color="#d08a1e")
    axc.axhline(0, color="#555", lw=0.6); axc.set_xticks(xq); axc.set_xticklabels([f"{v:.0f}%" for v in QT.nasdaq])
    axc.set_xlabel("Nasdaq month, quintile mean"); axc.set_ylabel("Mean monthly excess return (%)"); axc.set_title("TSMOM earns in the worst months", loc="left", fontsize=9)
    axc.text(-0.25, 1.04, "b", transform=axc.transAxes, fontweight="bold", fontsize=10)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#1f3b73", "#8fa9c9", "#d08a1e")]
    fig.legend(h, ["TSMOM (ETFs; a: before costs)", "AQR TSMOM factor (b only)", "IBS (QQQ)"], loc="lower center", ncol=3, frameon=False)
    fig.savefig(os.path.join(out, "fig2_crisis.png")); plt.close(fig)
    # Figure 3: robustness
    fig = plt.figure(figsize=(7.2, 3.4)); g = fig.add_gridspec(1, 2, left=0.13, right=0.97, top=0.86, bottom=0.17, wspace=0.45, width_ratios=[1.25, 1])
    axb = fig.add_subplot(g[0]); hm = G.pivot_table(index=["rule", "entry"], columns="thr", values="sharpe_ibs")
    im = axb.imshow(hm.values, cmap="viridis", vmin=0, vmax=1.1, aspect="auto")
    axb.set_xticks(range(hm.shape[1])); axb.set_xticklabels([f"{v:g}" for v in hm.columns]); axb.set_yticks(range(4))
    axb.set_yticklabels(["A, close", "A, next open", "B, close", "B, next open"]); axb.set_xlabel("IBS entry threshold")
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            v = hm.values[i, j]; axb.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.7 else "black", fontsize=7)
    axb.set_title(f"IBS Sharpe is positive in all {hm.size} variants", loc="left", fontsize=9); cb = fig.colorbar(im, ax=axb, fraction=0.05, pad=0.03); cb.set_label("Sharpe ratio")
    axb.text(-0.32, 1.04, "a", transform=axb.transAxes, fontweight="bold", fontsize=10)
    axc = fig.add_subplot(g[1]); axc.hist(srs, bins=60, color="#555", alpha=0.8); axc.set_xlim(0.35, 1.8)
    hur = R["dsr"]["500"]["hurdle_annual"]; axc.axvline(hur, color="#c0392b", lw=1)
    axc.text(hur + 0.02, axc.get_ylim()[1] * 0.95, "Deflated-SR\nhurdle, N=500", color="#c0392b", ha="left", va="top", fontsize=7)
    lo, hi = np.percentile(srs, [2.5, 97.5])
    for q in (lo, hi): axc.axvline(q, color="#555", ls="--", lw=0.8)
    axc.set_xlabel("Core Sharpe ratio (block bootstrap)"); axc.set_ylabel("Replications"); axc.set_title(f"95% interval: {lo:.2f} to {hi:.2f}", loc="left", fontsize=9)
    axc.text(-0.25, 1.04, "b", transform=axc.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(os.path.join(out, "fig3_robustness.png")); plt.close(fig)

# ---------------------------------------------------------------- main
def main(inp, out, prices_file=None):
    os.makedirs(out, exist_ok=True); R = {}
    px = load_prices(out, prices_file)
    tb = pd.to_numeric(read_exact(os.path.join(inp, "DTB3.csv")).iloc[:, 0], errors="coerce").ffill()
    f5 = ff_read(os.path.join(inp, "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"))
    f3 = ff_read(os.path.join(inp, "F-F_Research_Data_Factors_daily_CSV.zip"))
    mom = ff_read(os.path.join(inp, "F-F_Momentum_Factor_daily_CSV.zip")); mom.columns = ["Mom"]
    rev = ff_read(os.path.join(inp, "F-F_ST_Reversal_Factor_daily_CSV.zip")); rev.columns = ["ST_Rev"]
    aqr = aqr_read(os.path.join(inp, "Time_Series_Momentum_Factors_Monthly.xlsx"))
    with open(os.path.join(inp, "fomc_dates.txt"), encoding="utf-8") as fh: fomc = pd.to_datetime(fh.read().split())
    L = Lab(px, tb); rfm = L.rfm
    FM = mp(f5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].join(mom).join(rev)).join(aqr[["TSMOM"]].rename(columns={"TSMOM": "AQR_TSMOM"}))
    FD = f5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].join(mom).join(rev).join(L.exr["QQQ"].rename("QQQ"))
    FM = FM.join(mp(L.exr["QQQ"]).rename("QQQ"))
    MOD = {"CAPM": ["Mkt-RF"], "FF5+Mom": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]}
    MOD["FF5+Mom+Rev"] = MOD["FF5+Mom"] + ["ST_Rev"]; MOD["FF5+Mom+Rev+AQR"] = MOD["FF5+Mom+Rev"] + ["AQR_TSMOM"]
    MOD["FF5+Mom+Rev+AQR+QQQ"] = MOD["FF5+Mom+Rev+AQR"] + ["QQQ"]
    def reg(y, cols, X=FM, lags=3, per=12):
        d = pd.concat([y.rename("y"), X[cols]], axis=1, join="inner").dropna()
        m = sm.OLS(d.y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        o = dict(alpha=m.params["const"] * per, t=m.tvalues["const"], R2=m.rsquared, n=len(d), end=str(d.index[-1])[:10])
        for c in cols: o["b_" + c] = m.params[c]; o["t_" + c] = m.tvalues[c]
        return o
    M3 = MOD["FF5+Mom+Rev"]

    # sleeves
    ts, W = L.tsmom(return_w=True); ib = L.ibs(); gld = L.me["GLD"].loc[:END_M]
    ibd, held, ntr = L.ibs(daily=True)
    core, wrp = rp(pd.concat([ts.rename("TSMOM"), ib.rename("IBS")], axis=1).dropna())
    fin = (0.9 * core + 0.1 * gld).dropna()
    R["ibs_time_in_market"] = held.loc[:END_DAY].mean(); R["ibs_round_trips"] = ntr; R["ibs_start"] = str(ibd.index[0].date())
    R["tsmom_start"] = str(ts.index[0]); R["mean_rp_weight_tsmom"] = wrp["TSMOM"].loc[S0:END_M].mean()
    Wm = W.loc["2005-07":"2026-10"].fillna(0)
    R["tsmom_gross_long_median"] = Wm.clip(lower=0).sum(axis=1).median(); R["tsmom_gross_short_median"] = (-Wm.clip(upper=0)).sum(axis=1).median()
    R["tsmom_gross_long_max"] = Wm.clip(lower=0).sum(axis=1).max(); R["tsmom_gross_short_max"] = (-Wm.clip(upper=0)).sum(axis=1).max()
    R["all11_from"] = str((W.notna().sum(axis=1) == 11).idxmax() + 1)

    # Table 1
    S = {"IBS (QQQ, rule B)": ib, "TSMOM (11 ETFs)": ts, "Core: IBS + TSMOM": core, "Final: 90% core + 10% gold": fin,
         "QQQ": L.me["QQQ"], "SPY": L.me["SPY"], "60/40 SPY/IEF": 0.6 * L.me["SPY"] + 0.4 * L.me["IEF"]}
    T1 = pd.DataFrame({k: stats_ex(v.loc[S0:END_M], rfm) for k, v in S.items()}).T
    corr = pd.concat([ib.rename("IBS"), ts.rename("TSMOM"), gld.rename("Gold"), L.me["QQQ"].rename("QQQ")], axis=1).loc[S0:END_M].corr()
    T1.to_csv(os.path.join(out, "table1_performance.csv")); corr.to_csv(os.path.join(out, "table1b_correlations.csv"))
    # risk-matched
    ex = pd.DataFrame({"fin": fin, "QQQ": L.me["QQQ"]}).loc[S0:END_M].dropna()
    k = ex.QQQ.std() / ex.fin.std(); lev = ex.fin * k - (k - 1) * 0.005 / 12
    R["lev_k"] = k; R["lev"] = stats_ex(lev, rfm); mix = 0.5 * ex.QQQ + 0.5 * ex.fin; R["mix5050"] = stats_ex(mix, rfm)
    tot = pd.DataFrame({"final": fin, "core": core, "QQQ": L.me["QQQ"]}).loc[S0:END_M].add(rfm.reindex(pd.period_range(S0, END_M, freq="M")), axis=0)
    yr = tot.groupby(tot.index.year).apply(lambda d: (1 + d).prod() - 1); yr.to_csv(os.path.join(out, "calendar_year_total_returns.csv"))
    R["years_core_positive"] = int((yr["core"] > 0).sum()); R["years_n"] = len(yr)

    # gold weight sensitivity (weight fixed in advance at 10%)
    gs = []
    for a, b in (("2005-08", END_M), ("2005-08", "2011-08"), ("2011-09", "2015-12"), ("2016-01", END_M)):
        for wg in (0.0, 0.05, 0.10, 0.20):
            p = ((1 - wg) * core + wg * gld).dropna().loc[a:b]
            gs.append(dict(period=f"{a}/{b}", gold_weight=wg, sharpe=sharpe(p), maxdd_total=stats_ex(p, rfm)["maxdd_total"]))
    pd.DataFrame(gs).to_csv(os.path.join(out, "gold_weight_sensitivity.csv"), index=False)
    R["gold_excess_sharpe"] = {p: sharpe(gld.loc[a:b]) for p, (a, b) in {"full": (S0, END_M), "2011-09/2015-12": ("2011-09", "2015-12")}.items()}
    R["corr_gold_core"] = pd.concat([gld, core], axis=1).loc[S0:END_M].dropna().corr().iloc[0, 1]

    # Table 2
    rows = []
    for nm, y in (("IBS", ib), ("TSMOM", ts), ("Core", core), ("Final", fin)):
        for mn in ("CAPM", "FF5+Mom", "FF5+Mom+Rev", "FF5+Mom+Rev+AQR", "FF5+Mom+Rev+AQR+QQQ"):
            rows.append(dict(strategy=nm, model=mn, **reg(y.loc[S0:END_M], MOD[mn])))
    for mn in ("FF5+Mom", "FF5+Mom+Rev", "FF5+Mom+Rev+QQQ"):
        cols = MOD["FF5+Mom+Rev"] + ["QQQ"] if mn.endswith("QQQ") else MOD[mn]
        rows.append(dict(strategy="IBS daily from 1999", model=mn, **reg(ibd.loc[:END_DAY], cols, X=FD, lags=5, per=252)))
    T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(out, "table2_factor_models.csv"), index=False)

    # Crisis: episodes and quintiles
    w_d = W.copy(); w_d.index = w_d.index + 1
    wdd = w_d.reindex(L.exr.index.to_period("M")); wdd.index = L.exr.index
    tsd = (wdd * L.exr).sum(axis=1, min_count=1).dropna()      # daily TSMOM, before costs
    q = L.px["QQQ"]["Adj Close"]; rows = []
    for pk, tr, dd in zigzag(q, 0.15):
        def cr(x):
            w = x.loc[pk:tr].iloc[1:]
            return (1 + w).prod() - 1 if len(w) and x.index[0] <= pk else np.nan
        rows.append(dict(peak=pk.date(), trough=tr.date(), qqq=dd, tsmom_before_costs=cr(tsd), ibs=cr(ibd)))
    EP = pd.DataFrame(rows); EP.to_csv(os.path.join(out, "qqq_drawdown_episodes.csv"), index=False)
    e = EP.dropna(subset=["tsmom_before_costs"])
    R["episodes_n"] = len(e); R["episodes_tsmom_pos"] = int((e.tsmom_before_costs > 0).sum()); R["episodes_tsmom_mean"] = e.tsmom_before_costs.mean()
    R["episodes_ibs_pos"] = int((e.ibs > 0).sum()); R["episodes_ibs_mean"] = e.ibs.mean()
    Q = pd.DataFrame({"nasdaq": L.me["QQQ"], "tsmom": ts, "aqr": aqr["TSMOM"], "ibs": ib}).loc["2003-08":END_M]
    Q["q"] = pd.qcut(Q.nasdaq, 5, labels=False); QT = Q.groupby("q")[["nasdaq", "tsmom", "aqr", "ibs"]].mean() * 100
    QT.to_csv(os.path.join(out, "quintiles_monthly_pct.csv"))
    a5 = (0.5 * aqr["TSMOM"] + 0.5 * ib).dropna()
    R["dotcom_proxy"] = (1 + a5.loc["2000-04":"2002-09"]).prod() - 1; R["dotcom_qqq"] = (1 + L.me["QQQ"].loc["2000-04":"2002-09"]).prod() - 1

    # Robustness: IBS grid and costs, TSMOM grid, leave-one-out, sub-periods
    g = []
    for rule in ("A", "B"):
        for entry in ("close", "nextopen"):
            for thr in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
                x = L.ibs(thr=thr, rule=rule, entry=entry)
                g.append(dict(rule=rule, entry=entry, thr=thr, sharpe_ibs=sharpe(x.loc[S0:END_M]),
                              sharpe_core=sharpe(rp(pd.concat([ts, x], axis=1).dropna())[0].loc[S0:END_M])))
    G = pd.DataFrame(g); G.to_csv(os.path.join(out, "robust_ibs_grid.csv"), index=False)
    R["ibs_spy_sharpe"] = sharpe(L.ibs(t="SPY").loc[S0:END_M])
    cc = []
    for c in (0, 1, 2, 3, 5, 8, 10):
        x = L.ibs(cost_bps=c); cc.append(dict(cost=c, sharpe_ibs=sharpe(x.loc[S0:END_M]), sharpe_core=sharpe(rp(pd.concat([ts, x], axis=1).dropna())[0].loc[S0:END_M])))
    pd.DataFrame(cc).to_csv(os.path.join(out, "robust_ibs_costs.csv"), index=False)
    tg = []
    for lbs in [(1,), (3,), (6,), (12,), (3, 12), (1, 3, 12), (1, 3, 6, 12), (3, 6, 12)]:
        for com in (30, 60, 120):
            x = L.tsmom(lbs=lbs, com=com); tg.append(dict(lookbacks=str(lbs), com=com, sharpe_ts=sharpe(x.loc[S0:END_M]),
                                                       sharpe_core=sharpe(rp(pd.concat([x, ib], axis=1).dropna())[0].loc[S0:END_M])))
    TG = pd.DataFrame(tg); TG.to_csv(os.path.join(out, "robust_tsmom_grid.csv"), index=False)
    R["loo"] = {a: sharpe(L.tsmom(assets=[z for z in ETFS if z != a]).loc[S0:END_M]) for a in ETFS}
    ts12 = L.tsmom(lbs=(12,)); R["corr_ts12_aqr"] = pd.concat([ts12, aqr["TSMOM"]], axis=1).dropna().corr().iloc[0, 1]
    R["corr_ts_aqr"] = pd.concat([ts, aqr["TSMOM"]], axis=1).dropna().corr().iloc[0, 1]
    R["ts_vs_aqr_sharpe_overlap"] = {"ts": sharpe(pd.concat([ts, aqr["TSMOM"]], axis=1).dropna().iloc[:, 0]), "aqr": sharpe(pd.concat([ts, aqr["TSMOM"]], axis=1).dropna().iloc[:, 1])}
    sub = []
    for a, b in (("2005-08", "2015-12"), ("2016-01", END_M)):
        for nm, y in (("Core", core), ("IBS", ib), ("TSMOM", ts), ("Final", fin)):
            o = reg(y.loc[a:b], M3); sub.append(dict(period=f"{a}/{b}", strategy=nm, sharpe=sharpe(y.loc[a:b]), alpha=o["alpha"], t=o["t"]))
    pd.DataFrame(sub).to_csv(os.path.join(out, "robust_subperiods.csv"), index=False)
    roll = core.loc[S0:END_M].rolling(36).apply(lambda x: x.mean() / x.std() * 12 ** .5)
    R["rolling36_min"] = roll.min(); R["rolling36_min_date"] = str(roll.idxmin())
    ndx = L.ibs(t="^NDX")
    R["ibs_ndx_sharpe"] = {p: sharpe(ndx.loc[a:b]) for p, (a, b) in {"1985-1998": ("1985", "1998"), "1999-2012": ("1999", "2012"), "2013-2026": ("2013", END_M)}.items()}
    R["ibs_ndx_note"] = "index (no dividends), 2 bp per side"

    # Inference
    rng = np.random.default_rng(42)
    for nm, y in (("core", core), ("final", fin)):
        d = pd.concat([y.loc[S0:END_M].rename("y"), FM[M3]], axis=1, join="inner").dropna()
        X = sm.add_constant(d[M3]).values; Y = d.y.values; srs = []; als = []
        for _ in range(5000):
            ix = sbb(len(Y), rng); yy = Y[ix]; srs.append(yy.mean() / yy.std(ddof=1) * 12 ** .5)
            als.append(np.linalg.lstsq(X[ix], yy, rcond=None)[0][0] * 12)
        R[f"boot_{nm}"] = dict(sharpe_ci=list(np.percentile(srs, [2.5, 97.5])), alpha_ci=list(np.percentile(als, [2.5, 97.5])),
                               p_sharpe_le0=float(np.mean(np.array(srs) <= 0)), p_alpha_le0=float(np.mean(np.array(als) <= 0)), n_months=len(Y))
        if nm == "core": np.save(os.path.join(out, "bootstrap_core_sharpe.npy"), np.array(srs))
    allsr = np.r_[G.sharpe_core.values, TG.sharpe_core.values] / np.sqrt(12); V = allsr.var(ddof=1); gm = 0.5772156649
    R["dsr"] = {}
    for N in (len(allsr), 500):
        sr0 = np.sqrt(V) * ((1 - gm) * st.norm.ppf(1 - 1 / N) + gm * st.norm.ppf(1 - 1 / (N * np.e)))
        R["dsr"][str(N)] = dict(hurdle_annual=sr0 * 12 ** .5, core=psr(core.loc[S0:END_M], sr0), final=psr(fin.loc[S0:END_M], sr0),
                                ibs=psr(ib.loc[S0:END_M], sr0), tsmom=psr(ts.loc[S0:END_M], sr0))
    x = core.loc[S0:END_M]; R["top5_removed_core"] = dict(sharpe=sharpe(x.drop(x.nlargest(5).index)), **{k_: v for k_, v in reg(x.drop(x.nlargest(5).index), M3).items() if k_ in ("alpha", "t")})
    R["ibs_mar2020"] = ib.loc["2020-03"]
    d = L.px["QQQ"]; hd = held.loc["2020-02-20":"2020-04-03"]; rr = d["Adj Close"].pct_change().loc[hd.index]
    trades_log = []; cur = None
    for dt, h in hd.items():
        if h == 1: cur = (cur or []) + [(dt, rr.loc[dt])]
        elif cur: trades_log.append(cur); cur = None
    if cur: trades_log.append(cur)
    tl = [dict(first_day_held=str(t[0][0].date()), exit_day=str(t[-1][0].date()), gross_return=float(np.prod([1 + x for _, x in t]) - 1)) for t in trades_log]
    pd.DataFrame(tl).to_csv(os.path.join(out, "ibs_trades_mar2020.csv"), index=False)
    tl = {}
    for nm, y in (("IBS", ib), ("TSMOM", ts), ("Core", core), ("Final", fin), ("QQQ", L.me["QQQ"])):
        y = y.loc[S0:END_M]; qv = y.quantile(.05)
        tl[nm] = dict(skew=st.skew(y), kurt_excess=st.kurtosis(y), cvar5=y[y <= qv].mean(), worst=y.min(), worst_month=str(y.idxmin()))
    pd.DataFrame(tl).T.to_csv(os.path.join(out, "tail_risk.csv"))

    # Rejected sleeves (rules fixed in advance)
    rej = []; rej_series = {}
    def add(name, y, note=""):
        y = y.dropna().loc[:END_M]; o = reg(y.loc[S0:], M3)
        c2 = 0.9 * rp(pd.concat([ts, ib, y], axis=1).dropna())[0] + 0.1 * gld
        rej.append(dict(sleeve=name, start=str(y.index[0]), sharpe=sharpe(y.loc[S0:]), alpha=o["alpha"], t=o["t"], beta_mkt=o["b_Mkt-RF"],
                        corr_ibs=y.corr(ib), final_portfolio_sharpe_with=sharpe(c2.dropna().loc[S0:]), note=note))
    v = L.px["^VIX"]["Close"].reindex(L.exr.index).ffill(); on = np.zeros(len(v)); stt = False
    for i, xv in enumerate(v.values):
        if not stt and xv < 15: stt = True
        elif stt and xv > 23: stt = False
        on[i] = stt
    on = pd.Series(on, index=v.index); vix = mp(on.shift(1).fillna(0) * L.exr["SPY"].fillna(0) - on.diff().abs().fillna(0) * 2 / 1e4)
    add("VIX 15/23 on SPY", vix.loc["1993-03":])
    sa = pd.DataFrame({t: L.px[t]["Adj Close"] for t in SECT}); smr = mp(sa.pct_change(fill_method=None).dropna(how="all")).loc["1999-01":END_M]
    smx = smr.sub(rfm.reindex(smr.index), axis=0); lm = np.log1p(smr).rolling(11).sum().shift(1); rk = lm.rank(axis=1, ascending=False)
    for var in ("long top3", "long-short"):
        w = (rk <= 3).astype(float) / 3
        if var == "long-short": w = w - (rk > 6).astype(float) / 3
        w = w[lm.notna().all(axis=1)]; rr = (w * smx.shift(-1).loc[w.index]).sum(axis=1) - w.diff().abs().sum(axis=1) * 5 / 1e4; rr.index = rr.index + 1
        add(f"Sector rotation, {var}", rr)
        if var == "long top3": rej_series["rot"] = rr.loc[:END_M]
    for t in ("SPY", "QQQ"):
        d = L.px[t]; df = pd.DataFrame({"p": d.index.to_period("M")}, index=d.index)
        df["k"] = df.groupby("p").cumcount() + 1; df["n"] = df.groupby("p")["p"].transform("size")
        h = ((df.n - df.k == 0) | (df.k <= 3)).astype(float); rf_ = L.rfd.reindex(d.index).fillna(0)
        s_ = h * d["Adj Close"].pct_change().fillna(0) + (1 - h) * rf_ - h.diff().abs().fillna(0) * 2 / 1e4
        add(f"Turn of month, {t}", mp(s_ - rf_))
    for t in ("SPY", "QQQ"):
        d = L.px[t]; on_ = d.Open * (d["Adj Close"] / d.Close) / d["Adj Close"].shift(1) - 1; rf_ = L.rfd.reindex(d.index).fillna(0)
        for c in (0, 1): add(f"Overnight {t}, {c} bp per side", mp(on_ - 2 * c / 1e4 - rf_))
    fo = []
    for t in ("SPY", "QQQ"):
        d = L.px[t]; r_ = d["Adj Close"].pct_change(); h = pd.Series(d.index.isin(fomc).astype(float), index=d.index)
        rf_ = L.rfd.reindex(d.index).fillna(0); s_ = h * r_.fillna(0) + (1 - h) * rf_ - h.diff().abs().fillna(0) * 2 / 1e4
        add(f"Pre-FOMC, {t}", mp(s_ - rf_))
        ev = r_[h == 1]; non = r_.loc[ev.index[0]:].drop(ev.index)
        for a, b, lab in (("1994", "2011-03", "1994-2011 (original sample)"), ("2011-04", END_DAY, "2011-2026 (post-publication)")):
            e_, n_ = ev.loc[a:b], non.loc[a:b]
            fo.append(dict(asset=t, period=lab, events=len(e_), mean_event_bp=e_.mean() * 1e4, mean_other_bp=n_.mean() * 1e4,
                           t_diff=(e_.mean() - n_.mean()) / np.sqrt(e_.var() / len(e_) + n_.var() / len(n_))))
    pd.DataFrame(fo).to_csv(os.path.join(out, "pre_fomc_events.csv"), index=False)
    for t in ("GLD", "FXE", "FXY", "UUP"): add(f"IBS rule B on {t}", L.ibs(t=t))
    pd.DataFrame(rej).to_csv(os.path.join(out, "rejected_sleeves.csv"), index=False)
    # beta check: adding sector rotation vs adding passive SPY to the core (with 10% gold)
    bc = []
    for nm, y in (("none", None), ("sector rotation, long top3", rej_series["rot"]), ("passive SPY", L.me["SPY"].loc[:END_M])):
        c2 = (0.9 * (rp(pd.concat([ts, ib], axis=1).dropna())[0] if y is None else rp(pd.concat([ts, ib, y], axis=1).dropna())[0]) + 0.1 * gld).dropna().loc[S0:END_M]
        o = reg(c2, M3); bc.append(dict(added=nm, sharpe=sharpe(c2), maxdd_total=stats_ex(c2, rfm)["maxdd_total"], alpha=o["alpha"], t=o["t"], beta_mkt=o["b_Mkt-RF"]))
    pd.DataFrame(bc).to_csv(os.path.join(out, "rejected_beta_check.csv"), index=False)
    R["final_sharpe_for_reference"] = sharpe(fin.loc[S0:END_M])

    # ETF vs futures (TSMOM); expense ratios in % p.a., approximate (QQQ, GLD verified Dec 2026; others to verify with issuers)
    ER = pd.Series({"QQQ": 0.18, "SPY": 0.0945, "EZU": 0.50, "EWJ": 0.49, "IEF": 0.15, "TLT": 0.15, "GLD": 0.40, "DBC": 0.85, "UUP": 0.77, "FXE": 0.40, "FXY": 0.40}) / 100
    def impl(kind):
        Wn = W.loc[:"2026-10"].fillna(0); fwd = L.me.shift(-1).loc[Wn.index].fillna(0)
        if kind == "futures": fwd = fwd + ER / 12
        r = (Wn * fwd).sum(axis=1) - Wn.diff().abs().sum(axis=1) * 5 / 1e4
        if kind == "futures": r -= Wn.abs().sum(axis=1) * 4 / 12 / 1e4
        if kind == "etf_retail": r -= (Wn.clip(lower=0).sum(axis=1) - 1).clip(lower=0) * 0.015 / 12 + (-Wn.clip(upper=0)).sum(axis=1) * 0.0075 / 12
        r.index = r.index + 1
        f = (0.9 * rp(pd.concat([r, ib], axis=1).dropna())[0] + 0.1 * gld).dropna().loc[S0:END_M]
        r = r.loc[S0:END_M]
        return dict(excess_ann=r.mean() * 12, sharpe=sharpe(r), final_sharpe=sharpe(f), final_n=len(f), final_start=str(f.index[0]))
    pd.DataFrame({k_: impl(k_) for k_ in ("etf_tbill", "etf_retail", "futures")}).T.to_csv(os.path.join(out, "implementation_etf_vs_futures.csv"))

    # futures contract granularity for the TSMOM sleeve (approximate notionals, USD; verify with exchanges)
    # Contract specifications checked on exchange sites, market levels of early December 2026 (see paper, Section 9.2):
    # MES $5 x S&P 500; MNQ $2 x Nasdaq-100; MGC 10 oz; M6E EUR 12,500; MJY JPY 1,250,000 (CME);
    # Micro-EURO STOXX 50 EUR 1 x index (Eurex); Micro Nikkei (USD) $0.50 x index (CME); 10-year note and bond: $100,000 face.
    spx = L.px["SPY"]["Close"].iloc[-1] * 10; ndxl = L.px["^NDX"]["Close"].iloc[-1]
    GOLD, EURUSD, USDJPY, SX5E, NKY = 3781.0, 1.083, 160.8, 6208.0, 59945.0
    NOT = pd.Series({"SPY": 5 * spx, "QQQ": 2 * ndxl, "EZU": SX5E * EURUSD, "EWJ": 0.5 * NKY, "IEF": 110000, "TLT": 115000,
                     "GLD": 10 * GOLD, "FXE": 12500 * EURUSD, "FXY": 1250000 / USDJPY})
    volm = L.exr.ewm(com=60, min_periods=60).std() * np.sqrt(261); volm = volm.groupby(volm.index.to_period("M")).last()
    gr = []
    for A in (50e3, 100e3, 250e3, 500e3, 1e6):
        te = []
        for dt, row in Wm.iterrows():
            tgt = row[NOT.index] * A; real = (tgt / NOT).round() * NOT / A; dw = real - row[NOT.index]
            te.append(np.sqrt(((dw * volm.loc[dt, NOT.index]) ** 2).sum()))
        gr.append(dict(account_usd=int(A), tracking_error_mean=np.mean(te), tracking_error_p95=np.percentile(te, 95)))
    pd.DataFrame(gr).to_csv(os.path.join(out, "futures_granularity.csv"), index=False); NOT.to_csv(os.path.join(out, "futures_notionals_approx.csv"))
    make_figures(out, fin, L, rfm, EP, QT, G, np.load(os.path.join(out, "bootstrap_core_sharpe.npy")), R)

    # monthly series for the record
    pd.DataFrame({"IBS": ib, "TSMOM": ts, "Gold_excess": gld, "Core": core, "Final": fin, "RF": rfm}).loc["2003-08":END_M].to_csv(os.path.join(out, "monthly_returns.csv"))
    with open(os.path.join(out, "key_numbers.json"), "w", encoding="utf-8") as fh: json.dump(R, fh, indent=1, default=float)
    return R

if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the package folder
    ap = argparse.ArgumentParser(description="Replicate every result of the paper.")
    ap.add_argument("--inputs", default=os.path.join(here, "data"), help="folder with the input files (default: data)")
    ap.add_argument("--out", default=os.path.join(here, "output"), help="output folder (default: output)")
    ap.add_argument("--prices", default=os.path.join(here, "data", "prices"), help="price snapshot folder (default: data/prices)")
    a = ap.parse_args(); main(a.inputs, a.out, a.prices if a.prices and os.path.exists(a.prices) else None)
