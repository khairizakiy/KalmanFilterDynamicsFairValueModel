from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "db"
CHART_DIR = BASE_DIR / "charts"


class KalmanFilterDynamicFairValueNoises:
    def __init__(self, log_prices, delta_min=0.001, delta_max=0.5, delta_steps=10, r_scale=0.5):
        self.logPrice = log_prices
        self.deltas = np.geomspace(delta_min, delta_max, num=delta_steps)
        self.r_scale = r_scale

    def baseVar(self):
        self.base_var = float(np.var(np.diff(self.logPrice)))
        return self.base_var

    def noises_forCandidateR(self):
        self.r_val = float(self.r_scale * self.baseVar())
        return self.r_val

    def functionsCandidateQ(self):
        self.q_candidates = self.deltas * self.noises_forCandidateR()
        return self.q_candidates

    def runSinglePass(self, prices_1d, q_val, r_val):
        nll = 0.0
        fair_val = float(prices_1d[0])
        unc = float(r_val)
        for t in range(1, len(prices_1d)):
            pred_fair = fair_val
            pred_unc = unc + q_val
            err = float(prices_1d[t]) - pred_fair
            total_var = pred_unc + r_val
            nll += np.log(total_var) + (err ** 2) / total_var
            gain = pred_unc / total_var
            fair_val = pred_fair + gain * err
            unc = (1.0 - gain) * pred_unc
        return float(nll)

    def kalmanLoop(self):
        train_array = self.logPrice
        r_val = self.noises_forCandidateR()
        q_list = self.functionsCandidateQ()
        min_nll = float("inf")
        best_q = None
        best_delta = None

        for delta, q_cand in zip(self.deltas, q_list):
            nll = self.runSinglePass(train_array, float(q_cand), r_val)
            if nll < min_nll:
                min_nll = nll
                best_q = float(q_cand)
                best_delta = float(delta)

        return min_nll, best_q, r_val, best_delta, self.base_var


class KalmanFilterDynamicFairValueModel:
    def __init__(self, price_df, config):
        self.price = price_df
        self.config = config

    def logPriceCalculation(self):
        close_df = self.price["Close"]
        n_train = min(self.config["train_days"], max(30, len(close_df) // 2))
        train_slice = close_df.iloc[:n_train]
        self.log_price = np.log(train_slice).to_numpy().ravel()
        self.actual_train_days = n_train
        return self.log_price

    def kalmanFilterCalculation(self):
        train_log = self.logPriceCalculation()
        noises = KalmanFilterDynamicFairValueNoises(
            train_log,
            delta_min=self.config["delta_min"],
            delta_max=self.config["delta_max"],
            delta_steps=self.config["delta_steps"],
            r_scale=self.config["r_scale"],
        )
        min_nll, best_q, r_val, best_delta, base_var = noises.kalmanLoop()
        return {
            "min_nll": min_nll,
            "best_q": best_q,
            "r_val": r_val,
            "best_delta": best_delta,
            "base_var": base_var,
            "train_days": self.actual_train_days,
        }

    def buildFullSeries(self, stats):
        close_s = self.price["Close"].iloc[:, 0]
        vol_s = self.price["Volume"].iloc[:, 0]
        ticker = str(self.price["Close"].columns[0])

        log_p = np.log(close_s.to_numpy())
        fair_val = float(log_p[0])
        unc = float(stats["r_val"])
        best_q = float(stats["best_q"])
        r_val = float(stats["r_val"])
        z_thresh = float(self.config["z_threshold"])

        fairs = [fair_val]
        bands = [np.sqrt(unc)]
        z_scores = [0.0]
        gains = [0.5]

        for t in range(1, len(log_p)):
            pred_fair = fair_val
            pred_unc = unc + best_q
            err = float(log_p[t]) - pred_fair
            total_var = pred_unc + r_val
            std_dev = np.sqrt(total_var)

            z_scores.append(err / std_dev)
            fairs.append(pred_fair)
            bands.append(std_dev)

            gain = pred_unc / total_var
            gains.append(gain)
            fair_val = pred_fair + gain * err
            unc = (1.0 - gain) * pred_unc

        fairs_arr = np.array(fairs)
        bands_arr = np.array(bands)

        out = pd.DataFrame(
            {
                "Close": close_s,
                "FairValue": np.exp(fairs_arr),
                "Upper": np.exp(fairs_arr + z_thresh * bands_arr),
                "Lower": np.exp(fairs_arr - z_thresh * bands_arr),
                "ZScore": z_scores,
                "Gain": gains,
                "Volume": vol_s,
            },
            index=close_s.index,
        )
        return out, ticker


class Primary:
    def __init__(self, symbol, period="20y"):
        self.symbol = symbol.strip().upper()
        self.period = period
        DB_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in self.symbol).lower()
        self.feather_path = DB_DIR / f"{safe_name}_{self.period}.feather"

    def closedTrigger(self, force_refresh=False):
        if not force_refresh and self.feather_path.exists():
            self.price = pd.read_feather(self.feather_path)
            return self.price

        raw_df = yf.download([self.symbol], period=self.period, progress=False)
        if raw_df is None or raw_df.empty:
            raise ValueError(f"No market data returned by yfinance for symbol '{self.symbol}'.")

        stacked = raw_df[["Close", "Volume"]].astype("float32").stack(future_stack=True)
        price_converted = stacked.unstack().ffill(limit=4).dropna()
        if len(price_converted) < 40:
            raise ValueError(f"Not enough history ({len(price_converted)} rows) for '{self.symbol}'.")

        price_converted.to_feather(self.feather_path)
        self.price = pd.read_feather(self.feather_path)
        return self.price


class MatplotlibUI:
    def __init__(self, series_df, ticker, stats, config):
        self.data = series_df
        self.ticker = ticker
        self.stats = stats
        self.config = config

    def render(self, show_window=True):
        days = self.config["chart_days"]
        z_thresh = self.config["z_threshold"]
        view = self.data.tail(days)

        plt.style.use("dark_background")
        fig, (ax1, ax2, ax3) = plt.subplots(
            3,
            1,
            figsize=(13.5, 8.8),
            sharex=True,
            gridspec_kw={"height_ratios": [3.0, 1.3, 1.0]},
        )
        fig.patch.set_facecolor("#0d1117")

        for ax in (ax1, ax2, ax3):
            ax.set_facecolor("#161b22")
            ax.grid(True, color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)

        ax1.plot(view.index, view["Close"], color="#58a6ff", lw=1.6, label="Market Close")
        ax1.plot(view.index, view["FairValue"], color="#f0883e", lw=1.8, label="Kalman Fair Value")
        ax1.fill_between(
            view.index,
            view["Lower"],
            view["Upper"],
            color="#f0883e",
            alpha=0.14,
            label=f"±{z_thresh:.1f}σ Band",
        )

        buys = view[view["ZScore"] < -z_thresh]
        sells = view[view["ZScore"] > z_thresh]
        ax1.scatter(
            buys.index,
            buys["Close"],
            color="#3fb950",
            marker="^",
            s=55,
            zorder=5,
            label=f"Undervalued (Z < -{z_thresh:.1f})",
        )
        ax1.scatter(
            sells.index,
            sells["Close"],
            color="#f85149",
            marker="v",
            s=55,
            zorder=5,
            label=f"Overvalued (Z > +{z_thresh:.1f})",
        )

        last = view.iloc[-1]
        title_txt = (
            f"{self.ticker} — KFD Fair Value by Khairi  |  Close: {last['Close']:.2f}  "
            f"Fair: {last['FairValue']:.2f}  Z: {last['ZScore']:+.2f}  |  "
            f"Best Q: {self.stats['best_q']:.2e}  R: {self.stats['r_val']:.2e}  "
            f"NLL: {self.stats['min_nll']:.1f}"
        )
        ax1.set_title(title_txt, fontsize=11, fontweight="bold", color="#e6edf3", pad=12)
        ax1.set_ylabel("Price", color="#c9d1d9")
        ax1.legend(
            loc="upper left",
            frameon=True,
            facecolor="#0d1117",
            edgecolor="#30363d",
            fontsize=8.5,
            ncol=3,
        )

        ax2.plot(view.index, view["ZScore"], color="#d2a8ff", lw=1.3, label="Innovation Z-Score")
        ax2.axhline(z_thresh, color="#f85149", ls="--", lw=1.0)
        ax2.axhline(0.0, color="#8b949e", ls="-", lw=0.8)
        ax2.axhline(-z_thresh, color="#3fb950", ls="--", lw=1.0)
        ax2.fill_between(
            view.index,
            view["ZScore"],
            z_thresh,
            where=(view["ZScore"] > z_thresh),
            color="#f85149",
            alpha=0.25,
        )
        ax2.fill_between(
            view.index,
            view["ZScore"],
            -z_thresh,
            where=(view["ZScore"] < -z_thresh),
            color="#3fb950",
            alpha=0.25,
        )
        ax2.set_ylabel("Z-Score", color="#c9d1d9")

        vol_colors = np.where(view["Close"].diff() >= 0, "#2ea043", "#da3633")
        ax3.bar(view.index, view["Volume"], color=vol_colors, alpha=0.75, width=1.0)
        ax3.plot(view.index, view["Volume"].rolling(20).mean(), color="#e3b341", lw=1.1, label="20D Avg Vol")
        ax3.set_ylabel("Volume", color="#c9d1d9")
        ax3.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8)

        plt.tight_layout()

        CHART_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in self.ticker).lower()
        out_path = CHART_DIR / f"{safe_name}_kfd_fairvalue.png"
        fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())

        if show_window and "agg" not in plt.get_backend().lower():
            plt.show()
        else:
            plt.close(fig)

        return out_path
