import os
import sys

from main import KalmanFilterDynamicFairValueModel, MatplotlibUI, Primary


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[96m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    MAGENTA = "\033[95m"
    WHITE = "\033[97m"


BANNER = f"""{Colors.CYAN}{Colors.BOLD}
██╗  ██╗███████╗██████╗     ███████╗ █████╗ ██╗██████╗     ██╗   ██╗ █████╗ ██╗     ██╗   ██╗███████╗
██║ ██╔╝██╔════╝██╔══██╗    ██╔════╝██╔══██╗██║██╔══██╗    ██║   ██║██╔══██╗██║     ██║   ██║██╔════╝
█████╔╝ █████╗  ██║  ██║    █████╗  ███████║██║██████╔╝    ██║   ██║███████║██║     ██║   ██║█████╗  
██╔═██╗ ██╔══╝  ██║  ██║    ██╔══╝  ██╔══██║██║██╔══██╗    ╚██╗ ██╔╝██╔══██║██║     ██║   ██║██╔══╝  
██║  ██╗██║     ██████╔╝    ██║     ██║  ██║██║██║  ██║     ╚████╔╝ ██║  ██║███████╗╚██████╔╝███████╗
╚═╝  ╚═╝╚═╝     ╚═════╝     ╚═╝     ╚═╝  ╚═╝╚═╝╚═╝  ╚═╝      ╚═══╝  ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚══════╝{Colors.RESET}
{Colors.YELLOW}{Colors.BOLD}                  Kalman Filter Dynamic Fair Value Shell  •  by Khairi{Colors.RESET}
"""


class KFDShell:
    DEFAULTS = {
        "symbol": "AAPL",
        "period": "20y",
        "chart_days": 252,
        "delta_min": 0.001,
        "delta_max": 0.5,
        "delta_steps": 10,
        "r_scale": 0.5,
        "train_days": 1000,
        "z_threshold": 2.0,
    }

    def __init__(self):
        self.config = dict(self.DEFAULTS)
        self.status_msg = ""

    def clearScreen(self):
        if sys.stdout.isatty():
            os.system("clear")

    def promptValue(self, label, current, cast_fn, validator=None):
        raw = input(f"  {Colors.CYAN}>{Colors.RESET} {label} [{Colors.YELLOW}{current}{Colors.RESET}]: ").strip()
        if not raw:
            return current
        val = cast_fn(raw)
        if validator and not validator(val):
            raise ValueError(f"Invalid value '{val}' for {label}.")
        return val

    def renderHome(self):
        self.clearScreen()
        print(BANNER)
        cfg = self.config
        print(f"  {Colors.BOLD}{Colors.WHITE}┌─────────────────────────── ACTIVE CONFIGURATION ───────────────────────────┐{Colors.RESET}")
        print(
            f"  {Colors.WHITE}│{Colors.RESET}  Ticker Symbol : {Colors.GREEN}{Colors.BOLD}{cfg['symbol']:<10}{Colors.RESET}"
            f"Period : {Colors.CYAN}{cfg['period']:<8}{Colors.RESET}"
            f"Chart Window : {Colors.CYAN}{cfg['chart_days']} days{Colors.RESET}"
        )
        print(
            f"  {Colors.WHITE}│{Colors.RESET}  Delta Ratios  : {Colors.YELLOW}{cfg['delta_min']} -> {cfg['delta_max']}{Colors.RESET} "
            f"({cfg['delta_steps']} geomspace steps)"
        )
        print(
            f"  {Colors.WHITE}│{Colors.RESET}  Noise Config  : {Colors.MAGENTA}R = {cfg['r_scale']} * base_var{Colors.RESET}  |  "
            f"Train: {Colors.CYAN}{cfg['train_days']}d{Colors.RESET}  |  Band: {Colors.CYAN}±{cfg['z_threshold']}σ{Colors.RESET}"
        )
        print(f"  {Colors.BOLD}{Colors.WHITE}└────────────────────────────────────────────────────────────────────────────┘{Colors.RESET}")

        if self.status_msg:
            print(f"\n  {self.status_msg}")
            self.status_msg = ""

        print(f"\n  {Colors.BOLD}MAIN MENU{Colors.RESET}")
        print(f"  {Colors.GREEN}[1]{Colors.RESET} Run Kalman Fair Value & Open Chart")
        print(f"  {Colors.CYAN}[2]{Colors.RESET} Symbols / Tickers Settings")
        print(f"  {Colors.CYAN}[3]{Colors.RESET} Delta Ratios Settings")
        print(f"  {Colors.CYAN}[4]{Colors.RESET} Noises (R) & Calibration Settings")
        print(f"  {Colors.YELLOW}[5]{Colors.RESET} Set to Default")
        print(f"  {Colors.BLUE}[6]{Colors.RESET} Force Re-download Market Data (Refresh Cache)")
        print(f"  {Colors.RED}[0]{Colors.RESET} Exit\n")

    def runAnalysis(self, force_refresh=False):
        cfg = self.config
        print(f"\n  {Colors.CYAN}[*]{Colors.RESET} Loading market data for {Colors.BOLD}{cfg['symbol']}{Colors.RESET} ({cfg['period']})...")
        primary = Primary(cfg["symbol"], period=cfg["period"])
        price_df = primary.closedTrigger(force_refresh=force_refresh)

        print(f"  {Colors.CYAN}[*]{Colors.RESET} Calibrating Kalman noises via Innovation Log-Likelihood...")
        model = KalmanFilterDynamicFairValueModel(price_df, cfg)
        stats = model.kalmanFilterCalculation()
        series_df, ticker = model.buildFullSeries(stats)

        last = series_df.iloc[-1]
        z_val = float(last["ZScore"])
        z_thresh = cfg["z_threshold"]
        if z_val < -z_thresh:
            regime = f"{Colors.GREEN}{Colors.BOLD}UNDERVALUED (Z < -{z_thresh:.1f}){Colors.RESET}"
        elif z_val > z_thresh:
            regime = f"{Colors.RED}{Colors.BOLD}OVERVALUED (Z > +{z_thresh:.1f}){Colors.RESET}"
        else:
            regime = f"{Colors.YELLOW}FAIR VALUE RANGE (Within ±{z_thresh:.1f}σ){Colors.RESET}"

        print(f"\n  {Colors.BOLD}{Colors.GREEN}=== KALMAN CALIBRATION & FAIR VALUE REPORT ({ticker}) ==={Colors.RESET}")
        print(f"  Training Window  : First {stats['train_days']} trading days (Total rows: {len(series_df)})")
        print(f"  Base Variance    : {stats['base_var']:.6e}")
        print(f"  Market Noise (R) : {stats['r_val']:.6e}  (scale = {cfg['r_scale']})")
        print(f"  Best Process (Q) : {stats['best_q']:.6e}  (best delta = {stats['best_delta']:.5f})")
        print(f"  Min Penalty NLL  : {stats['min_nll']:.2f}")
        print(f"  ------------------------------------------------------------")
        print(f"  Latest Date      : {series_df.index[-1].strftime('%Y-%m-%d')}")
        print(f"  Market Close     : {last['Close']:.4f}")
        print(f"  KFD Fair Value   : {last['FairValue']:.4f}  (Band: [{last['Lower']:.2f}, {last['Upper']:.2f}])")
        print(f"  Latest Z-Score   : {z_val:+.3f}  ->  {regime}")

        print(f"\n  {Colors.BOLD}Recent 5 Trading Days:{Colors.RESET}")
        tail_df = series_df[["Close", "FairValue", "Lower", "Upper", "ZScore"]].tail(5)
        for dt, row in tail_df.iterrows():
            print(
                f"    {dt.strftime('%Y-%m-%d')}  |  Close: {row['Close']:9.3f}  |  "
                f"Fair: {row['FairValue']:9.3f}  |  Z: {row['ZScore']:+6.2f}"
            )

        print(f"\n  {Colors.CYAN}[*]{Colors.RESET} Saving chart & opening Matplotlib UI...")
        ui = MatplotlibUI(series_df, ticker, stats, cfg)
        saved_path = ui.render(show_window=True)
        print(f"  {Colors.GREEN}[+]{Colors.RESET} High-res PNG saved to: {Colors.BOLD}{saved_path}{Colors.RESET}")
        input(f"\n  Press {Colors.BOLD}Enter{Colors.RESET} to return to Home...")

    def configureSymbols(self):
        print(f"\n  {Colors.BOLD}--- SYMBOLS / TICKERS SETTINGS ---{Colors.RESET} (Press Enter to keep current)")
        print(f"  {Colors.DIM}Examples: AAPL, NVDA, MSFT, GOLD, GC=F, BTC-USD, SPY{Colors.RESET}")
        sym = self.promptValue("Ticker Symbol", self.config["symbol"], lambda s: s.upper(), lambda s: len(s) > 0)
        period = self.promptValue(
            "History Period (e.g. 2y, 5y, 10y, 20y, max)",
            self.config["period"],
            str,
            lambda s: len(s) > 0,
        )
        chart_days = self.promptValue(
            "Chart Zoom Window (trading days)",
            self.config["chart_days"],
            int,
            lambda n: n >= 10,
        )
        self.config["symbol"] = sym
        self.config["period"] = period
        self.config["chart_days"] = chart_days
        self.status_msg = f"{Colors.GREEN}[✓] Updated ticker settings: {sym} ({period}, view {chart_days}d).{Colors.RESET}"

    def configureDeltas(self):
        print(f"\n  {Colors.BOLD}--- DELTA RATIOS SETTINGS (Q = delta * R) ---{Colors.RESET} (Press Enter to keep current)")
        d_min = self.promptValue("Minimum Delta (> 0)", self.config["delta_min"], float, lambda x: x > 0)
        d_max = self.promptValue("Maximum Delta (> min)", self.config["delta_max"], float, lambda x: x > d_min)
        steps = self.promptValue("Number of Geomspace Candidates (>= 2)", self.config["delta_steps"], int, lambda n: n >= 2)
        self.config["delta_min"] = d_min
        self.config["delta_max"] = d_max
        self.config["delta_steps"] = steps
        self.status_msg = f"{Colors.GREEN}[✓] Updated delta ratios: {d_min} -> {d_max} ({steps} steps).{Colors.RESET}"

    def configureNoises(self):
        print(f"\n  {Colors.BOLD}--- NOISES (R) & CALIBRATION SETTINGS ---{Colors.RESET} (Press Enter to keep current)")
        r_scale = self.promptValue(
            "Market Noise R Multiplier (R = scale * base_var)",
            self.config["r_scale"],
            float,
            lambda x: x > 0,
        )
        train_days = self.promptValue(
            "Calibration Training Window (days)",
            self.config["train_days"],
            int,
            lambda n: n >= 30,
        )
        z_thresh = self.promptValue(
            "Band / Signal Z-Score Threshold (σ)",
            self.config["z_threshold"],
            float,
            lambda x: x > 0,
        )
        self.config["r_scale"] = r_scale
        self.config["train_days"] = train_days
        self.config["z_threshold"] = z_thresh
        self.status_msg = (
            f"{Colors.GREEN}[✓] Updated noise settings: R_scale={r_scale}, "
            f"train={train_days}d, band=±{z_thresh}σ.{Colors.RESET}"
        )

    def resetDefaults(self):
        self.config = dict(self.DEFAULTS)
        self.status_msg = f"{Colors.YELLOW}[↺] All settings restored to default values.{Colors.RESET}"

    def run(self):
        while True:
            try:
                self.renderHome()
                choice = input(f"  {Colors.BOLD}Select menu [0-6]: {Colors.RESET}").strip()

                if choice == "1":
                    self.runAnalysis(force_refresh=False)
                elif choice == "2":
                    self.configureSymbols()
                elif choice == "3":
                    self.configureDeltas()
                elif choice == "4":
                    self.configureNoises()
                elif choice == "5":
                    self.resetDefaults()
                elif choice == "6":
                    self.runAnalysis(force_refresh=True)
                elif choice == "0" or choice.lower() in {"q", "exit", "quit"}:
                    print(f"\n  {Colors.CYAN}Goodbye! — KFD Fair Value by Khairi{Colors.RESET}\n")
                    break
                else:
                    self.status_msg = f"{Colors.RED}[!] Invalid option '{choice}'. Please choose 0-6.{Colors.RESET}"
            except (KeyboardInterrupt, EOFError):
                print(f"\n\n  {Colors.CYAN}Interrupted. Exiting KFD Fair Value Shell.{Colors.RESET}\n")
                break
            except Exception as exc:
                self.status_msg = f"{Colors.RED}[Error] {exc}{Colors.RESET}"


if __name__ == "__main__":
    KFDShell().run()
