# Data Manipulation 
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns

# Maths and Statistics
import math
from scipy.signal import periodogram


def time_series_split(df, date_col, cutoff_date=None, n_val_days=None, verbose=True):
    """
    Split a time series DataFrame into training and validation sets.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.
    date_col : str
        The name of the date column (must be datetime type or convertible).
    cutoff_date : str or pd.Timestamp, optional
        The date separating train and validation data.
        All rows <= cutoff_date go to train; rows > cutoff_date go to validation.
    n_val_days : int, optional
        Number of days at the end of the dataset to use for validation.
        If provided, cutoff_date is computed automatically.
    verbose : bool, optional
        Whether to print start/end dates for train and validation.

    Returns
    -------
    train_df : pd.DataFrame
        Training data (before cutoff date).
    val_df : pd.DataFrame
        Validation data (after cutoff date).
    cutoff_date : pd.Timestamp
        The actual cutoff date used.
    """

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)

    # Automatically determine cutoff_date if n_val_days is given
    if n_val_days is not None:
        cutoff_date = df[date_col].max() - pd.Timedelta(days=n_val_days)
    elif cutoff_date is None:
        raise ValueError("You must provide either cutoff_date or n_val_days.")

    # Split the data
    train_df = df[df[date_col] <= cutoff_date].copy()
    val_df = df[df[date_col] > cutoff_date].copy()

    # Display info
    if verbose:
        print(f"Train Start Date: {train_df[date_col].min().date()}")
        print(f"Train End Date:   {train_df[date_col].max().date()}")
        print(f"Validation Start Date: {val_df[date_col].min().date()}")
        print(f"Validation End Date:   {val_df[date_col].max().date()}")

    return train_df, val_df, pd.to_datetime(cutoff_date)

def seasonal_plot(df, y, period, freq, figsize=(15, 6), show_legend=True, agg='mean'):
    """
    Draws two-panel plot:
    Left: aggregated bar chart by freq
    Right: seasonal line plot (values of y by freq within each period)

    Parameters:
    -----------
    df : DataFrame
        Input data with datetime-based index and y, period, freq columns.
    y : str
        Column name of the numeric variable to plot.
    period : str
        Column defining the seasonal grouping (e.g., 'year', 'week').
    freq : str
        Column defining the frequency within period (e.g., 'month', 'day').
    show_legend : bool, default=True
        Whether to display the legend on the right plot.
    agg : {'mean', 'sum'}, default='mean'
        Whether to use average or sum for aggregation.
    """

    sns.set_style("whitegrid")

    # Validate aggregation argument
    if agg not in ['mean', 'sum']:
        raise ValueError("Parameter 'agg' must be either 'mean' or 'sum'.")

    # Create grid layout: 1 row, 2 columns (right wider)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=(1, 2))
    ax_bar = fig.add_subplot(gs[0, 0])   # left panel
    ax_line = fig.add_subplot(gs[0, 1])  # right panel

    # --- Bar chart (left) ---
    if agg == 'mean':
        bar_df = df.groupby(freq, as_index=False, observed=True)[y].mean()
        bar_title = f"Average {y.title()} by {freq.title()}"
    else:
        bar_df = df.groupby(freq, as_index=False, observed=True)[y].sum()
        bar_title = f"Total {y.title()} by {freq.title()}"

    sns.barplot(x=freq, y=y, data=bar_df, ax=ax_bar, color="skyblue")
    ax_bar.set_title(bar_title)
    ax_bar.set_xlabel(freq.title())
    ax_bar.tick_params(axis='x', rotation=30)
    ax_bar.set_ylabel(y.title())
    ax_bar.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

    # --- Seasonal line plot (right) ---
    sns.lineplot(
        x=freq,
        y=y,
        hue=period,
        data=df,
        ax=ax_line,
        palette='tab10',
        estimator=agg
    )

    # --- Conditional legend ---
    if show_legend:
        n_periods = df[period].nunique()
        ncols = min(n_periods, 10)
        nrows = math.ceil(n_periods / ncols)
        legend_y = 1.1 + (nrows - 1) * 0.1

        ax_line.legend(
            title=period.title(),
            bbox_to_anchor=(0.5, legend_y),
            loc="upper center",
            ncol=ncols,
            frameon=False
        )
    else:
        ax_line.get_legend().remove()

    # --- Titles and labels ---
    line_title_prefix = "Average" if agg == 'mean' else "Total"
    ax_line.set_title(f"{line_title_prefix} {y.title()} by {freq.title()} within each {period.title()}", pad=40)
    ax_line.set_xlabel(freq.title())
    ax_line.set_ylabel(y.title())
    ax_line.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

    plt.tight_layout()
    plt.show()


def plot_periodogram(ts, detrend='linear', ax=None):
    
    fs = pd.Timedelta("365D") / pd.Timedelta("1D")
    freqencies, spectrum = periodogram(
        ts,
        fs=fs,
        detrend=detrend,
        window="boxcar",
        scaling='spectrum',
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    ax.step(freqencies, spectrum, color="purple")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 6, 12, 26, 52, 104])
    ax.set_xticklabels(
        [
            "Annual (1)",
            "Semiannual (2)",
            "Quarterly (4)",
            "Bimonthly (6)",
            "Monthly (12)",
            "Biweekly (26)",
            "Weekly (52)",
            "Semiweekly (104)",
        ],
        rotation=30,
    )
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_ylabel("Variance")
    ax.set_title("Periodogram")
    return ax
