import pandas as pd
from dateutil.relativedelta import relativedelta


def do_phase_space(df, dim, tau):
    """Time-delay embedding of the univariate column 'x1' into `dim` dimensions
    with delay `tau` (Takens). Produces columns x1..x{dim}."""
    for i in range(dim):
        df["x" + str(i + 1)] = df["x1"].shift(i * tau)
    return df.dropna()


def split_dataset_by_months(df, n_months):
    start_date = df.index.min()
    split_date = start_date + relativedelta(months=n_months)
    return df[df.index <= split_date], df[df.index > split_date]
