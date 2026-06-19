import numpy as np 
from scipy.signal import savgol_filter
from scipy.stats import spearmanr
import pandas as pd

def smooth_signal(data, window_size):
    return pd.Series(data).rolling(window=window_size).mean().dropna().values

# def extract_trend(hi, window_length=None, polyorder=2):
#     n = len(hi)
#     window_length = n//50

#     trend = savgol_filter(hi, window_length, polyorder)
#     return trend

def extract_trend(hi, window_length=None, polyorder=2):
    n = len(hi)
    
    if window_length is None:
        window_length = n // 5 
        if window_length % 2 == 0:
            window_length += 1
    
    if window_length >= n:
        window_length = n - 1 if (n - 1) % 2 != 0 else n - 2
    if window_length < polyorder + 2:
        return hi 

    trend = savgol_filter(hi, window_length, polyorder)
    return trend

# def calculate_monotonicity(trend):
#     diffs = np.diff(trend)
#     k_minus_1 = len(diffs)
        
#     signs = np.sign(diffs)
#     mon = np.abs(np.sum(signs)) / k_minus_1
#     return mon

# def calculate_monotonicity(trend):
#     diffs = np.diff(trend)
#     mon = np.abs(np.sum(diffs)) / (np.sum(np.abs(diffs)) + 1e-12)
#     return mon

def calculate_monotonicity(trend):
    t = np.arange(len(trend))
    coef, _ = spearmanr(t, trend)
    return np.abs(coef)

def calculate_trendability(hi):
    time_indices = np.arange(len(hi))
    if len(hi) < 2: return 0.0
    corr_matrix = np.corrcoef(time_indices, hi)
    return np.abs(corr_matrix[0, 1])

def calculate_robustness(hi, trend, xi=1.0):
    xt = trend
    xr = hi - xt
    k = len(hi)
    
    trend_range = np.max(xt) - np.min(xt)
        
    sum_term = np.sum(np.abs(xr / trend_range))
    rob = np.exp(- (xi / k) * sum_term)
    return rob

def calculate_prognosability(list_of_hi_series):
    end_values = []
    range_values = []

    for hi in list_of_hi_series:
        if len(hi) > 0:
            val_end = hi[-1]
            val_start = hi[0]
            end_values.append(val_end)
            range_values.append(np.abs(val_start - val_end))

    std_end = np.std(end_values)

    mean_range = np.mean(range_values)

    prog_score = np.exp(- std_end / mean_range)
    return prog_score

def calculate_discriminability(healthy_list, broken_list):
    healthy_stds = [np.std(h) for h in healthy_list if len(h)>1]
    avg_healthy_noise = np.mean(healthy_stds)
    
    broken_amps = [np.abs(b[-1] - b[0]) for b in broken_list if len(b)>1]
    avg_broken_signal = np.mean(broken_amps)
        
    noise_to_signal_ratio = avg_healthy_noise / avg_broken_signal
    
    return 1 / (1 + noise_to_signal_ratio)
