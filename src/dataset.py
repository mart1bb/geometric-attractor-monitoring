import numpy as np
import pandas as pd

# def generate_occupancy_dataset(df_real, config):
#     min_box = df_real.min().values
#     max_box = df_real.max().values
    
#     margin = (max_box - min_box) * config["occupancy"]["box_margin"]
#     min_box -= margin
#     max_box += margin
    
#     n_real = len(df_real)
#     n_noise = int(n_real * config["occupancy"]["noise_ratio"])
    
#     noise_data = np.random.uniform(low=min_box, high=max_box, size=(n_noise, df_real.shape[1]))
#     df_noise = pd.DataFrame(noise_data, columns=df_real.columns)
    
#     df_real = df_real.assign(y=1.0)
#     df_noise = df_noise.assign(y=0.0)
    
#     df_final = pd.concat([df_real, df_noise], ignore_index=True).astype(np.float32)
#     return df_final.sample(frac=1).reset_index(drop=True)

def generate_occupancy_dataset(df_real, box_margin, noise_ratio):
    min_box = df_real.min().values
    max_box = df_real.max().values
    
    margin = (max_box - min_box) * box_margin
    min_box -= margin
    max_box += margin
    
    n_real = len(df_real)
    n_noise = int(n_real * noise_ratio)
    
    noise_data = np.random.uniform(low=min_box, high=max_box, size=(n_noise, df_real.shape[1]))
    df_noise = pd.DataFrame(noise_data, columns=df_real.columns)
    
    df_real = df_real.assign(y=1.0)
    df_noise = df_noise.assign(y=0.0)
    
    df_final = pd.concat([df_real, df_noise], ignore_index=True).astype(np.float32)
    return df_final.sample(frac=1).reset_index(drop=True)

def generate_occupancy_dataset_mask_on_shape(df_real, config):
    min_box = df_real.min().values
    max_box = df_real.max().values
    
    margin = (max_box - min_box) * config["occupancy"]["box_margin"]
    min_box -= margin
    max_box += margin
    
    n_real = len(df_real)
    n_noise = int(n_real * config["occupancy"]["noise_ratio"])
    
    noise_data = np.random.uniform(low=min_box, high=max_box, size=(n_noise, df_real.shape[1]))
    df_noise = pd.DataFrame(noise_data, columns=df_real.columns)
    
    df_real = df_real.assign(y=1.0)
    df_noise = df_noise.assign(y=0.0)
    
    df_final = pd.concat([df_real, df_noise], ignore_index=True).astype(np.float32)
    return df_final.sample(frac=1).reset_index(drop=True)
