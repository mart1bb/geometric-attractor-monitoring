#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler


from src.phase_space import (
    do_phase_space,
    split_dataset_by_months
)

from src.metrics import (
    calculate_monotonicity, 
    calculate_robustness, 
    calculate_trendability,
    extract_trend
)

from src.dataset import generate_occupancy_dataset

from src.models import (
    SparseVoxelMethod, 
    GMMMethod,
    DeepAutoencoder,
    DeepVAE, 
    CNNAutoencoder,
    LSTMAE,
    PredictiveLSTM,
    TransformerTimeSeries,
    WindowDataset,
    PredictiveDataset,
    MLP
)

#%%

def smooth_signal(scores, w):
    return pd.Series(scores).rolling(window=w).mean().values

def save_results(dir, method, hi, uai, axis, train_month, w, dim, tau, config, metrics, duration):
    method_dir = os.path.join(dir, method)
    os.makedirs(method_dir, exist_ok=True)
    metadata_dir = os.path.join(dir, method, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)
    hi_dir = os.path.join(dir, method, "hi")
    os.makedirs(hi_dir, exist_ok=True)

    output_data = {
        "metadata": {
            "uai": uai,
            "axis": axis,
            "config": config
        },
        "metrics": metrics,
        "duration": duration
    }
    
    with open(os.path.join(dir, method, "metadata", uai + "_Axis" + str(axis) + "_train" + str(train_month) + "_dim" + str(dim) + "_tau" + str(tau) + ".json") , 'w') as f:
        json.dump(output_data, f, indent=4)

    df = pd.DataFrame(hi)
    df.to_parquet(os.path.join(dir, method, "hi", uai + "_Axis" + str(axis) + "_train" + str(train_month) + "_dim" + str(dim) + "_tau" + str(tau) + ".pq"))

def save_fig(dir, method, df_test, hi, uai, axis, train_month, dim, tau):
    method_dir = os.path.join(dir, method)
    os.makedirs(method_dir, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(16,9))
    ax2 = ax1.twinx()
    ax1.scatter(df_test.index[::10], df_test["x1"][::10], s=1, c="blue")
    ax2.scatter(df_test.index, hi, s=1, c="red")
    fig.savefig(os.path.join(dir, method, uai + "_Axis" + str(axis) + "_train" + str(train_month) + "_dim" + str(dim) + "_tau" + str(tau)))
    plt.close()

def calculate_metrics(hi, has_broke):
    if has_broke:
        hi = np.array(hi)
        nona = hi[~np.isnan(hi)]
        n = len(nona)
        # nona_trend = smooth_signal(nona,n//50)
        nona_trend = extract_trend(nona)
        nona_trend_clean = nona_trend[~np.isnan(nona_trend)]
        mon = calculate_monotonicity(nona)
        trend = calculate_trendability(nona)
        rob = calculate_robustness(nona, nona_trend_clean) # [(n//50)-1:]
        return {"mon":mon, "trend":trend, "rob":rob}
    else: return {"mon":0, "trend":0, "rob":0}

def train_gmm(df_ps_train, df_ps_test, n_components, w):
    X_train = df_ps_train[["x1","x2","x3"]].to_numpy()
    X_test = df_ps_test[["x1","x2","x3"]].to_numpy()
    model = GaussianMixture(n_components=n_components)
    model.fit(X_train)
    log_likelihood = model.score_samples(X_test)
    raw_anomaly_score = -log_likelihood
    hi = smooth_signal(raw_anomaly_score,w)
    return hi.tolist()

def train_isolation_forest(df_ps_train, df_ps_test, w):
        X_train = df_ps_train[["x1","x2","x3"]].to_numpy()
        X_test = df_ps_test[["x1","x2","x3"]].to_numpy()

        model = IsolationForest(contamination='auto', random_state=42)
        model.fit(X_train)

        decision_scores = model.decision_function(X_test)
        raw_anomaly_score = -decision_scores

        hi = smooth_signal(raw_anomaly_score,w)
        return hi.tolist()

def train_ocsvm(df_ps_train, df_ps_test, w):
    X_train = df_ps_train[["x1","x2","x3"]].to_numpy()
    X_test = df_ps_test[["x1","x2","x3"]].to_numpy()

    model = OneClassSVM(kernel='rbf', gamma='scale', nu=0.01)
    model.fit(X_train)

    decision_scores = model.decision_function(X_test)
    raw_anomaly_score = -decision_scores
    hi = smooth_signal(raw_anomaly_score,w)
    return hi.tolist()

def train_centroid(df_ps_train, df_ps_test, w):
    X_train = df_ps_train[["x1","x2","x3"]].to_numpy()
    X_test = df_ps_test[["x1","x2","x3"]].to_numpy()
    healthy_centroid = np.mean(X_train, axis=0)

    differences = X_test - healthy_centroid
    raw_anomaly_score = np.linalg.norm(differences, axis=1)
    hi = smooth_signal(raw_anomaly_score,w)
    return hi.tolist()

def train_voxel(df_ps_train, df_ps_test, bins, w):
    X_train = df_ps_train.iloc[:, :3].to_numpy()
    X_test = df_ps_test.iloc[:, :3].to_numpy()
    model = SparseVoxelMethod(bins=bins)        
    model.fit(X_train)
    raw_scores = model.predict(X_test)

    kernel = np.ones(w) / w
    valid_part = np.convolve(raw_scores, kernel, mode='valid')
    
    hi = np.full(raw_scores.shape, np.nan)
    hi[w-1:] = valid_part
    
    return hi.tolist()

def train_autoencoder(df_train, df_test, window_size, epochs=10, batch_size=256, lr=1e-4, latent_dim=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dataset Preparation (Univariate Raw Signal)
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    train_ds = WindowDataset(x_train, window_size)
    test_ds = WindowDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    # Model Setup
    model = DeepAutoencoder(
        encoder_dims=[window_size, 256, 128, 64, 32], 
        latent_dim=latent_dim, 
        decoder_dims=[32, 64, 128, 256, window_size]
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Training
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            
    # Evaluation
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            recon = model(batch)
            # MSE per window
            loss = torch.mean((batch - recon)**2, dim=1)
            errors.extend(loss.cpu().numpy())
            
    # Alignment with original timestamps
    # AE output len is len(df) - window + 1. Pad beginning with NaN.
    pad_width = len(x_test) - len(errors)
    full_errors = np.pad(errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    
    return full_errors.tolist() # Déjà lissé intrinsèquement par la fenêtre, pas besoin de smooth_signal supplémentaire souvent, ou alors léger

def train_vae(df_train, df_test, window_size, epochs=10, batch_size=256, lr=1e-4, latent_dim=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    train_ds = WindowDataset(x_train, window_size)
    test_ds = WindowDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    # Config identique à la V1
    model = DeepVAE(
        encoder_dims=[window_size, 512, 256, 128, 64, 32], 
        latent_dim=latent_dim, 
        decoder_dims=[32, 64, 128, 256, 512, window_size]
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            recon_batch, mu, logvar = model(batch)
            
            # Loss = MSE + KL
            mse = torch.mean((recon_batch - batch)**2) # Mean over batch and window
            # KL sum over latent, mean over batch
            kld = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
            
            loss = mse + kld # Beta = 1.0 par défaut
            
            loss.backward()
            optimizer.step()
            
    # Evaluation
    model.eval()
    rec_errors = []
    kl_errors = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            
            # 1. Reconstruction Error (MSE par fenêtre)
            rec_loss = torch.mean((batch - recon)**2, dim=1)
            
            # 2. KL Divergence (Sum sur latent par fenêtre)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            
            rec_errors.extend(rec_loss.cpu().numpy())
            kl_errors.extend(kl_loss.cpu().numpy())
            
    # Alignement (Padding NaN au début pour matcher la taille originale)
    pad_width = len(x_test) - len(rec_errors)
    
    full_rec = np.pad(rec_errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    full_kl = np.pad(kl_errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    
    return full_rec.tolist(), full_kl.tolist()

def train_cnn_ae(df_train, df_test, window_size, epochs=10, batch_size=2048, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    train_ds = WindowDataset(x_train, window_size)
    test_ds = WindowDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = CNNAutoencoder(window_size=window_size, latent_dim=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = torch.mean((batch - recon)**2, dim=1)
            errors.extend(loss.cpu().numpy())
            
    pad_width = len(x_test) - len(errors)
    full_errors = np.pad(errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    return full_errors.tolist()

def train_lstmae(df_train, df_test, window_size, epochs=10, batch_size=256, lr=1e-3, latent_dim=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    train_ds = WindowDataset(x_train, window_size)
    test_ds = WindowDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = LSTMAE(input_dim=1, hidden_dim=64, latent_dim=latent_dim, window_size=window_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = batch.unsqueeze(-1).to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.unsqueeze(-1).to(device)
            recon = model(batch)
            loss = torch.mean((batch - recon)**2, dim=[1, 2])
            errors.extend(loss.cpu().numpy())
            
    pad_width = len(x_test) - len(errors)
    full_errors = np.pad(errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    return full_errors.tolist()

def train_lstm_pred(df_train, df_test, window_size, epochs=10, batch_size=256, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    # Utilisation du PredictiveDataset
    train_ds = PredictiveDataset(x_train, window_size)
    test_ds = PredictiveDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = PredictiveLSTM(input_dim=1, hidden_dim=64, n_layers=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        for inputs, targets in train_loader:
            # Inputs: [Batch, Window] -> [Batch, Window, 1]
            inputs = inputs.unsqueeze(-1).to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            preds = model(inputs)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            
    model.eval()
    errors = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.unsqueeze(-1).to(device)
            targets = targets.to(device)
            
            preds = model(inputs)
            # Erreur absolue ou quadratique par point
            loss = (preds - targets)**2
            errors.extend(loss.cpu().numpy())
            
    # Alignement : Le premier point prédictible est à l'index `window_size`
    pad_width = len(x_test) - len(errors)
    full_errors = np.pad(errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    return full_errors.tolist()

def train_transformer(df_train, df_test, window_size, epochs=10, batch_size=2048, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    # On utilise WindowDataset car le patching est interne au modèle
    train_ds = WindowDataset(x_train, window_size)
    test_ds = WindowDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    # Config: 5000 / 20 = 250 patchs sequence length
    patch_size = 20 
    model = TransformerTimeSeries(
        window_size=window_size, 
        patch_size=patch_size, 
        d_model=64, 
        n_heads=4, 
        num_layers=2
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            preds, targets = model(batch)
            loss = criterion(preds, targets)
            
            loss.backward()
            optimizer.step()
            
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            preds, targets = model(batch)
            
            # MSE moyen sur tous les patchs de la fenêtre
            loss = torch.mean((preds - targets)**2, dim=[1, 2])
            errors.extend(loss.cpu().numpy())
            
    pad_width = len(x_test) - len(errors)
    full_errors = np.pad(errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    return full_errors.tolist()

def train_mlp(df_train, df_test, window_size, layer_dims, epochs=10, batch_size=256, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    x_train = df_train['x1'].values
    x_test = df_test['x1'].values
    
    train_ds = WindowDataset(x_train, window_size)
    test_ds = WindowDataset(x_test, window_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = MLP(layer_dims).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = torch.mean((batch - recon)**2, dim=1)
            errors.extend(loss.cpu().numpy())
            
    pad_width = len(x_test) - len(errors)
    full_errors = np.pad(errors, (pad_width, 0), mode='constant', constant_values=np.nan)
    return full_errors.tolist()

#%%

def simulate_robot_degradation(n_steps=100000, dt=0.01):
    def get_potential_force_5wells(x, w, d1, d2):
        c = [-6.0, -3.0 + d1*w, 0.0, 3.0 + d2*w, 6.0]
        k = [25.0, 25.0, 25.0, 25.0, 25.0]
        f = 0
        for i in range(5):
            f -= k[i] * (x - c[i]) * np.exp(-(x - c[i])**2 / 0.5)
        return f

    d1 = -1
    d2 = 1
    t = np.arange(n_steps) * dt
    x = np.zeros(n_steps)
    
    base_targets = [0, -3, -6, -3, 0, 3, 6, 3]
    full_targets = np.array([base_targets[(i // 100) % 8] for i in range(n_steps)])
    
    start_deg = int(n_steps * 0.4)
    wear_curve = np.concatenate([np.zeros(start_deg), np.linspace(0, 1, n_steps - start_deg)])
    
    dynamic_targets = full_targets.astype(float)
    mask_neg3 = dynamic_targets == -3.0
    mask_pos3 = dynamic_targets == 3.0
    dynamic_targets[mask_neg3] += d1 * wear_curve[mask_neg3]
    dynamic_targets[mask_pos3] += d2 * wear_curve[mask_pos3]

    for i in range(1, n_steps):
        w = wear_curve[i]
        f_phys = get_potential_force_5wells(x[i-1], w, d1, d2)
        f_control = 5.0 * (dynamic_targets[i] - x[i-1])
        x[i] = x[i-1] + (f_phys + f_control)*dt + np.random.normal() * np.sqrt(dt) * 1.5
        
    return t, x, wear_curve, start_deg, dynamic_targets

t_sim, x_raw, wear_curve, start_degradation, full_targets = simulate_robot_degradation(n_steps=1000000)

scaler = StandardScaler()
x_normalized = scaler.fit_transform(x_raw.reshape(-1, 1)).flatten()

start_date = pd.Timestamp('2023-01-01')
train_end_date = start_date + pd.DateOffset(months=3)
freq = (train_end_date - start_date) / start_degradation

dates = pd.date_range(start=start_date, periods=1000000, freq=freq)
df_sim = pd.DataFrame({'x1': x_normalized}, index=dates)
print(dates[start_degradation])

plt.figure(figsize=(15, 5))
plt.plot(df_sim.index, df_sim['x1'], alpha=0.7)
plt.axvline(x=dates[start_degradation], color='red', linestyle='--')
plt.show()

ROBOTS_METADATA = {
    "SIMULATION": {
        "breakdown": True,
        "date_breakdown": dates[start_degradation],
        "axis": [1],
        "freq": "high"
    }
}

train_month = 3
w_input = 3
w_smooth = 5000

w_lstm = 3
dim = 3
tau = 58
eval_step = 5
latent_dim = 2

# Negative sampling
box_margin = 0.2
noise_ratio = 1

# Voxel
bins = 100

# GMM
n_components = 15

batch_size = 2048

DATA_DIR = "./results_langevin/data"
VIZ_DIR = "./results_langevin/plots"

#%%

for uai, metadata in ROBOTS_METADATA.items():
    print(uai)
    for axis in metadata["axis"]:
        print("    ",axis)

        if metadata["freq"] == "high":
            eval_step = 5
        else:
            eval_step = 1

        df = df_sim.copy()

        df_train, df_test = split_dataset_by_months(df, train_month)
        if metadata["freq"] == "high":
            df_test = df_test[::eval_step]

        df_ps = do_phase_space(df, dim, tau)
        df_ps_train, df_ps_test = split_dataset_by_months(df_ps, train_month)
        
        if metadata["freq"] == "high":
            df_ps_test = df_ps_test[::eval_step]

        ## MEAN
        print("        ", "mean")
        t0 = time.time()
        mean_hi = smooth_signal(df_test["x1"],w_smooth).tolist()
        duration = time.time() - t0
        save_results(DATA_DIR, "mean", mean_hi, uai, axis, train_month, w_input, dim, tau, "w: 5000", calculate_metrics(mean_hi, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "mean", df_test, mean_hi, uai, axis, train_month, dim, tau)

        ## GMM
        print("        ", "gmm")
        t0 = time.time()
        gmm_hi = train_gmm(df_ps_train, df_ps_test, n_components, w_smooth)
        duration = time.time() - t0
        save_results(DATA_DIR, "gmm", gmm_hi, uai, axis, train_month, w_input, dim, tau, "n: 10", calculate_metrics(gmm_hi, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "gmm", df_ps_test, gmm_hi, uai, axis, train_month, dim, tau)

        ## Isolation Forest
        print("        ", "isolation_forest")
        t0 = time.time()
        isolation_forest_hi = train_isolation_forest(df_ps_train, df_ps_test, w_smooth)
        duration = time.time() - t0
        save_results(DATA_DIR, "isolation_forest", isolation_forest_hi, uai, axis, train_month, w_input, dim, tau, "contamination: auto, , random_state=42", calculate_metrics(isolation_forest_hi, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "isolation_forest", df_ps_test, isolation_forest_hi, uai, axis, train_month, dim, tau)

        ## One Class SVM
        print("        ", "ocsvm")
        t0 = time.time()
        ocsvm_hi = train_ocsvm(df_ps_train, df_ps_test, w_smooth)
        duration = time.time() - t0
        save_results(DATA_DIR, "ocsvm", ocsvm_hi, uai, axis, train_month, w_input, dim, tau, "kernel='rbf', gamma='scale', nu=0.01", calculate_metrics(ocsvm_hi, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "ocsvm", df_ps_test, ocsvm_hi, uai, axis, train_month, dim, tau)

        ## Centroid
        print("        ", "centroid")
        t0 = time.time()
        centroid_hi = train_centroid(df_ps_train, df_ps_test, w_smooth)
        duration = time.time() - t0
        save_results(DATA_DIR, "centroid", centroid_hi, uai, axis, train_month, w_input, dim, tau, "", calculate_metrics(centroid_hi, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "centroid", df_ps_test, centroid_hi, uai, axis, train_month, dim, tau)

        ## Voxel
        print("        ", "voxel")
        t0 = time.time()
        voxel_hi = train_voxel(df_ps_train, df_ps_test, bins, w_smooth)
        duration = time.time() - t0
        save_results(DATA_DIR, "voxel", voxel_hi, uai, axis, train_month, w_input, dim, tau, "", calculate_metrics(voxel_hi, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "voxel", df_ps_test, voxel_hi, uai, axis, train_month, dim, tau)

        ## AUTOENCODER (New)
        print("        ", "autoencoder")
        t0 = time.time()
        ae_hi = train_autoencoder(df_train, df_test, window_size=w_input, epochs=10, batch_size=batch_size, latent_dim=latent_dim) 
        duration = time.time() - t0
        ae_hi_smooth = smooth_signal(ae_hi, w_smooth) 
        save_results(DATA_DIR, "autoencoder", ae_hi_smooth, uai, axis, train_month, w_input, dim, tau, "DeepAE, ws=3", calculate_metrics(ae_hi_smooth, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "autoencoder", df_test, ae_hi_smooth, uai, axis, train_month, dim, tau)

        ## VAE (New)
        print("        ", "vae")
        t0 = time.time()
        vae_rec, vae_kl = train_vae(df_train, df_test, window_size=w_input, epochs=10, batch_size=batch_size, latent_dim=latent_dim)
        duration = time.time() - t0
        vae_rec_smooth = smooth_signal(vae_rec, w_smooth)
        save_results(DATA_DIR, "vae_rec", vae_rec_smooth, uai, axis, train_month, w_input, dim, tau, "DeepVAE Rec", calculate_metrics(vae_rec_smooth, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "vae_rec", df_test, vae_rec_smooth, uai, axis, train_month, dim, tau)
        vae_kl_smooth = smooth_signal(vae_kl, w_smooth)
        save_results(DATA_DIR, "vae_kl", vae_kl_smooth, uai, axis, train_month, w_input, dim, tau, "DeepVAE KL", calculate_metrics(vae_kl_smooth, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "vae_kl", df_test, vae_kl_smooth, uai, axis, train_month, dim, tau)

        # LSTM-AE
        print("        ", "lstm_ae")
        t0 = time.time()
        lstm_ae_hi = train_lstmae(df_train, df_test, window_size=w_lstm, epochs=10, batch_size=batch_size, latent_dim=latent_dim)
        duration = time.time() - t0
        lstm_ae_smooth = smooth_signal(lstm_ae_hi, w_smooth)
        save_results(DATA_DIR, "lstm_ae", lstm_ae_smooth, uai, axis, train_month, w_lstm, dim, tau, "LSTM-AE w=200", calculate_metrics(lstm_ae_smooth, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "lstm_ae", df_test, lstm_ae_smooth, uai, axis, train_month, dim, tau)

        # LSTM Predictive
        print("        ", "lstm_pred")
        t0 = time.time()
        lstm_pred_hi = train_lstm_pred(df_train, df_test, window_size=w_lstm, epochs=10, batch_size=batch_size)
        duration = time.time() - t0        
        lstm_pred_smooth = smooth_signal(lstm_pred_hi, w_smooth)
        save_results(DATA_DIR, "lstm_pred", lstm_pred_smooth, uai, axis, train_month, w_lstm, dim, tau, "LSTM Pred w=3", calculate_metrics(lstm_pred_smooth, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "lstm_pred", df_test, lstm_pred_smooth, uai, axis, train_month, dim, tau)

        print("        ", "mlp")
        t0 = time.time()
        layer_dims = [w_input, 256, 256, 256, w_input]
        mlp_hi = train_mlp(df_train, df_test, window_size=w_input, layer_dims=layer_dims, epochs=10, batch_size=batch_size)
        duration = time.time() - t0
        mlp_smooth = smooth_signal(mlp_hi, w_smooth)
        config_str = "MLP layers: " + str(layer_dims)
        save_results(DATA_DIR, "mlp", mlp_smooth, uai, axis, train_month, w_input, dim, tau, config_str, calculate_metrics(mlp_smooth, metadata["breakdown"]), duration)
        save_fig(VIZ_DIR, "mlp", df_test, mlp_smooth, uai, axis, train_month, dim, tau)




# %%
