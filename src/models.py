from typing import Tuple, List, Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
import math
import gc

class VoxelMethod:
    def __init__(self, bins):
        self.bins = bins
        self.grid = None
        self.edges = None

    def fit(self, X):
        self.grid, self.edges = np.histogramdd(X, bins=self.bins)
        self.grid = (self.grid > 0).astype(float)

    def predict(self, X):
        idx = []
        for i in range(X.shape[1]):
            clipped = np.clip(X[:, i], self.edges[i][0], self.edges[i][-1])
            ind = np.searchsorted(self.edges[i], clipped, side='right') - 1
            idx.append(np.clip(ind, 0, self.bins - 1))
        
        matches = self.grid[tuple(idx)]

        return 1 - matches

class SparseVoxelMethod:
    def __init__(self, bins):
        self.bins = bins
        self.vocab = set()
        self.min_val = None
        self.max_val = None
        self.bin_width = None

    def fit(self, X):
        self.min_val = np.min(X, axis=0)
        self.max_val = np.max(X, axis=0)
        self.bin_width = (self.max_val - self.min_val) / self.bins + 1e-9
        indices = np.floor((X - self.min_val) / self.bin_width).astype(int)
        self.vocab = set(map(tuple, indices))

    def predict(self, X):
        indices = np.floor((X - self.min_val) / self.bin_width).astype(int)
        matches = np.array([1.0 if tuple(idx) in self.vocab else 0.0 for idx in indices])
        return 1 - matches

class GMMMethod:
    def __init__(self, n_components):
        self.model = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
        self.max_ll = None

    def fit(self, X):
        self.model.fit(X)
        self.max_ll = self.model.score_samples(X).max()

    def predict(self, X):
        log_prob = self.model.score_samples(X)
        prob = np.exp(log_prob - self.max_ll)
        return 1 - prob
    
class WindowDataset(Dataset):
    def __init__(self, time_series, window_size, step_size=1):
        self.time_series = torch.FloatTensor(time_series)
        self.window_size = window_size
        self.step_size = step_size
        self.indices = np.arange((len(self.time_series) - self.window_size) // self.step_size + 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        start = self.indices[index] * self.step_size
        return self.time_series[start : start + self.window_size]

class DeepAutoencoder(nn.Module):
    def __init__(self, encoder_dims, latent_dim, decoder_dims):
        super(DeepAutoencoder, self).__init__()
        
        encoder_layers = []
        in_dim = encoder_dims[0]
        for h_dim in encoder_dims[1:]:
            encoder_layers.append(nn.Linear(in_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            in_dim = h_dim
        encoder_layers.append(nn.Linear(in_dim, latent_dim))
        encoder_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder_layers)
        
        decoder_layers = []
        in_dim = latent_dim
        for h_dim in decoder_dims[:-1]:
            decoder_layers.append(nn.Linear(in_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            in_dim = h_dim
        decoder_layers.append(nn.Linear(in_dim, decoder_dims[-1])) 
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
    
    def get_latent_representation(self, x):
        return self.encoder(x)
    
class DeepVAE(nn.Module):
    def __init__(self, encoder_dims, latent_dim, decoder_dims):
        super(DeepVAE, self).__init__()
        
        # Encoder
        encoder_layers = []
        in_dim = encoder_dims[0]
        for h_dim in encoder_dims[1:]:
            encoder_layers.append(nn.Linear(in_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            in_dim = h_dim
        self.encoder_body = nn.Sequential(*encoder_layers)
        
        # Latent projections
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        in_dim = latent_dim
        for h_dim in decoder_dims[:-1]:
            decoder_layers.append(nn.Linear(in_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            in_dim = h_dim
        decoder_layers.append(nn.Linear(in_dim, decoder_dims[-1]))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        h = self.encoder_body(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

class CNNAutoencoder(nn.Module):
    def __init__(self, window_size, latent_dim=10):
        super(CNNAutoencoder, self).__init__()
        self.window_size = window_size
        
        self.enc_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU()
        )
        
        self.flatten_dim = 64 * (window_size // 4)
        self.fc_enc = nn.Linear(self.flatten_dim, latent_dim)
        
        self.fc_dec = nn.Linear(latent_dim, self.flatten_dim)
        
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=7, stride=2, padding=3, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=7, stride=2, padding=3, output_padding=1)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.enc_conv(x)
        x = x.view(x.size(0), -1)
        z = self.fc_enc(x)
        
        x = self.fc_dec(z)
        x = x.view(x.size(0), 64, self.window_size // 4)
        x = self.dec_conv(x)
        return x.squeeze(1)

class LSTMAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, window_size):
        super(LSTMAE, self).__init__()
        self.window_size = window_size
        self.input_dim = input_dim
        
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.hidden_to_latent = nn.Linear(hidden_dim, latent_dim)
        
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        batch_size = x.size(0)
        _, (h_n, _) = self.encoder(x)
        h_n = h_n[-1]
        
        z = self.hidden_to_latent(h_n)
        
        h_dec = self.latent_to_hidden(z)
        h_dec = h_dec.unsqueeze(1).repeat(1, self.window_size, 1)
        
        out, _ = self.decoder(h_dec)
        return self.output_layer(out)

class PredictiveDataset(Dataset):
    def __init__(self, time_series, window_size):
        self.time_series = torch.FloatTensor(time_series)
        self.window_size = window_size
        # On s'arrête avant la fin pour avoir une cible
        self.indices = np.arange(len(self.time_series) - self.window_size)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        # Input: Fenêtre de taille w
        # Target: Le point juste après
        start = index
        end = index + self.window_size
        return self.time_series[start:end], self.time_series[end]

class PredictiveLSTM(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, n_layers=2):
        super(PredictiveLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        self.linear = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x: [Batch, Window, Feature]
        out, (h_n, c_n) = self.lstm(x)
        # On prend la dernière sortie cachée pour la prédiction
        last_out = out[:, -1, :]
        return self.linear(last_out).squeeze(-1)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class TransformerTimeSeries(nn.Module):
    def __init__(self, window_size, patch_size, d_model, n_heads, num_layers):
        super(TransformerTimeSeries, self).__init__()
        self.patch_size = patch_size
        self.num_patches = window_size // patch_size
        self.d_model = d_model
        
        self.patch_embed = nn.Linear(patch_size, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model, max_len=self.num_patches + 10)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.head = nn.Linear(d_model, patch_size)

    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, x):        
        x_patches = x.view(x.size(0), self.num_patches, self.patch_size)
        emb = self.patch_embed(x_patches)
        emb = self.pos_encoder(emb)      
        mask = self._generate_square_subsequent_mask(self.num_patches).to(x.device)
        out = self.transformer(emb, mask=mask)
        
        rec_patches = self.head(out)
        
        return rec_patches, x_patches

class MLP(nn.Module):
    def __init__(self, layer_dims):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i+1]))
            if i < len(layer_dims) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)










