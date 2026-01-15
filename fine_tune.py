from data_processor import DataProcessor
from mlp import *
import numpy as np
import pandas as pd
import random
from sklearn.preprocessing import StandardScaler
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')

SEED = 20030910
random.seed(SEED); np.random.seed(SEED)

class FineTune(DataProcessor):
    def __init__(self, w_list = (12, 24, 36),
                    hidden_list = (32, 64, 128),
                    lr_list = (1e-3, 3e-4, 1e-4),
                    activations = ("linear", "sigmoid", "tanh", "relu"),
                    batch_size=512,
                    max_epochs=30):
        
        self.processor = DataProcessor
        self.w_list = w_list
        self.hidden_list = hidden_list
        self.lr_list = lr_list
        self.activations = activations
        self.batch_size=batch_size
        self.max_epochs=max_epochs
        
    def grid_search_mlp(self, sample, with_ff:bool = False):
        results = []
        best = {"val": float("inf"), "combo": None, "state": None, "history": None}
        for w in self.w_list:
            sample_with_lag, feat_cols = self.processor.make_lagged_features(sample, w, ret_col="RETX", mkt_col="vwretd",
                                                    id_col="PERMNO", date_col="date", with_ff=with_ff) # type: ignore
            
            train_df = sample_with_lag.loc[sample_with_lag["split"] == "train"]
            val_df   = sample_with_lag.loc[sample_with_lag["split"] == "val"]
            X_train, r_train, m_train = train_df[feat_cols].values, train_df["r_next"].values, train_df["mkt_next"].values
            X_val,   r_val,   m_val   = val_df[feat_cols].values,   val_df["r_next"].values,   val_df["mkt_next"].values
            
            scaler = StandardScaler()
            X_train, X_val = scaler.fit_transform(X_train), scaler.fit_transform(X_val)
            
            ds_train = NeuralBetaDataset(X_train, r_train, m_train)
            ds_val   = NeuralBetaDataset(X_val,   r_val,   m_val)
            for hidden_dim in self.hidden_list:
                for lr in self.lr_list:
                    for act in self.activations:
                        model = NeuralBetaMLP(in_dim=len(feat_cols), hidden_dim=hidden_dim, activation=act)
                        config = TrainingConfig(lr=lr, batch_size=self.batch_size, max_epochs=self.max_epochs)
                        trainer = NeuralBetaTrainer(model=model, config=config)
                        out = trainer.fit(train_ds=ds_train, val_ds=ds_val)
                        val_loss = out["best_val"]
                        results.append({
                            "w": w, "hidden": hidden_dim, "lr": lr, "activation": act, "val_loss": val_loss
                        })
                        if val_loss < best["val"]:
                            best = {"val": val_loss,
                                    "combo": {"w": w, "hidden": hidden_dim, "lr": lr, "activation": act},
                                    "state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                                    "in_dim": len(feat_cols),
                                    "history": out["history"]}
        return results, best