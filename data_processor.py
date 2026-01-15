from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import random
import re
from typing import Dict
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

SEED = 20030910
random.seed(SEED); np.random.seed(SEED)

@dataclass
class DataConfig:
    date_col: str = "date"
    dtypes: Dict[str, str] = field(default_factory=lambda: {
        "PERMNO": "int64",
        "SHRCD": "Int64",
        "SICCD": "string",
        "TICKER": "string",
        "COMNAM": "string",
        "PERMCO": "Int64",
        "CUSIP": "string",
        "BIDLO": "float64",
        "ASKHI": "float64",
        "PRC": "float64",
        "VOL": "float64",
        "RET": "string",
        "BID": "float64",
        "ASK": "float64",
        "SHROUT": "float64",
        "RETX": "string",
        "vwretd": "float64",
    })

class DataProcessor:
    def __init__(self, config: DataConfig):
        self.cfg = config
    
    def run(self, with_ff:bool = False) -> pd.DataFrame:
        crsp = self._load_crsp()
        crsp = self._clean_crsp(crsp)
        if with_ff:
            ff = self._load_ff()
            ff = self._clean_ff(ff)
            crsp = self._merge_ff(crsp, ff)
        df = self._features(crsp)
        sample = self._create_sample(df)
        return sample
    
    def _load_crsp(self) -> pd.DataFrame:
        df = pd.read_csv('data/MSF_1996_2023.csv', dtype=self.cfg.dtypes, parse_dates=[self.cfg.date_col]) # type: ignore
        return df
    
    def _clean_crsp(self, df: pd.DataFrame) -> pd.DataFrame:
        date_col = self.cfg.date_col
        df[date_col] = pd.to_datetime(df[date_col])
        if "RET" in df.columns:
            df["RET"] = df["RET"].map(self._clean_numeric)
        if "RETX" in df.columns:
            df["RETX"] = df["RETX"].map(self._clean_numeric)
        if "SICCD" in df.columns:
            df["industry"] = self._classify_series(df["SICCD"])
        df["year_month"] = df[date_col].dt.to_period("M") # type: ignore
        df["year"] = df[date_col].dt.year # type: ignore
        df["month"] = df[date_col].dt.month # type: ignore
        return df
    
    def _load_ff(self)-> pd.DataFrame:
        df = pd.read_csv('data/FF_5Factor.csv')
        return df
    
    def _clean_ff(self, df:pd.DataFrame)->pd.DataFrame:
        df["Unnamed: 0"] = df["Unnamed: 0"].astype(str).str.strip()
        valid_ym = df["Unnamed: 0"].str.fullmatch(r"\d{6}")
        df = df.loc[valid_ym].copy()  
        df["date"] = pd.to_datetime(df["Unnamed: 0"], format="%Y%m").dt.to_period("M")
        df = df.drop(columns=["Unnamed: 0"])
        for col in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        df["RF"] = df["RF"] / 100.0
        df = df[["date","Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]]
        return df
    
    def _merge_ff(self, crsp: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
        ff_merge = ff.rename(columns={"date": "year_month"})
        out = crsp.merge(ff_merge[["year_month", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]], on="year_month", how="left")
        out = out.rename(columns={"RF": "rf"})
        for col in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "rf"]:
            out[col] = out[col].ffill()
        return out
    
    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "RETX" in df.columns and "rf" in df.columns:
            df["excess_stock"] = df["RETX"] - df["rf"]
        if "vwretd" in df.columns and "rf" in df.columns:
            df["excess_mkt"] = df["vwretd"] - df["rf"]
        return df
    
    def _create_sample(self, df):
        df = df.loc[(df["date"] >= "2005-01-01") & (df["date"] <= "2023-12-31")]

        df["split"] = df["year_month"].map(self._month_split)

        train_unique = (
            df
            .query("split == 'train'")
            .dropna(subset=["industry"])
            .drop_duplicates(subset=["industry", "PERMNO"])
        )

        sampled_firms = (
            train_unique
            .groupby("industry", group_keys=False)
            .apply(lambda g: g.sample(n=min(10, len(g)), random_state=SEED))
            [["industry", "PERMNO"]]
        )

        sample = df.merge(sampled_firms, on=["industry", "PERMNO"], how="inner")
        return sample
    
    @staticmethod
    def make_lagged_features(df: pd.DataFrame, w: int, ret_col: str = "RETX",
                              mkt_col: str = "vwretd",id_col: str = "PERMNO",
                              date_col: str = "date", with_ff:bool=False):

        df = df.sort_values([id_col, date_col]).copy()

        for k in range(w):
            df[f"{ret_col}_lag{k}"] = df.groupby(id_col)[ret_col].shift(k)

        feat_cols = [f"{ret_col}_lag{k}" for k in range(w)]

        if with_ff:
            ff_factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "rf"]
            for factor in ff_factors:
                for k in range(w):
                    df[f"{factor}_lag{k}"] = df.groupby(id_col)[factor].shift(k)
                    feat_cols.append(f"{factor}_lag{k}")

        df["r_next"]   = df.groupby(id_col)[ret_col].shift(-1)
        df["mkt_next"] = df.groupby(id_col)[mkt_col].shift(-1)
        keep = df[feat_cols + ["r_next", "mkt_next"]].notna().all(axis=1)
        out = df.loc[keep, [id_col, date_col, "split"] + feat_cols + ["r_next", "mkt_next"]].reset_index(drop=True)
        return out, feat_cols
    
    @staticmethod
    def _clean_numeric(x):
        if pd.isna(x):
            return np.nan
        cleaned = re.sub(r'[^0-9eE\.\-+]', '', str(x))
        try:
            return float(cleaned)
        except Exception:
            return np.nan
    
    @staticmethod
    def _classify_series(s:pd.Series)->pd.Series:
        def _classify_industry(sic):
            table = {
                    "Agriculture, Forestry and Fishing": range(1, 1000),
                    "Mining": range(1000, 1500),
                    "Construction": range(1500, 1800),
                    "Manufacturing": range(2000, 4000),
                    "Transportation and other Utilities": range(4000, 5000),
                    "Wholesale Trade": range(5000, 5200),
                    "Retail Trade": range(5200, 6000),
                    "Finance, Insurance and Real Estate": range(6000, 6800),
                    "Services": range(7000, 9000),
                    "Public Administration": range(9000, 10000),
                }
            if pd.isna(sic):
                return "Other"
            s = str(sic)
            if not s.isdigit():
                return "Other"
            v = int(s)
            for name, rng in table.items():
                if v in rng:
                    return name
            return "Other"
        return s.astype("string").map(_classify_industry)
    
    @staticmethod
    def _month_split(ym: pd.Period) -> str:
            if pd.Period("2005-01", "M") <= ym <= pd.Period("2012-12", "M"):
                return "train"
            elif pd.Period("2013-01", "M") <= ym <= pd.Period("2017-12", "M"):
                return "val"
            else:
                return "test"