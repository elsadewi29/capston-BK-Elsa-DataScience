import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["product_weight_kg","account_age_months","promised_delivery_days","warehouse_processing_hours",
       "customer_rating","delivery_attempts","survey_satisfaction_score","order_amount_hike_pct",
       "support_contact_count","locker_distance_km","estimated_monthly_spend_usd","order_month","order_dayofweek"]
CAT = ["customer_city","customer_segment","order_priority","delivery_status","package_size",
       "product_category","order_value_band","payment_method","shipping_method","preferred_contact_channel"]
BAD = ["", "?", "-", "tidak diisi", "nan", "none", "999"]

def clean(df):
    """Pembersihan per baris (tidak mempelajari statistik data)."""
    d = df.copy()
    date = pd.to_datetime(d["order_date"], format="%m/%d/%Y", errors="coerce")
    d["order_month"], d["order_dayofweek"] = date.dt.month, date.dt.dayofweek
    for c in CAT:
        s = d[c].astype(str).str.strip().str.lower().replace("oct-49", "10-49")
        d[c] = s.astype(object).where(~s.isin(BAD), np.nan)
    for c in NUM:
        s = d[c].astype(str).str.strip().str.lower().str.replace(" months", "", regex=False)
        s = s.replace({"<1": "0.5", ">20": "21"})
        d[c] = pd.to_numeric(s.where(~s.isin(BAD)), errors="coerce").astype(float)
    d.loc[~d["customer_rating"].between(1, 5), "customer_rating"] = np.nan
    d.loc[~d["warehouse_processing_hours"].between(0, 720), "warehouse_processing_hours"] = np.nan
    return d[NUM + CAT]

class Cleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.fitted_ = True
        return self
    def transform(self, X):
        return clean(X)

class Clipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(X, [1, 99], axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

def make_pipeline(model):
    num = Pipeline([("clip", Clipper()), ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))])
    return Pipeline([("clean", Cleaner()),
                     ("prep", ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])),
                     ("model", model)])
