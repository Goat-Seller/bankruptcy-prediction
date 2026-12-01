from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
class Winsorizer(BaseEstimator, TransformerMixin):
    """Caps extreme outliers at specified lower and upper quantiles fit on training data."""
    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.lower_bounds_ = X_df.quantile(self.lower_quantile)
        self.upper_bounds_ = X_df.quantile(self.upper_quantile)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        return X_df.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1).to_numpy()