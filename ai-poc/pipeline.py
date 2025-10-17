import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop specified columns from DataFrame."""
    
    def __init__(self, columns_to_drop):
        self.columns_to_drop = columns_to_drop
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()
        return df.drop(columns=self.columns_to_drop)


class IsHolidayHandler(BaseEstimator, TransformerMixin):
    """Drop duplicate IsHoliday column and rename the remaining one."""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()
        df = df.drop(columns=['IsHoliday_y'])
        df = df.rename(columns={'IsHoliday_x': 'IsHoliday'})
        df['IsHoliday'] = df['IsHoliday'].astype(int)
        return df


class TypeEncoder(BaseEstimator, TransformerMixin):
    """One-hot encode the Type column."""
    
    def __init__(self):
        self.type_columns = None
    
    def fit(self, X, y=None):
        df = X.copy()
        df_encoded = pd.get_dummies(df, columns=['Type'], prefix='Type')
        self.type_columns = [col for col in df_encoded.columns if col.startswith('Type_')]
        return self
    
    def transform(self, X):
        df = X.copy()
        df = pd.get_dummies(df, columns=['Type'], prefix='Type')
        # Ensure all type columns exist (for consistency between train/test)
        for col in self.type_columns:
            if col not in df.columns:
                df[col] = 0
        return df


class DataSorter(BaseEstimator, TransformerMixin):
    """Sort data by Store, Dept, and Date."""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df = X.copy()
        return df.sort_values(['Store', 'Dept', 'Date']).reset_index(drop=True)


class FeatureScaler(BaseEstimator, TransformerMixin):
    """Scale all features except Store, Dept, Date, and target."""
    
    def __init__(self, target_col='Weekly_Sales'):
        self.target_col = target_col
        self.scaler = StandardScaler()
        self.feature_cols = None
    
    def fit(self, X, y=None):
        df = X.copy()
        self.feature_cols = [col for col in df.columns 
                            if col not in ['Store', 'Dept', 'Date', self.target_col]]
        self.scaler.fit(df[self.feature_cols])
        return self
    
    def transform(self, X):
        df = X.copy()
        df[self.feature_cols] = self.scaler.transform(df[self.feature_cols])
        return df


class RNNSequenceCreator(BaseEstimator, TransformerMixin):
    """Create sequences respecting Store-Dept boundaries."""
    
    def __init__(self, seq_len=10, target_col='Weekly_Sales'):
        self.seq_len = seq_len
        self.target_col = target_col
        self.feature_cols = None
    
    def fit(self, X, y=None):
        df = X.copy()
        self.feature_cols = [col for col in df.columns 
                            if col not in ['Store', 'Dept', 'Date', self.target_col]]
        return self
    
    def transform(self, X):
        """
        Returns a tuple: (X_sequences, y_targets)
        X_sequences shape: (num_sequences, seq_len, num_features)
        y_targets shape: (num_sequences,)
        """
        df = X.copy()
        
        X_list = []
        y_list = []
        
        # Group by Store and Dept
        for (store, dept), group in df.groupby(['Store', 'Dept']):
            group = group.sort_values('Date').reset_index(drop=True)
            
            # Extract feature matrix and target vector
            features = group[self.feature_cols].values
            targets = group[self.target_col].values
            
            # Create sequences with sliding window
            for i in range(len(group) - self.seq_len):
                X_seq = features[i:i+self.seq_len]
                y_target = targets[i+self.seq_len]
                
                X_list.append(X_seq)
                y_list.append(y_target)
        
        X_sequences = np.array(X_list)
        y_targets = np.array(y_list)
        
        # Return as tuple (this is a workaround since sklearn expects single output)
        return X_sequences, y_targets


class BatchCreator(BaseEstimator, TransformerMixin):
    """Create batches from sequences."""
    
    def __init__(self, batch_size=32):
        self.batch_size = batch_size
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, data):
        """
        Input: tuple (X_sequences, y_targets)
        Returns: tuple (X_batched, y_batched)
        """
        X, y = data
        
        num_sequences = len(X)
        trim_size = num_sequences - (num_sequences % self.batch_size)
        
        X_trimmed = X[:trim_size]
        y_trimmed = y[:trim_size]
        
        num_batches = trim_size // self.batch_size
        X_batched = X_trimmed.reshape(num_batches, self.batch_size, 
                                       X.shape[1], X.shape[2])
        y_batched = y_trimmed.reshape(num_batches, self.batch_size)
        
        return X_batched, y_batched


# Create the pipeline
def create_rnn_pipeline(seq_len=10, batch_size=32, target_col='Weekly_Sales'):
    """
    Create an sklearn pipeline for RNN data preparation.
    
    Parameters:
    -----------
    seq_len : int
        Length of each sequence
    batch_size : int
        Batch size for training
    target_col : str
        Target column name
    
    Returns:
    --------
    pipeline : Pipeline
        Sklearn pipeline object
    """
    
    pipeline = Pipeline([
        ('drop_markdowns', ColumnDropper(
            columns_to_drop=['MarkDown1', 'MarkDown2', 'MarkDown3', 
                           'MarkDown4', 'MarkDown5']
        )),
        ('handle_isholiday', IsHolidayHandler()),
        ('encode_type', TypeEncoder()),
        ('sort_data', DataSorter()),
        ('scale_features', FeatureScaler(target_col=target_col)),
        ('create_sequences', RNNSequenceCreator(seq_len=seq_len, target_col=target_col)),
        ('create_batches', BatchCreator(batch_size=batch_size))
    ])
    
    return pipeline


# Usage example:
"""
# Create pipeline
pipeline = create_rnn_pipeline(seq_len=10, batch_size=32)

# Fit and transform
X_batched, y_batched = pipeline.fit_transform(train_df)

print(f"X_batched shape: {X_batched.shape}")  # (num_batches, batch_size, seq_len, num_features)
print(f"y_batched shape: {y_batched.shape}")  # (num_batches, batch_size)

# If you want sequences without batching, exclude the last step:
pipeline_no_batch = Pipeline([
    ('drop_markdowns', ColumnDropper(
        columns_to_drop=['MarkDown1', 'MarkDown2', 'MarkDown3', 
                       'MarkDown4', 'MarkDown5']
    )),
    ('handle_isholiday', IsHolidayHandler()),
    ('encode_type', TypeEncoder()),
    ('sort_data', DataSorter()),
    ('scale_features', FeatureScaler(target_col='Weekly_Sales')),
    ('create_sequences', RNNSequenceCreator(seq_len=10, target_col='Weekly_Sales'))
])

X_sequences, y_targets = pipeline_no_batch.fit_transform(train_df)
print(f"X_sequences shape: {X_sequences.shape}")  # (num_sequences, seq_len, num_features)
print(f"y_targets shape: {y_targets.shape}")      # (num_sequences,)

# Access fitted components
scaler = pipeline.named_steps['scale_features'].scaler
feature_names = pipeline.named_steps['scale_features'].feature_cols
"""