"""
Accident Risk Prediction - Kaggle Playground Series S5E10
Complete training and prediction pipeline
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


# ==================== DATA PREPROCESSING ====================

def encoding(df):
    """Encode categorical features"""
    df = df.copy()
    
    # Lighting severity mapping
    light_severity_map = {'daylight': 1, 'dim': 2, 'night': 3}
    df['lighting'] = df['lighting'].map(light_severity_map)
    
    # Weather severity mapping
    weather_severity_map = {'clear': 1, 'rainy': 2, 'foggy': 3}
    df['weather'] = df['weather'].map(weather_severity_map)
    
    # Boolean mappings
    df['holiday'] = df['holiday'].map({True: 2, False: 1})
    df['school_season'] = df['school_season'].map({True: 2, False: 1})
    df['public_road'] = df['public_road'].map({False: 2, True: 1})
    df['road_signs_present'] = df['road_signs_present'].map({False: 2, True: 1})
    
    # Time of day mapping
    time_of_day_map = {'morning': 2, 'afternoon': 1, 'evening': 3}
    df['time_of_day'] = df['time_of_day'].map(time_of_day_map)
    
    # Road type mapping
    road_type_map = {'rural': 3, 'urban': 2, 'highway': 1}
    df['road_type'] = df['road_type'].map(road_type_map)
    
    return df


# ==================== FEATURE ENGINEERING ====================

def create_light_curvature(df):
    """Create lighting × curvature interaction"""
    df = df.copy()
    df['light_curvature'] = df['lighting'] * df['curvature']
    df['light_curvature'] = np.log1p(df['light_curvature'])
    return df


def create_highspeed_badweather(df):
    """Create speed × weather interaction"""
    df = df.copy()
    df['highspeed_badweather'] = df['speed_limit'] * df['weather']
    df['highspeed_badweather'] = np.log1p(df['highspeed_badweather'])
    return df


def create_curv_acc(df):
    """Create curvature × accidents interaction"""
    df = df.copy()
    df['curv_acc'] = df['curvature'] * (df['num_reported_accidents'] + 1)
    df['curv_acc'] = np.log1p(df['curv_acc'])
    return df


def create_curv_speed(df):
    """Create curvature × speed interaction (MOST IMPORTANT)"""
    df = df.copy()
    df['curv_speed'] = df['curvature'] * df['speed_limit']
    df['curv_speed'] = np.log1p(df['curv_speed'])
    return df


def create_light_speed(df):
    """Create lighting × speed interaction"""
    df = df.copy()
    df['light_speed'] = df['lighting'] * df['speed_limit']
    df['light_speed'] = np.log1p(df['light_speed'])
    return df


def engineer_features(df):
    """Apply all feature engineering"""
    df = create_light_curvature(df)
    df = create_highspeed_badweather(df)
    df = create_curv_acc(df)
    df = create_curv_speed(df)
    df = create_light_speed(df)
    return df


# ==================== PREPROCESSING PIPELINE ====================

def preprocess_data(df, drop_id=True):
    """Complete preprocessing pipeline"""
    df = df.copy()
    
    # Drop ID
    if drop_id and 'id' in df.columns:
        df = df.drop('id', axis=1)
    
    # Encode categorical features
    df = encoding(df)
    
    # Engineer features
    df = engineer_features(df)
    
    # Remove low-importance features
    features_to_drop = [
        'num_lanes', 'holiday', 'public_road', 
        'time_of_day', 'road_type', 'road_signs_present', 'school_season'
    ]
    df = df.drop(columns=features_to_drop)
    
    return df


# ==================== MODEL TRAINING ====================

def train_lgbm(X_train, y_train, X_test=None, y_test=None):
    """Train LightGBM model"""
    
    model = lgb.LGBMRegressor(
        n_estimators=3000,
        learning_rate=0.02,
        num_leaves=40,
        max_depth=7,
        min_child_samples=10,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=3,
        reg_alpha=0.1,
        reg_lambda=0.2,
        random_state=42,
        verbose=-1
    )
    
    if X_test is not None and y_test is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )
    else:
        model.fit(X_train, y_train)
    
    return model


def cross_validate_model(X, y, n_splits=3):
    """Perform k-fold cross-validation"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    
    print(f"\nPerforming {n_splits}-fold cross-validation...")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = train_lgbm(X_train, y_train, X_val, y_val)
        pred = model.predict(X_val)
        mse = mean_squared_error(y_val, pred)
        scores.append(mse)
        
        print(f"Fold {fold}: MSE = {mse:.6f}")
    
    mean_score = np.mean(scores)
    print(f"\nMean CV MSE: {mean_score:.6f}")
    print(f"Std CV MSE: {np.std(scores):.6f}")
    
    return mean_score


# ==================== MAIN PIPELINE ====================

def main():
    """Main training and prediction pipeline"""
    
    print("="*70)
    print("ACCIDENT RISK PREDICTION - KAGGLE S5E10")
    print("="*70)
    
    # Load training data
    print("\n1. Loading training data...")
    train_df = pd.read_csv('train.csv')
    print(f"   Training shape: {train_df.shape}")
    
    # Preprocess
    print("\n2. Preprocessing and feature engineering...")
    train_df = preprocess_data(train_df, drop_id=True)
    print(f"   Processed shape: {train_df.shape}")
    print(f"   Features: {list(train_df.columns)}")
    
    # Split features and target
    y = train_df['accident_risk']
    X = train_df.drop('accident_risk', axis=1)
    
    # Cross-validation
    print("\n3. Cross-validation...")
    cv_score = cross_validate_model(X, y, n_splits=3)
    
    # Train final model
    print("\n4. Training final model on full dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = train_lgbm(X_train, y_train, X_test, y_test)
    
    # Evaluate
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    
    print(f"\n   Train MSE: {train_mse:.6f} | R²: {train_r2:.4f}")
    print(f"   Test MSE:  {test_mse:.6f} | R²: {test_r2:.4f}")
    
    # Feature importance
    print("\n5. Feature Importance:")
    importances = model.feature_importances_
    feature_names = X.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
        'importance_pct': 100 * importances / importances.sum()
    }).sort_values('importance_pct', ascending=False)
    
    print(importance_df.head(10).to_string(index=False))
    
    # Generate predictions
    print("\n6. Generating test predictions...")
    test_df = pd.read_csv('test.csv')
    test_ids = test_df['id'].copy()
    
    # Preprocess test data
    test_df = preprocess_data(test_df, drop_id=True)
    
    # Predict
    predictions = model.predict(test_df)
    
    # Create submission
    submission = pd.DataFrame({
        'id': test_ids,
        'accident_risk': predictions
    })
    submission.to_csv('submission.csv', index=False)
    
    print(f"\n   Predictions saved to: submission.csv")
    print(f"   Mean: {predictions.mean():.5f}")
    print(f"   Std:  {predictions.std():.5f}")
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print(f"CV MSE: {cv_score:.6f}")
    print(f"Test MSE: {test_mse:.6f}")
    print(f"Submission: submission.csv")
    print("="*70)


if __name__ == "__main__":
    main()