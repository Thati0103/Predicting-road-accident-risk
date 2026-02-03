# Accident Risk Prediction - Kaggle Playground Series S5E10

My solution for predicting accident risk in the latest Playground Series competition. Built a LightGBM model with custom feature engineering that focuses on interaction effects between road curvature, speed limits, and environmental conditions.

**Competition Link:** https://www.kaggle.com/competitions/playground-series-s5e10

## Overview

Basically trying to predict how risky a road section is for accidents. The dataset has stuff like road curvature, speed limits, weather conditions, lighting, and historical accident data. Pretty straightforward regression problem - lower MSE wins.

## Quick Start

Install dependencies:
```bash
pip install numpy pandas lightgbm scikit-learn
```

Run it:
```bash
python Main.py
```

You'll need `train.csv` and `test.csv` in the same directory. It'll spit out `submission.csv` when done.

## What I Did

### Encoding Strategy

Instead of one-hot encoding everything, I mapped categorical features to severity levels. Makes more sense for this problem:

- **Lighting:** daylight=1, dim=2, night=3 (worse lighting = higher risk)
- **Weather:** clear=1, rainy=2, foggy=3 (worse weather = higher risk)  
- **Road Type:** highway=1, urban=2, rural=3
- **Time of Day:** afternoon=1, morning=2, evening=3

The boolean stuff (holiday, school_season, etc.) I just mapped to 1 or 2.

### Feature Engineering

Created 5 interaction features. These ended up being super important:

1. **curv_speed** = log(curvature × speed_limit) → This was the MVP feature
2. **light_curvature** = log(lighting × curvature) → Dark + curvy = bad
3. **highspeed_badweather** = log(speed_limit × weather) → Fast + rain = bad
4. **curv_acc** = log(curvature × accidents) → History matters on curves
5. **light_speed** = log(lighting × speed_limit) → Night + speed = bad

Used log1p transform to handle skewness. The multiplication makes sense intuitively - these things compound each other's risk.

### What I Dropped

Turns out these features weren't helping (checked with feature importance):
- num_lanes
- holiday  
- public_road
- time_of_day
- road_type
- road_signs_present
- school_season

Dropping them actually improved CV score slightly.

## Model

Using LightGBM because it's fast and works really well on tabular data. Spent some time tuning hyperparameters:

```python
n_estimators = 3000          # Let it train longer
learning_rate = 0.02         # Slower learning = better generalization  
num_leaves = 40              
max_depth = 7                
min_child_samples = 10       
feature_fraction = 0.8       # Random feature selection
bagging_fraction = 0.8       # Bootstrap samples
bagging_freq = 3
reg_alpha = 0.1              # L1 regularization
reg_lambda = 0.2             # L2 regularization
```

Did 3-fold CV to check for overfitting, then trained on 80% and validated on 20% for the final model. Used early stopping (50 rounds) to avoid overtraining.

## Results

Model performs pretty well - CV scores are consistent with test scores which is good (means it's not overfitting).

Tracking both MSE (competition metric) and R² (just to see fit quality). The feature importance showed curv_speed at the top by a decent margin, which confirms that interaction was worth engineering.

## Feature Importance

Top features that actually matter:

1. **curv_speed** - The engineered curvature × speed feature (by far #1)
2. **curvature** - Base curvature still important
3. **speed_limit** - Base speed limit
4. **num_reported_accidents** - Historical data
5. **lighting** - Environmental conditions
6. **weather** - Weather severity
7. Other engineered features...

The engineered features consistently rank higher than the originals, which is exactly what you want to see.

## Files

```
Main.py              # Everything's in here
train.csv            # Training data (download from Kaggle)
test.csv             # Test data (download from Kaggle)  
submission.csv       # Generated predictions
```

## How It Works

1. Load and encode categorical features
2. Create interaction features (the curv_speed one is key)
3. Drop features that don't help
4. Run 3-fold CV to check performance
5. Train final model with early stopping
6. Generate predictions
7. Save submission file

Pretty standard ML pipeline, nothing fancy. The magic is in the feature engineering.

## Why This Works

The key insight is that risk factors multiply, not add. A sharp curve isn't that dangerous at 30mph, but it's deadly at 80mph. Same with lighting - a straight road at night is fine, but a curvy road at night is sketchy.

That's why the interaction features (curv_speed especially) work so well. Log transform keeps the values reasonable and handles the right-skewed distributions.

LightGBM is just a solid choice for tabular data. Could probably swap in XGBoost or CatBoost and get similar results, but LightGBM trains faster.

## If You Want to Modify

**Change hyperparameters:** Edit the `train_lgbm()` function. The learning rate and num_leaves are the main ones to play with.

**Add features:** Add your function to `engineer_features()`. Just make sure to return the modified dataframe.

**Keep/drop different features:** Change the `features_to_drop` list in `preprocess_data()`. I'd run feature importance analysis first though.

## What You'll See

```
======================================================================
ACCIDENT RISK PREDICTION - KAGGLE S5E10
======================================================================

1. Loading training data...
2. Preprocessing and feature engineering...
3. Cross-validation...
   Fold 1: MSE = 0.XXXXXX
   Fold 2: MSE = 0.XXXXXX  
   Fold 3: MSE = 0.XXXXXX
4. Training final model...
   Train MSE: 0.XXXXXX | R²: 0.XXXX
   Test MSE:  0.XXXXXX | R²: 0.XXXX
5. Feature Importance (top 10)
6. Generating test predictions...

COMPLETE!
```

## Ideas for Better Scores

Haven't tried these yet but they might help:

- **Ensemble:** Stack LightGBM + XGBoost + CatBoost predictions
- **More interactions:** Maybe weather × lighting, accidents × speed, etc.
- **Polynomial features:** Square or cube some of the continuous variables
- **Better tuning:** Could run Optuna for hyperparameter search
- **Target encoding:** For the categoricals instead of ordinal encoding
- **Outlier handling:** Check if there are extreme values messing things up

The ensemble would probably give the biggest boost but takes longer to train.

## Dataset Info

**Competition:** Playground Series S5E10 (regression task)  
**Metric:** Mean Squared Error (lower is better)

**Features:**
- curvature, speed_limit, num_reported_accidents (continuous)
- lighting, weather, time_of_day (ordinal/categorical)
- num_lanes, holiday, school_season, public_road, road_signs_present (various)
- road_type (categorical)

**Target:** accident_risk (continuous)

Standard Playground Series format - synthetic data based on real patterns.

## Resources

- [Competition page](https://www.kaggle.com/competitions/playground-series-s5e10)
- [LightGBM docs](https://lightgbm.readthedocs.io/)

---

Feel free to use/modify this code. It's a Playground Series comp so it's all about learning and experimenting anyway.