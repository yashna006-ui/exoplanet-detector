# ============================================
# PREPROCESSOR
# This file cleans the noisy light curve data
# ============================================

import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d


def remove_missing_values(time, flux):
    """
    Remove NaN and infinite values
    """
    print("Removing missing values...")
    
    # Find valid data points
    mask = np.isfinite(flux) & np.isfinite(time)
    
    time_clean = time[mask]
    flux_clean = flux[mask]
    
    removed = len(time) - len(time_clean)
    print(f"Removed {removed} missing values")
    
    return time_clean, flux_clean


def remove_outliers(time, flux, sigma=5):
    """
    Remove sudden spikes (cosmic rays etc)
    sigma = how strict we are (5 = remove extreme outliers)
    """
    print("Removing outliers...")
    
    mean = np.mean(flux)
    std = np.std(flux)
    
    # Keep only values within 5 standard deviations
    mask = np.abs(flux - mean) < sigma * std
    
    time_clean = time[mask]
    flux_clean = flux[mask]
    
    removed = len(time) - len(time_clean)
    print(f"Removed {removed} outliers")
    
    return time_clean, flux_clean


def remove_stellar_noise(flux, window=51, poly=3):
    """
    Remove the star's own flickering
    using Savitzky-Golay smoothing filter
    """
    print("Removing stellar noise...")
    
    # Make sure window is odd number
    if window % 2 == 0:
        window += 1
    
    # Smooth the flux to get stellar trend
    trend = savgol_filter(flux, window, poly)
    
    # Divide to remove trend
    flux_detrended = flux / trend
    
    return flux_detrended


def normalize_flux(flux):
    """
    Normalize flux to be centered around 1.0
    """
    print("Normalizing flux...")
    
    # Normalize using median
    flux_normalized = flux / np.median(flux)
    
    return flux_normalized


def preprocess_lightcurve(time, flux):
    """
    MAIN FUNCTION
    Run all preprocessing steps in order
    Returns: cleaned time and flux arrays
    """
    print("\n=== STARTING PREPROCESSING ===")
    print(f"Input data points: {len(flux)}")
    
    # Step 1: Remove missing values
    time, flux = remove_missing_values(time, flux)
    
    # Step 2: Normalize
    flux = normalize_flux(flux)
    
    # Step 3: Remove outliers
    time, flux = remove_outliers(time, flux)
    
    # Step 4: Remove stellar noise
    flux = remove_stellar_noise(flux)
    
    # Step 5: Normalize again after detrending
    flux = normalize_flux(flux)
    
    print(f"Output data points: {len(flux)}")
    print("=== PREPROCESSING COMPLETE ===\n")
    
    return time, flux


def prepare_training_data(df, sequence_length=2001):
    """
    Prepare data for AI model training
    Returns: X (features) and y (labels)
    """
    print("Preparing training data...")
    
    X = []
    y = []
    
    features = [
        'koi_period',
        'koi_duration', 
        'koi_depth'
    ]
    
    for _, row in df.iterrows():
        # Get feature values
        feature_vector = [row[f] for f in features]
        X.append(feature_vector)
        y.append(row['label'])
    
    X = np.array(X)
    y = np.array(y)
    
    # Normalize features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    print(f"Training samples: {len(X)}")
    print(f"Planets: {sum(y==1)}")
    print(f"Non-planets: {sum(y==0)}")
    
    return X, y, scaler