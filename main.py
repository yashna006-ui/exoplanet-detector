# ============================================
# MAIN PIPELINE
# Run this file to execute everything
# ============================================

import numpy as np
import os

from src.data_loader import load_single_star, load_kaggle_data
from src.preprocessor import preprocess_lightcurve, prepare_training_data
from src.bls_finder import run_bls, fold_lightcurve
from src.model import train_model, get_confidence, save_model
from src.parameters import estimate_all_parameters
from src.visualizer import plot_all

def run_pipeline(star_name="Kepler-22"):
    """
    Complete pipeline for one star
    """
    print("\n" + "="*50)
    print(f"  EXOPLANET DETECTION PIPELINE")
    print(f"  Star: {star_name}")
    print("="*50 + "\n")
    
    # ─────────────────────────────
    # STEP 1: LOAD DATA
    # ─────────────────────────────
    print("STEP 1: Loading data...")
    time, flux_raw = load_single_star(star_name)
    
    if time is None:
        print("Failed to load data!")
        return
    
    # ─────────────────────────────
    # STEP 2: PREPROCESS
    # ─────────────────────────────
    print("\nSTEP 2: Preprocessing...")
    time_clean, flux_clean = preprocess_lightcurve(
                               time.copy(), 
                               flux_raw.copy()
                             )
    
    # ─────────────────────────────
    # STEP 3: FIND PERIOD (BLS)
    # ─────────────────────────────
    print("\nSTEP 3: Running BLS...")
    bls_results = run_bls(time_clean, flux_clean)
    
    # Fold the light curve
    phase, flux_folded = fold_lightcurve(
                           time_clean,
                           flux_clean,
                           bls_results['period'],
                           bls_results['transit_time']
                         )
    
    # ─────────────────────────────
    # STEP 4: AI MODEL
    # ─────────────────────────────
    print("\nSTEP 4: Running AI model...")
    
    # Load and train on Kaggle data
    df = load_kaggle_data("data/cumulative.csv")
    X, y, scaler = prepare_training_data(df)
    model, history, X_test, y_test = train_model(X, y)
    save_model(model)
    
    # Get confidence for our star
    star_features = np.array([
        bls_results['period'],
        bls_results['duration_hours'],
        bls_results['depth']
    ])
    star_features_scaled = scaler.transform(
                             star_features.reshape(1, -1)
                           )
    
    confidence, uncertainty = get_confidence(
                                model,
                                star_features_scaled[0]
                              )
    
    # ─────────────────────────────
    # STEP 5: PARAMETERS
    # ─────────────────────────────
    print("\nSTEP 5: Estimating parameters...")
    parameters = estimate_all_parameters(
                   time_clean,
                   flux_clean,
                   bls_results
                 )
    
    # ─────────────────────────────
    # STEP 6: VISUALIZE
    # ─────────────────────────────
    print("\nSTEP 6: Creating visualizations...")
    plot_all(
        time_clean, flux_raw[:len(time_clean)], 
        flux_clean,
        phase, flux_folded,
        bls_results, parameters,
        confidence, uncertainty
    )
    
    # ─────────────────────────────
    # FINAL RESULTS
    # ─────────────────────────────
    print("\n" + "="*50)
    print("  FINAL RESULTS")
    print("="*50)
    
    if confidence > 50:
        print(f"\n  🪐 PLANET DETECTED!")
    else:
        print(f"\n  ❌ NO PLANET FOUND")
    
    print(f"\n  Confidence      : {confidence:.1f}% ± {uncertainty:.1f}%")
    print(f"  Orbital Period  : {parameters['orbital_period']:.4f} days")
    print(f"  Transit Depth   : {parameters['transit_depth_percent']:.4f}%")
    print(f"  Transit Duration: {parameters['transit_duration_hours']:.2f} hours")
    print(f"  Planet Radius   : {parameters['planet_radius_earth']:.2f} Earth radii")
    print("\n  All graphs saved in outputs/ folder")
    print("="*50 + "\n")
    
    return parameters, confidence


if __name__ == "__main__":
    # Run pipeline for Kepler-22 (known planet!)
    run_pipeline("Kepler-22")