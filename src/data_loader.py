# ============================================
# DATA LOADER
# This file loads the Kepler data
# ============================================

import pandas as pd
import numpy as np
import lightkurve as lk
import os

def load_kaggle_data(filepath="data/cumulative.csv"):
    """
    Load the Kepler dataset from Kaggle CSV file
    Returns: dataframe with star data and labels
    """
    print("Loading Kaggle dataset...")
    
    # Load the CSV file
    df = pd.read_csv(filepath)
    
    # Keep only important columns
    columns_needed = [
        'kepid',           # Star ID
        'koi_period',      # Orbital period
        'koi_duration',    # Transit duration
        'koi_depth',       # Transit depth
        'koi_disposition'  # Label (planet or not)
    ]
    
    df = df[columns_needed]
    
    # Remove rows with missing values
    df = df.dropna()
    
    # Convert labels to numbers
    # CONFIRMED = 1 (planet exists)
    # FALSE POSITIVE = 0 (not a planet)
    df['label'] = df['koi_disposition'].map({
        'CONFIRMED': 1,
        'FALSE POSITIVE': 0,
        'CANDIDATE': -1  # we ignore candidates
    })
    
    # Keep only confirmed and false positives
    df = df[df['label'] != -1]
    
    print(f"Total stars loaded: {len(df)}")
    print(f"Planets confirmed: {sum(df['label']==1)}")
    print(f"False positives: {sum(df['label']==0)}")
    
    return df


def load_single_star(star_name="Kepler-22", 
                     mission="Kepler"):
    """
    Load light curve of a single star
    using lightkurve library
    Returns: time array, flux array
    """
    print(f"Downloading light curve for {star_name}...")
    
    # Search for the star
    search = lk.search_lightcurve(
                star_name,
                mission=mission
             )
    
    if len(search) == 0:
        print("Star not found!")
        return None, None
    
    # Download first available light curve
    lc = search[0].download()
    
    # Extract time and flux
    time = lc.time.value
    flux = lc.flux.value
    
    print(f"Downloaded {len(time)} data points")
    print(f"Time range: {time[0]:.1f} to {time[-1]:.1f} days")
    
    return time, flux


def load_multiple_stars(star_list):
    """
    Load multiple stars at once
    Returns: dictionary of {star_name: (time, flux)}
    """
    stars_data = {}
    
    for star in star_list:
        time, flux = load_single_star(star)
        if time is not None:
            stars_data[star] = (time, flux)
    
    return stars_data