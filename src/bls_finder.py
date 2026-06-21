# ============================================
# BLS FINDER
# This file finds the orbital period
# using Box Least Squares algorithm
# ============================================

import numpy as np
from astropy.timeseries import BoxLeastSquares
import astropy.units as u


def run_bls(time, flux, 
            min_period=0.5, 
            max_period=500):
    """
    Run BLS algorithm to find orbital period
    
    min_period = minimum period to search (days)
    max_period = maximum period to search (days)
    
    Returns: dictionary with all transit parameters
    """
    print("\n=== RUNNING BLS ALGORITHM ===")
    
    # Create BLS object
    bls = BoxLeastSquares(
            time * u.day,
            flux
          )
    
    # Define periods to search
    periods = np.linspace(min_period, max_period, 5000)
    
    # Run the search
    print("Searching for best period...")
    periodogram = bls.power(
                    periods,
                    [0.05, 0.1, 0.2]  # transit durations to try
                  )
    
    # Find the best period
    best_idx = np.argmax(periodogram.power)
    best_period = periodogram.period[best_idx].value
    best_power = periodogram.power[best_idx]
    
    print(f"Best period found: {best_period:.4f} days")
    
    # Get detailed stats for best period
    best_duration = periodogram.duration[best_idx]
    best_transit_time = periodogram.transit_time[best_idx]
    
    stats = bls.compute_stats(
                best_period * u.day,
                best_duration,
                best_transit_time
            )
    
    # Extract parameters
    transit_depth = abs(stats['depth'][0])
    transit_duration = best_duration.value * 24  # convert to hours
    
    results = {
        'period': best_period,
        'depth': transit_depth,
        'duration_hours': transit_duration,
        'power': best_power,
        'transit_time': best_transit_time.value,
        'periodogram': periodogram,
        'periods_searched': periods
    }
    
    print(f"Orbital Period  : {best_period:.4f} days")
    print(f"Transit Depth   : {transit_depth*100:.4f}%")
    print(f"Transit Duration: {transit_duration:.2f} hours")
    print(f"BLS Power       : {best_power:.4f}")
    print("=== BLS COMPLETE ===\n")
    
    return results


def fold_lightcurve(time, flux, period, transit_time):
    """
    Fold the light curve by the orbital period
    This stacks all transits on top of each other
    """
    print("Folding light curve...")
    
    # Calculate phase for each data point
    phase = ((time - transit_time) % period) / period
    
    # Center the transit at phase 0
    phase[phase > 0.5] -= 1.0
    
    # Sort by phase
    sort_idx = np.argsort(phase)
    phase_sorted = phase[sort_idx]
    flux_sorted = flux[sort_idx]
    
    return phase_sorted, flux_sorted


def is_likely_planet(bls_results, threshold=0.1):
    """
    Simple check if BLS result looks like a planet
    Based on BLS power score
    """
    power = bls_results['power']
    
    if power > threshold:
        print(f"BLS suggests: LIKELY PLANET (power={power:.3f})")
        return True
    else:
        print(f"BLS suggests: UNLIKELY PLANET (power={power:.3f})")
        return False