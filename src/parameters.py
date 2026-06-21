# ============================================
# PARAMETER ESTIMATOR
# Calculates orbital period, depth, duration
# ============================================

import numpy as np


def calculate_transit_depth(flux):
    """
    Calculate how much brightness drops during transit
    Returns depth as a percentage
    """
    normal_brightness = np.median(flux)
    minimum_brightness = np.min(flux)
    
    depth = (normal_brightness - minimum_brightness) / normal_brightness
    depth_percent = depth * 100
    
    return depth, depth_percent


def calculate_transit_duration(time, flux, depth):
    """
    Calculate how long the transit lasts in hours
    """
    # Find the threshold (halfway down the dip)
    threshold = 1 - (depth / 2)
    
    # Find points below threshold
    in_transit = flux < threshold
    
    if not np.any(in_transit):
        return 0
    
    # Calculate duration
    transit_times = time[in_transit]
    
    if len(transit_times) < 2:
        return 0
    
    duration_days = transit_times[-1] - transit_times[0]
    duration_hours = duration_days * 24
    
    return duration_hours


def calculate_planet_radius(depth, star_radius=1.0):
    """
    Estimate planet size relative to star
    depth = transit depth (fraction, not percent)
    star_radius = star radius in solar radii
    Returns planet radius in Earth radii
    """
    # Planet/Star radius ratio
    radius_ratio = np.sqrt(depth)
    
    # Convert to Earth radii (Sun radius = 109 Earth radii)
    planet_radius = radius_ratio * star_radius * 109
    
    return planet_radius, radius_ratio


def estimate_all_parameters(time, flux, bls_results):
    """
    MAIN FUNCTION
    Calculate all parameters from light curve
    Returns: complete parameter dictionary
    """
    print("\n=== CALCULATING PARAMETERS ===")
    
    # Get parameters from BLS results
    period = bls_results['period']
    bls_depth = bls_results['depth']
    bls_duration = bls_results['duration_hours']
    
    # Calculate from flux directly
    depth, depth_percent = calculate_transit_depth(flux)
    duration = calculate_transit_duration(time, flux, depth)
    
    # Use BLS values if direct calculation fails
    if duration == 0:
        duration = bls_duration
    
    # Estimate planet radius
    planet_radius, radius_ratio = calculate_planet_radius(depth)
    
    # Calculate uncertainty
    depth_uncertainty = depth * 0.05   # 5% uncertainty
    period_uncertainty = period * 0.001  # 0.1% uncertainty
    duration_uncertainty = duration * 0.05  # 5% uncertainty
    
    parameters = {
        # Main parameters
        'orbital_period': period,
        'transit_depth': depth,
        'transit_depth_percent': depth_percent,
        'transit_duration_hours': duration,
        'planet_radius_earth': planet_radius,
        'radius_ratio': radius_ratio,
        
        # Uncertainties
        'period_uncertainty': period_uncertainty,
        'depth_uncertainty': depth_uncertainty,
        'duration_uncertainty': duration_uncertainty,
        
        # BLS confidence
        'bls_power': bls_results['power']
    }
    
    print(f"Orbital Period  : {period:.4f} ± {period_uncertainty:.4f} days")
    print(f"Transit Depth   : {depth_percent:.4f} ± {depth_uncertainty*100:.4f} %")
    print(f"Transit Duration: {duration:.2f} ± {duration_uncertainty:.2f} hours")
    print(f"Planet Radius   : {planet_radius:.2f} Earth radii")
    print("=== PARAMETERS COMPLETE ===\n")
    
    return parameters