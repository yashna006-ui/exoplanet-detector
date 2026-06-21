# ============================================
# VISUALIZER
# Creates all graphs and charts
# ============================================

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os

os.makedirs('outputs', exist_ok=True)


def plot_raw_vs_clean(time, flux_raw, flux_clean):
    """
    Graph 1: Compare raw noisy data vs cleaned data
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, 
                                    figsize=(14, 8))
    
    # Raw data
    ax1.plot(time, flux_raw, 
             color='gray', 
             alpha=0.7, 
             linewidth=0.5)
    ax1.set_title('Raw Light Curve (Noisy)', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Brightness (Flux)')
    ax1.grid(True, alpha=0.3)
    
    # Cleaned data
    ax2.plot(time, flux_clean,
             color='blue',
             alpha=0.8,
             linewidth=0.5)
    ax2.set_title('Cleaned Light Curve', 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Normalized Flux')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/1_raw_vs_clean.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    print("Graph 1 saved!")


def plot_full_lightcurve(time, flux, parameters):
    """
    Graph 2: Full light curve with transits marked
    """
    fig, ax = plt.subplots(figsize=(16, 5))
    
    ax.plot(time, flux, 
            color='navy', 
            alpha=0.6, 
            linewidth=0.4)
    
    # Mark transit times
    period = parameters['orbital_period']
    first_transit = time[np.argmin(flux)]
    
    transit_times = np.arange(
        first_transit, 
        time[-1], 
        period
    )
    
    for t in transit_times:
        ax.axvline(x=t, 
                   color='red', 
                   alpha=0.3, 
                   linestyle='--',
                   linewidth=1)
    
    ax.set_title(
        f'Full Light Curve | Period = {period:.2f} days',
        fontsize=14, fontweight='bold'
    )
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Normalized Flux')
    ax.grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], color='navy', label='Stellar Flux'),
        Line2D([0], [0], color='red', 
               linestyle='--', label='Transit Times')
    ]
    ax.legend(handles=legend)
    
    plt.tight_layout()
    plt.savefig('outputs/2_full_lightcurve.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("Graph 2 saved!")


def plot_folded_transit(phase, flux_folded, parameters):
    """
    Graph 3: Folded light curve (all transits stacked)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(phase, flux_folded,
            'o', 
            color='steelblue',
            markersize=1,
            alpha=0.5)
    
    # Add smoothed line
    from scipy.signal import savgol_filter
    if len(flux_folded) > 51:
        smooth = savgol_filter(flux_folded, 51, 3)
        ax.plot(phase, smooth, 
                color='red', 
                linewidth=2,
                label='Smoothed Transit')
    
    ax.set_title(
        f'Folded Light Curve\n'
        f'Period={parameters["orbital_period"]:.2f} days | '
        f'Depth={parameters["transit_depth_percent"]:.4f}% | '
        f'Duration={parameters["transit_duration_hours"]:.2f} hrs',
        fontsize=12, fontweight='bold'
    )
    ax.set_xlabel('Phase')
    ax.set_ylabel('Normalized Flux')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Mark transit duration
    ax.axhline(
        y=1 - parameters['transit_depth'],
        color='green',
        linestyle=':',
        label='Transit Depth'
    )
    
    plt.tight_layout()
    plt.savefig('outputs/3_folded_transit.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("Graph 3 saved!")


def plot_bls_periodogram(bls_results):
    """
    Graph 4: BLS periodogram showing best period
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    periodogram = bls_results['periodogram']
    best_period = bls_results['period']
    
    ax.plot(periodogram.period, 
            periodogram.power,
            color='purple',
            linewidth=0.8)
    
    # Mark best period
    ax.axvline(x=best_period,
               color='red',
               linestyle='--',
               linewidth=2,
               label=f'Best Period = {best_period:.2f} days')
    
    ax.set_title('BLS Periodogram — Period Search Result',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Period (days)')
    ax.set_ylabel('BLS Power')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig('outputs/4_bls_periodogram.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("Graph 4 saved!")


def plot_results_summary(parameters, confidence, uncertainty):
    """
    Graph 5: Final results summary dashboard
    """
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, figure=fig)
    
    # Confidence meter
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.barh(['Confidence'], [confidence],
             color='green' if confidence > 70 else 'orange',
             height=0.5)
    ax1.barh(['Confidence'], [100 - confidence],
             left=[confidence],
             color='lightgray', height=0.5)
    ax1.set_xlim(0, 100)
    ax1.set_title('AI Confidence', fontweight='bold')
    ax1.text(confidence/2, 0, f'{confidence:.1f}%',
             ha='center', va='center',
             color='white', fontweight='bold', fontsize=14)
    
    # Parameters display
    ax2 = fig.add_subplot(gs[0, 1:])
    ax2.axis('off')
    
    params_text = f"""
    DETECTION RESULTS
    ══════════════════════════════
    
    🪐 PLANET DETECTED
    
    Orbital Period  : {parameters['orbital_period']:.4f} ± {parameters['period_uncertainty']:.4f} days
    Transit Depth   : {parameters['transit_depth_percent']:.4f} ± {parameters['depth_uncertainty']*100:.4f} %
    Transit Duration: {parameters['transit_duration_hours']:.2f} ± {parameters['duration_uncertainty']:.2f} hours
    Planet Radius   : {parameters['planet_radius_earth']:.2f} Earth radii
    
    AI Confidence   : {confidence:.1f}% ± {uncertainty:.1f}%
    BLS Power       : {parameters['bls_power']:.4f}
    """
    
    ax2.text(0.1, 0.5, params_text,
             transform=ax2.transAxes,
             fontsize=12,
             verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round',
                      facecolor='lightblue',
                      alpha=0.5))
    
    plt.suptitle('EXOPLANET DETECTION RESULTS',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/5_results_summary.png',
                dpi=300, bbox_inches='tight')
    plt.show()
    print("Graph 5 saved!")


def plot_all(time, flux_raw, flux_clean, 
             phase, flux_folded,
             bls_results, parameters,
             confidence, uncertainty):
    """
    Generate all graphs at once
    """
    print("\n=== GENERATING VISUALIZATIONS ===")
    plot_raw_vs_clean(time, flux_raw, flux_clean)
    plot_full_lightcurve(time, flux_clean, parameters)
    plot_folded_transit(phase, flux_folded, parameters)
    plot_bls_periodogram(bls_results)
    plot_results_summary(parameters, confidence, uncertainty)
    print("=== ALL GRAPHS SAVED IN outputs/ FOLDER ===\n")