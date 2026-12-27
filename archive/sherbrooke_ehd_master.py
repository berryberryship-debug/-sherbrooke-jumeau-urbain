import csv
import os
import numpy as np
from scipy.signal import correlate
from numpy.fft import fft, ifft, fftfreq

def executer_modele_integre():
    print("===========================================================================")
    print("  MAÎTRE-SYSTÈME : OROGRAPHIE DE SHERBROOKE & MOTEUR ÉLECTROHYDRODYNAMIQUE")
    print("===========================================================================")

    # 1. Paramètres spatiaux (De la cuvette vers le plateau résidentiel)
    nx = 200
    dx = 2.5  # m par pas
    x_lin = np.linspace(0, nx * dx, nx)
    
    # Altimétrie Z(X) : Montée vers le plateau
    Z_sol = 12.0 * (1.0 / (1.0 + np.exp(-(x_lin - 180)/45.0)))
    
    # 2. Gradient diélectrique et champ électrique induit par la canopée et l'asphalte
    permittivity = np.where(x_lin < 250, 1.5, 3.5) # Transition asphalte / canopée dense
    permittivity_gradient = np.gradient(permittivity, dx)
    E_field = 1500.0 + 2000.0 * (1.0 / (1.0 + np.exp(-(x_lin - 200)/50.0)))
    rho_charge = 1200.0 # Ions/cm³
    
    # Force électrostatique volumique locale (Coulomb + Diélectrique)
    f_e = rho_charge * E_field - 0.5 * (E_field**2) * permittivity_gradient

    # 3. Traitement spectral Debye-Maxwell et Solitons topologiques (Moteur EHD)
    rng = np.random.default_rng(42)
    theta, sigma = 2.0, 1.5
    a = np.exp(-theta * dx)
    q = sigma * np.sqrt((1.0 - np.exp(-2.0 * theta * dx)) / (2.0 * theta))
    
    X_bg = np.empty(nx, dtype=float)
    X_bg[0] = rng.normal(0.0, sigma / np.sqrt(2.0 * theta))
    for i in range(1, nx):
        X_bg[i] = a * X_bg[i - 1] + q * rng.standard_normal()

    # Injection d'un soliton topologique (type NLS - poche de pression stable)
    width = 15.0
    amplitude = 6.0
    x_c = 0.5 * (x_lin[0] + x_lin[-1])
    z = (x_lin - x_c) / width
    soliton_nls = amplitude / np.cosh(z)
    X_field = X_bg + soliton_nls

    # Filtrage fréquentiel Debye-Maxwell
    lambda_D = 5.0
    tau_D = 0.05
    v_phase = 15.0
    
    k = 2.0 * np.pi * fftfreq(nx, d=dx)
    omega = k * v_phase
    H_spatial = 1.0 / (1.0 + (k * lambda_D) ** 2)
    H_debye = 1.0 / np.sqrt(1.0 + (omega * tau_D) ** 2)
    H_total = H_spatial * H_debye

    spectrum = fft(X_field)
    X_filtered = np.real(ifft(spectrum * H_total))

    # Calculs métriques finaux
    centered = X_filtered - np.mean(X_filtered)
    ac = correlate(centered, centered, mode="full", method="fft")
    ac /= ac[nx - 1]
    
    energy = np.mean(np.abs(X_filtered) ** 2)
    p = np.abs(X_filtered) ** 2 / (np.sum(np.abs(X_filtered) ** 2) + 1e-15)
    p = p[p > 0]
    shannon_entropy = -np.sum(p * np.log2(p)) / np.log2(nx)

    output_csv = "/sdcard/Download/sherbrooke_ehd_master_results.csv"
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["position_x", "altitude_z", "force_electrostatique", "champ_filtré_ehd"])
        for xi, zi, fei, xfi in zip(x_lin, Z_sol, f_e, X_filtered):
            writer.writerow([xi, zi, fei, xfi])

    print(f"\n[RÉSULTAT INTÉGRÉ]")
    print(f" -> Force électrostatique moyenne sur le profil : {np.mean(f_e):.2f} N/m³")
    print(f" -> Entropie de Shannon spatiale normalisée : {shannon_entropy:.4f}")
    print(f" -> Fichier unifié exporté : {output_csv}")

if __name__ == "__main__":
    executer_modele_integre()
