import csv
import numpy as np
from numpy.fft import fft, ifft, fftfreq

def analyseur_resonance_matricielle():
    print("===========================================================================")
    print("  ANALYSEUR DE RÉSONANCE SPATIALE & MATRICE DE RETROACTION EHD/ETD")
    print("===========================================================================")

    nx = 256  # Puissance de 2 pour l'efficacité FFT
    dx = 2.0  # Résolution spatiale (m)
    x = np.linspace(0, nx * dx, nx)

    # 1. Tenseur de permittivité diélectrique et gradient hygroscopique
    rH = 0.80 - 0.30 * (1.0 / (1.0 + np.exp(-(x - 200)/30.0)))
    epsilon = 1.2 + 3.8 * rH
    grad_eps = np.gradient(epsilon, dx)

    # 2. Champ électrique local et densité de charge ionique
    E = 2000.0 + 3500.0 * (1.0 / (1.0 + np.exp(-(x - 250)/40.0)))
    rho_c = 1500.0

    # Force volumique électrostatique (Contraintes de Coulomb + Diélectrophorèse)
    f_e = rho_c * E - 0.5 * (E**2) * grad_eps

    # 3. Opérateur Matriciel de Relaxation Debye-Maxwell & Moment Spatial
    # Construction du noyau de réponse spatiale K(x, x')
    lambda_D = 4.5  # Longueur de Debye
    k = 2.0 * np.pi * fftfreq(nx, d=dx)
    
    # Matrice de transfert fréquentielle (Filtrage non-local)
    H_k = 1.0 / (1.0 + (k * lambda_D)**2)

    # Résolution spectrale des rétroactions du milieu
    spectrum_fe = fft(f_e)
    f_e_relaxed = np.real(ifft(spectrum_fe * H_k))

    # 4. Calcul des invariants topologiques et moments d'ordre supérieur
    m1_moment = np.sum(x * np.abs(f_e_relaxed)) / np.sum(np.abs(f_e_relaxed))  # Centre de masse EHD
    m2_moment = np.sqrt(np.sum(((x - m1_moment)**2) * np.abs(f_e_relaxed)) / np.sum(np.abs(f_e_relaxed))) # Variance spatiale

    # Matrice de covariance locale de l'onde de pression EHD
    signal_cov = np.outer(f_e_relaxed, f_e_relaxed)
    eigenvalues = np.linalg.eigvalsh(signal_cov)
    spectral_gap = eigenvalues[-1] - eigenvalues[-2]  # Indice de cohérence de résonance

    # Exportation des métriques matricielles
    output_csv = "/sdcard/Download/sherbrooke_ehd_matrix_results.csv"
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["position_x", "force_brute", "force_relaxee_debye", "gradient_permittivite"])
        for xi, fe_b, fe_r, ge in zip(x, f_e, f_e_relaxed, grad_eps):
            writer.writerow([xi, fe_b, fe_r, ge])

    print(f"\n[RÉTROACTION MATRICIELLE EXÉCUTÉE]")
    print(f" -> Centre d'accumulation du champ (Moment m1) : {m1_moment:.2f} m")
    print(f" -> Dispersion spatiale de la contrainte (Moment m2) : {m2_moment:.2f} m")
    print(f" -> Écart spectral de résonance (Coherence Gap) : {spectral_gap:.2e}")
    print(f" -> Données de champ matriciel exportées : {output_csv}")

if __name__ == "__main__":
    analyseur_resonance_matricielle()
