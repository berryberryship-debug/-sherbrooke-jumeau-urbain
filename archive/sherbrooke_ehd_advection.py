import csv
import numpy as np

def executer_modele_advection():
    print("===========================================================================")
    print("  MOTEUR EHD AVEC ADVECTION : OROGRAPHIE DE SHERBROOKE")
    print("===========================================================================")

    nx = 300
    dx = 2.0  # m
    x_lin = np.linspace(0, nx * dx, nx)
    
    # Topographie (Montée vers le plateau)
    Z_sol = 15.0 * (1.0 / (1.0 + np.exp(-(x_lin - 250)/40.0)))
    
    # Propriétés diélectriques et champ électrique
    permittivity = np.where(x_lin < 300, 1.4, 3.2)
    eps_grad = np.gradient(permittivity, dx)
    E_field = 1200.0 + 2500.0 * (1.0 / (1.0 + np.exp(-(x_lin - 250)/45.0)))
    rho_charge = 1000.0
    
    # Force électrostatique volumique (Coulomb + Diélectrique)
    f_e = rho_charge * E_field - 0.5 * (E_field**2) * eps_grad

    # Résolution itérative avec advection (u du/dx) et viscosité
    u = np.ones(nx) * 2.0  # Vitesse initiale de base (m/s)
    nu = 1.5               # Viscosité cinématique de l'air
    dt = 0.01
    n_steps = 500

    for step in range(n_steps):
        # Dérivée spatiale de la vitesse (gradient d'advection)
        du_dx = np.gradient(u, dx)
        d2u_dx2 = np.gradient(du_dx, dx)
        
        # Équation de transport : dU/dt + u * du/dx = -grad(P)/rho + F_e/rho + nu * laplacien(u)
        # En régime stationnaire (ou quasi-stationnaire), on met à jour u :
        du_dt = -u * du_dx + (f_e / 1.225) * 1e-4 + nu * d2u_dx2
        u += du_dt * dt
        
        # Conditions aux limites (fixées aux extrémités)
        u[0] = 1.5
        u[-1] = u[-2]

    # Exportation des résultats
    output_csv = "/sdcard/Download/sherbrooke_ehd_advection_results.csv"
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["position_x", "altitude_z", "force_electrostatique", "vitesse_avec_advection"])
        for xi, zi, fei, ui in zip(x_lin, Z_sol, f_e, u):
            writer.writerow([xi, zi, fei, ui])

    print(f"\n[SIMULATION ADVECTION TERMINÉE]")
    print(f" -> Vitesse maximale atteinte dans le couloir : {np.max(u):.2f} m/s")
    print(f" -> Fichier exporté : {output_csv}")

if __name__ == "__main__":
    executer_modele_advection()
