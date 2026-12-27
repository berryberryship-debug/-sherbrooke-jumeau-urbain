import numpy as np

def simulate_ehd_gas():
    nx = 50
    # Gradient de champ électrique le long du couloir urbain
    E_field = np.linspace(100, 5000, nx)
    # Variation spatiale de la permittivité diélectrique (transition asphalte/végétation)
    permittivity_gradient = np.gradient(np.array([1.0 if x < 25 else 3.0 for x in range(nx)]))
    rho_charge = 1200.0 # Densité de charge d'espace ionique
    
    # Calcul de la force électrostatique volumique (Coulomb + Diélectrique)
    f_e = rho_charge * E_field - 0.5 * (E_field**2) * permittivity_gradient
    print("Simulation EHD exécutée avec succès. Force électrostatique moyenne:", np.mean(f_e))

if __name__ == "__main__":
    simulate_ehd_gas()
