import numpy as np

def compute_pressure_field(cells, rho=1e-6, U_inf_magnitude=300.0):
    """
    Computes static pressure in each cell based on local velocity magnitude.
    
    Parameters:
        cells (list): List of cell dictionaries, each with 'U' vector.
        rho (float): Fluid density in kg/mm³. Default is water.
        U_inf_magnitude (float): Freestream velocity magnitude in mm/s.
    """
    for cell in cells:
        U_local = np.linalg.norm(cell["U"])
        P_cell = 0.5 * rho * (U_inf_magnitude**2 - U_local**2)
        cell["P"] = P_cell