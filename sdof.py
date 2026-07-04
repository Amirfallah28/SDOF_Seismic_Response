'''
This madule is created to define the Single-Degree-of-Freedom(SDOF) system class.


Author: Amir Hossein Fallah Nezhad
'''

import numpy as np 
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


class SDOFSystem:
    '''
    Single-Degree-of-Freedom(SDOF) structural system
    '''

    
    def __init__(self, m, T, zeta):

        # Primary parameters
        #   Mass [kg]
        self.m = m

        #   Natural period [s]
        self.T = T

        #   Damping ratio [-]
        self.zeta = zeta 


        # Derived parameters 
        #   Natural frequency [rad/s]
        self.omega = 2 * np.pi / T 

        #   Stiffness [N.s/m]
        self.k = m * self.omega**2

        #   Damping [N.s/m]
        self.c = 2 * zeta* self.omega * m

    
    def external_force(self, t):
        '''
        External force at time t.(Free-Vibration)
        '''
        return 0.0
    

    def equations_of_motion(self, t, y):
        '''
        State-space equations:
            dy / dt = [v, a]
        '''

        u, v = y 
        
        a = (self.external_force(t) - self.c * v - self.k * u) / self.m
        
        return np.array([v, a])
    

    def solve_free_vibration(self, u0, v0, t_start, t_end, dt):
        '''
        Solve free vibration using scipy.integrate.solve_ivp

        Inputs:
        u0:
            Initial Displacement (m)

        v0:
            Initial Velocity (m/s)
        
        t_start:
            Start time of the analysis (s)
        
        t_end:
            End time of the analysis (s)

        dt:
            Sampling time step for output
        '''

        # Create time vector using linspace (more reliable than arange)
        num_points = int((t_end - t_start) / dt) + 1
        t_eval = np.linspace(t_start, t_end, num_points)
        
        # Initial state vector
        y0 = np.array([u0, v0])
        
        # Solve using adaptive Runge-Kutta (RK45)
        sol = solve_ivp(
            self.equations_of_motion,
            (t_start, t_end),
            y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        # Extract results
        t = sol.t
        u = sol.y[0]
        v = sol.y[1]
        
        # Compute acceleration history
        a = np.zeros_like(t)
        for i in range(len(t)):
            a[i] = (self.external_force(t[i]) - self.c * v[i] - self.k * u[i]) / self.m
        
        return {'t': t, 'u': u, 'v': v, 'a': a}
    


if __name__ == '__main__':
    system = SDOFSystem(m=1000.0, T=1.0, zeta=0.05)
    u0 = 0.1
    v0 = 0.0

    results = system.solve_free_vibration(u0, v0, 0.0, 5.0, 0.001)
    t, u = results['t'], results['u']

    omega_d = system.omega * np.sqrt(1 - system.zeta ** 2)


    u_exact = np.exp(-system.zeta * system.omega * t) * (
        u0 * np.cos(omega_d * t) + 
        (v0 + system.zeta * system.omega * u0) / omega_d * np.sin(omega_d * t)
    )
        
    plt.figure(figsize=(10, 5))
    plt.plot(t, u * 1000, 'b-', linewidth=2, label='Numerical (RK45)')
    plt.plot(t, u_exact * 1000, 'r--', linewidth=1.5, label='Exact')


    plt.xlabel('Time [s]')
    plt.ylabel('Displacement [mm]')
    plt.title(f'Free Vibration: T={system.T}s, ζ={int(system.zeta * 100)}%')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


    print("\n" + "="*50)
    print("SDOF ANALYSIS SUMMARY")
    print("="*50)
    print(f"Mass:                 {system.m:.0f} kg")
    print(f"Stiffness:            {system.k:.0f} N/m")
    print(f"Damping coeff.:       {system.c:.1f} N.s/m")
    print(f"Natural period:       {system.T:.3f} s")
    print(f"Damping ratio:        {system.zeta:.2f}")
    print(f"Initial displacement: {u0*1000:.1f} mm")
    print(f"Peak displacement:    {np.max(np.abs(u))*1000:.2f} mm")
    print(f"Max error vs exact:   {np.max(np.abs((u - u_exact) * 1000)):.6f} mm")
    print("="*50)









