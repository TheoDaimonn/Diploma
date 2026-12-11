from scipy.integrate import quad


time_start = 0
time_end = 2

def u(t):
    """
    Defines the function u(t) = 2t^2 + 3t + 1.
    """
    return 2 * t**2 + 3 * t + 1



def count_quality(t0, t):
    """
    Counts the quality of the environment based on criteria.
    """
    return  1/2 * quad(u(t) **2 , t0, t)[0] + 1/2 * (x1(2) + x2(2))

def obj1():
    pass
def obj2():
    pass