"""Reeds–Shepp analytic words adapted from PythonRobotics (MIT).
Original authors Atsushi Sakai and Videh Patel. See REEDS_SHEPP_LICENSE.
Source: https://github.com/AtsushiSakai/PythonRobotics/blob/b5988dbcbc3c1d8cdbb3f9f3f9dec75cf63defb9/PathPlanning/ReedsSheppPath/reeds_shepp_path_planning.py
The original geometric formulas are retained, with numeric steering codes
and Numba-compatible return values. The search does its own swept checks.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def mod2pi(value):
    return (value+math.pi)%(2*math.pi)-math.pi


@njit(cache=True)
def polar(x, y):
    r = math.hypot(x, y)
    theta = math.atan2(y, x)
    return r, theta


@njit(cache=True)
def left_straight_left(x, y, phi):
    u, t = polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if 0.0 <= t <= math.pi:
        v = mod2pi(phi - t)
        if 0.0 <= v <= math.pi:
            return np.array([t, u, v],dtype=np.float64), np.array([1, 0, 1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_straight_right(x, y, phi):
    u1, t1 = polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    u1 = u1 ** 2
    if u1 >= 4.0:
        u = math.sqrt(u1 - 4.0)
        theta = math.atan2(2.0, u)
        t = mod2pi(t1 + theta)
        v = mod2pi(t - phi)

        if (t >= 0.0) and (v >= 0.0):
            return np.array([t, u, v],dtype=np.float64), np.array([1, 0, -1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_x_right_x_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 <= 4.0:
        A = math.acos(0.25 * u1)
        t = mod2pi(A + theta + math.pi/2)
        u = mod2pi(math.pi - 2 * A)
        v = mod2pi(phi - t - u)
        return np.array([t, -u, v],dtype=np.float64), np.array([1, -1, 1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_x_right_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 <= 4.0:
        A = math.acos(0.25 * u1)
        t = mod2pi(A + theta + math.pi/2)
        u = mod2pi(math.pi - 2*A)
        v = mod2pi(-phi + t + u)
        return np.array([t, -u, -v],dtype=np.float64), np.array([1, -1, 1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_right_x_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if 1e-12 < u1 <= 4.0:
        u = math.acos(1 - u1**2 * 0.125)
        A = math.asin(max(-1.,min(1.,2 * math.sin(u) / u1)))
        t = mod2pi(-A + theta + math.pi/2)
        v = mod2pi(t - u - phi)
        return np.array([t, u, -v],dtype=np.float64), np.array([1, -1, 1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_right_x_left_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    # Solutions refering to (2 < u1 <= 4) are considered sub-optimal in paper
    # Solutions do not exist for u1 > 4
    if u1 <= 2:
        A = math.acos((u1 + 2) * 0.25)
        t = mod2pi(theta + A + math.pi/2)
        u = mod2pi(A)
        v = mod2pi(phi - t + 2*u)
        if ((t >= 0) and (u >= 0) and (v >= 0)):
            return np.array([t, u, -u, -v],dtype=np.float64), np.array([1, -1, 1, -1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_x_right_left_x_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)
    u2 = (20 - u1**2) / 16

    if (0 <= u2 <= 1):
        u = math.acos(u2)
        A = math.asin(max(-1.,min(1.,2 * math.sin(u) / u1)))
        t = mod2pi(theta + A + math.pi/2)
        v = mod2pi(t - phi)
        if (t >= 0) and (v >= 0):
            return np.array([t, -u, -u, v],dtype=np.float64), np.array([1, -1, 1, -1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_x_right90_straight_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        u = math.sqrt(u1**2 - 4) - 2
        A = math.atan2(2, math.sqrt(u1**2 - 4))
        t = mod2pi(theta + A + math.pi/2)
        v = mod2pi(t - phi + math.pi/2)
        if (t >= 0) and (v >= 0):
           return np.array([t, -math.pi/2, -u, -v],dtype=np.float64), np.array([1, -1, 0, 1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_straight_right90_x_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        u = math.sqrt(u1**2 - 4) - 2
        A = math.atan2(math.sqrt(u1**2 - 4), 2)
        t = mod2pi(theta - A + math.pi/2)
        v = mod2pi(t - phi - math.pi/2)
        if (t >= 0) and (v >= 0):
            return np.array([t, u, math.pi/2, -v],dtype=np.float64), np.array([1, 0, -1, 1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_x_right90_straight_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        t = mod2pi(theta + math.pi/2)
        u = u1 - 2
        v = mod2pi(phi - t - math.pi/2)
        if (t >= 0) and (v >= 0):
            return np.array([t, -math.pi/2, -u, -v],dtype=np.float64), np.array([1, -1, 0, -1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_straight_left90_x_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        t = mod2pi(theta)
        u = u1 - 2
        v = mod2pi(phi - t - math.pi/2)
        if (t >= 0) and (v >= 0):
            return np.array([t, u, math.pi/2, -v],dtype=np.float64), np.array([1, 0, 1, -1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)


@njit(cache=True)
def left_x_right90_straight_left90_x_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 4.0:
        u = math.sqrt(u1**2 - 4) - 4
        A = math.atan2(2, math.sqrt(u1**2 - 4))
        t = mod2pi(theta + A + math.pi/2)
        v = mod2pi(t - phi)
        if (t >= 0) and (v >= 0):
            return np.array([t, -math.pi/2, -u, -math.pi/2, v],dtype=np.float64), np.array([1, -1, 0, 1, -1],dtype=np.int64)

    return np.empty(0), np.empty(0,dtype=np.int64)



@njit(cache=True)
def family(index, x, y, phi):
    if index == 0:
        return left_straight_left(x,y,phi)
    if index == 1:
        return left_straight_right(x,y,phi)
    if index == 2:
        return left_x_right_x_left(x,y,phi)
    if index == 3:
        return left_x_right_left(x,y,phi)
    if index == 4:
        return left_right_x_left(x,y,phi)
    if index == 5:
        return left_right_x_left_right(x,y,phi)
    if index == 6:
        return left_x_right_left_x_right(x,y,phi)
    if index == 7:
        return left_x_right90_straight_left(x,y,phi)
    if index == 8:
        return left_straight_right90_x_left(x,y,phi)
    if index == 9:
        return left_x_right90_straight_right(x,y,phi)
    if index == 10:
        return left_straight_left90_x_right(x,y,phi)
    if index == 11:
        return left_x_right90_straight_left90_x_right(x,y,phi)
    return np.empty(0), np.empty(0,dtype=np.int64)
