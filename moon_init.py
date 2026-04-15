from math import cos, sin, pi

theta = 110 * pi / 180
a = 384400000
v = 1023

x_M  =  a * cos(theta)
y_M  =  a * sin(theta)
vx_M = -v * sin(theta)
vy_M =  v * cos(theta)
print(f"x: {x_M:.1f}\ny: {y_M:.1f}\nvx: {vx_M:.1f}\nvy: {vy_M:.1f}")