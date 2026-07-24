mant_pe = 281.75 * 1024
mant_rqu = 416.63 * 32
mant = mant_pe + mant_rqu

olive_pe = 79.57 * 4096
olive_decoder4 = 48.51 * 128
olive_decoder8 = 73.25 * 64
olive = olive_pe + olive_decoder4 + olive_decoder8

ant_pe = 79.57 * 4096
ant_decoder = 4.9 * 128
ant = ant_pe + ant_decoder

print(f'mant: {mant/(10**6):.3f}')
print(f'olive: {olive/(10**6):.3f}')
print(f'ant: {ant/(10**6):.3f}')

ours_pe = 306.93 * 4096
ours_encoder = 16.23 * 64
ours = ours_pe + ours_encoder

import math


def quadratic(a, b, c=-ours):
    d = b**2 - 4*a*c

    if d < 0:
        print("无解")
    else:
        e = math.sqrt(d)
        x1 = (-b + e) / (2 * a)
        x2 = (-b - e) / (2 * a)
        print("x1 =", x1, "\t", "x2 =", x2)


quadratic(296.69, 2*6.42)
spark_pe = 296.69 * 4096
spark_decoder = 6.42 * 128
spark = spark_pe + spark_decoder

quadratic(492.74, 2*48.51+73.25)
olive_pe = 492.74 * 64 ** 2
olive_decoder4 = 48.51 * 128
olive_decoder8 = 73.25 * 64
olive = olive_pe + olive_decoder4 + olive_decoder8

quadratic(540.96, 416.63)
mant_pe = 540.96 * 64 ** 2
mant_rqu = 416.63 * 64
mant = mant_pe + mant_rqu

print(f'ours: {ours/(10**6):.3f}')
print(f'spark: {spark/(10**6):.3f}')
print(f'olive: {olive/(10**6):.3f}')
print(f'mant: {mant/(10**6):.3f}')