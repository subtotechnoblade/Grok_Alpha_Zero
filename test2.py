import numpy as np
from itertools import product

while True:
    nums = np.random.randint(0, 150, size=4)
    a, b, c, d = nums
    a_c, b_c, c_c, d_c = nums ** 3

    if (a != c and a != d) and (a_c + b_c == c_c + d_c):
        print(f"a : {a}\nb : {b}\nc : {c}\nd : {d}")
        break


def checker(abcd):
    a, b, c, d = abcd
    a_c, b_c, c_c, d_c = np.array(abcd) ** 3

    return (a != c and a != d) and (a_c + b_c == c_c + d_c)
nums = product(range(150), range(150), repeat=2)
print(list(filter(checker, nums)))
