def feature2sequence(x):
    x = x.flatten(2)
    x = x.transpose(1, 2)
    return x