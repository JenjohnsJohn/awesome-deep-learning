def loss(batches):
    total = count = 0
    for mean, size in batches:
        if size <= 0:
            return None
        total += mean * size
        count += size
    return total / count if count else None


if __name__ == "__main__":
    assert loss([(0,9),(1,1)]) == 0.1
    assert loss([(2,4)]) == 2
    assert loss([]) is None
    print("All examples passed")
