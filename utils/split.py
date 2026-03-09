'''
This file imports the pickle file and does the split
between train and test set
'''

import random
        
def split_by_class(samples, train_ratio=0.8, seed=42):

    random.seed(seed)

    all_chars = sorted({sample["tag_code"] for sample in samples})
    print("Numero totale classi:", len(all_chars))

    random.shuffle(all_chars)

    split_index = int(train_ratio * len(all_chars))
    train_chars = set(all_chars[:split_index])
    test_chars  = set(all_chars[split_index:])

    print("Classi training:", len(train_chars))
    print("Classi test:", len(test_chars))

    train_samples = [
        sample for sample in samples
        if sample["tag_code"] in train_chars
    ]

    test_samples = [
        sample for sample in samples
        if sample["tag_code"] in test_chars
    ]

    print("Sample training:", len(train_samples))
    print("Sample test:", len(test_samples))

    return train_samples, test_samples, train_chars, test_chars
    
#if __name__=="__main__":
#    samples = load_samples()
#
#    train_samples, test_samples, train_chars, test_chars = split_by_class(
#        samples,
#        train_ratio=0.8,
#        seed=42
#    )
#
#    print("\nPrime 10 classi training:")
#    for c in list(train_chars)[:10]:
#        print(c)
#
#    print("\nPrime 10 classi test:")
#    for c in list(test_chars)[:10]:
#        print(c)


    
