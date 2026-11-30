from datasets import load_dataset
import os
import json
import pickle

import experiment

dataset = load_dataset("stanfordnlp/sst2")

my_seeds = [0] # [0, 3, 5] # add more seeds here for multiple runs of cross validation, eg. [0, 3, 5]  
num_folds = 5  # more makes each cross validation run more statistically informative, but it can get slow
my_cross_validation_sets = []

for seed in my_seeds:  
    my_cross_validation_sets.append(
        experiment.cross_validation_split(
            # we pair the texts with their labels
            pairs=list(zip(dataset["train"]["sentence"], dataset["train"]["label"])), 
            k=num_folds,
            seed=seed
        )
    )

#Save cross validation sets
os.makedirs("data", exist_ok=True)

with open("data/cross_validation_sets.pkl", "wb") as f:
    pickle.dump(my_cross_validation_sets, f)