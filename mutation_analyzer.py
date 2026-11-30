"""
CST8400 - Final Project: Genetic Mutation Analyzer

WHAT THIS PROGRAM DOES
    Our DNA is the instruction manual for building proteins. A "missense
    mutation" is a typo in that manual that swaps one building block of a
    protein (an amino acid) for a different one. Some of these swaps are
    harmless (Benign) and some can cause disease (Pathogenic).

    This program learns from thousands of mutations that experts have already
    classified in the NCBI ClinVar database, then predicts whether a mutation
    is likely Benign or Pathogenic.

HOW TO USE IT
    1. Download variant_summary.txt.gz from
       https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/
       and place it in the data/ folder as is (no need to unzip it).
    2. Run:  python mutation_analyzer.py
    3. Pick an option from the menu:
         1-4  Train the models using one group of clues (see PRESETS below)
         5    Train the models using every clue at once
         P    Type in your own mutation and get a prediction
         0    Quit

    Results are printed to the screen and a chart is saved as
    results_<preset name>.png next to this file.

DISCLAIMER
    This is a prototype for learning purposes. Its predictions are
    not medical advice and does not reflect real diagnosis.
"""

import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# =============================================================================
# SETTINGS
# =============================================================================
# The full ClinVar download (very large) and a smaller "cache" file that we
# create on the first run so later runs start in seconds instead of minutes.
RAW_PATH = os.path.join("data", "variant_summary.txt.gz")
CACHE_PATH = os.path.join("data", "processed_missense.csv")
SAMPLE_SIZE = None        # e.g. 20_000 for a quicker run; None uses everything
# Fixing the "random seed" means every run shuffles and splits the data the
# same way, so results can be repeated and compared fairly.
RANDOM_STATE = 42

# =============================================================================
# AMINO ACID TABLES (used to turn a protein change into numbers)
# =============================================================================
# A computer can't learn from words like "Arginine", so we describe each
# amino acid with numbers (size, how much it likes water, electric charge...).
# Comparing the old and new amino acid's numbers tells the models how big a
# change the mutation makes.

# ClinVar writes amino acids with 3-letter codes (Arg); we use 1-letter (R).
THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
    "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
    "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
    "Tyr": "Y", "Val": "V",
}
# The 20 standard amino acids, in the order used by the tables below.
AA = "ARNDCQEGHILKMFPSTWYV"

# BLOSUM62: how often one amino acid replaces another in nature.
# Think of it like a "how normal is this swap" score from evolution:
#   positive = a common, usually safe swap (similar amino acids)
#   negative = a rare swap (more likely to be harmful)
# Each row/column follows the order of AA above (row = old, column = new).
_BLOSUM_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
# Turn the grid into a lookup: BLOSUM62[("R", "H")] -> score for Arg -> His
BLOSUM62 = {(a, b): _BLOSUM_ROWS[i][j] for i, a in enumerate(AA) for j, b in enumerate(AA)}

# Physical properties of each amino acid (values follow the order of AA):
#   HYDRO    - Kyte-Doolittle hydrophobicity: how much it avoids water.
#              Water-avoiding amino acids usually sit buried inside the
#              protein, so swapping in a water-loving one can disrupt its shape.
#   VOLUME   - size in cubic angstroms: a much bigger or smaller amino acid
#              may not fit where the old one was.
#   POLARITY - Grantham polarity: how unevenly its electric charge is spread.
#   CHARGE   - positive (+1), negative (-1) or neutral (0) at body pH.
#              Changing charge can break bonds that hold the protein together.
HYDRO = dict(zip(AA, [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5,
                      3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2]))
VOLUME = dict(zip(AA, [88.6, 173.4, 114.1, 111.1, 108.5, 143.8, 138.4, 60.1, 153.2, 166.7,
                       166.7, 168.6, 162.9, 189.9, 112.7, 89.0, 116.1, 227.8, 193.6, 140.0]))
POLARITY = dict(zip(AA, [8.1, 10.5, 11.6, 13.0, 5.5, 10.5, 12.3, 9.0, 10.4, 5.2,
                         4.9, 11.3, 5.7, 5.2, 8.0, 9.2, 8.6, 5.4, 6.2, 5.9]))
CHARGE = {aa: {"D": -1, "E": -1, "K": 1, "R": 1}.get(aa, 0) for aa in AA}

# =============================================================================
# PRESETS (which columns each menu option trains on)
# =============================================================================
# Each preset gives the models a different group of "clues" about the
# mutation. Training on one group at a time shows which clues are actually
# useful for telling harmful mutations from harmless ones.
PRESETS = {
    # Option 1 - "How unusual is this swap?"
    # Uses only the BLOSUM62 score: does nature often make this same swap
    # without causing problems?
    "1": ("Substitution score", ["blosum62"]),

    # Option 2 - "How different are the old and new amino acids?"
    # Compares water-avoidance, size, polarity and charge before and after
    # the mutation. Big differences are more likely to damage the protein.
    "2": ("Physicochemical changes", ["hydrophobicity_change", "volume_change",
                                      "polarity_change", "charge_change"]),

    # Option 3 - "Is one of the 'special' amino acids involved?"
    # Yes/no flags for amino acids with unusual jobs in a protein:
    #   proline   - creates sharp bends in the protein chain
    #   glycine   - the smallest, lets the chain twist into tight spaces
    #   cysteine  - forms bridges that lock the protein's shape in place
    #   aromatic  - bulky ring-shaped ones (F, W, Y) that help hold the core
    # Adding or removing one of these often has a big effect.
    "3": ("Special amino acids", ["proline_involved", "glycine_involved",
                                  "cysteine_involved", "aromatic_involved"]),

    # Option 4 - "Where in the protein is the change?"
    # The position of the mutation along the protein chain.
    "4": ("Protein position", ["log_position"]),
}
# Option 5 - "Use every clue together"
# Combines all the columns from options 1-4, so we can see whether the
# models do better with all the information at once.
ALL_COLUMNS = [col for _, cols in PRESETS.values() for col in cols]
PRESETS["5"] = ("All columns", ALL_COLUMNS)


# =============================================================================
# FEATURES (turning a mutation's name into numbers)
# =============================================================================
# ClinVar names include the protein change, e.g.
# "NM_000546.6(TP53):c.524G>A (p.Arg175His)"  ->  Arg, 175, His
# meaning: at position 175 in the TP53 protein, Arginine became Histidine.
# This pattern finds that "p.Arg175His" part in the text.
PATTERN = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\b")


def parse_protein_change(text):
    """
    Read a protein change like "p.Arg175His" and return ("R", 175, "H").

    Returns None if the text is not a single amino acid swap (missense), for
    example when the mutation stops the protein early (written "Ter") or
    doesn't change the amino acid at all. Those are skipped.
    """
    match = PATTERN.search(str(text))
    if match is None:
        return None
    ref, alt = THREE_TO_ONE.get(match.group(1)), THREE_TO_ONE.get(match.group(3))
    if ref is None or alt is None or ref == alt:     # stop codons (Ter) are skipped
        return None
    return ref, int(match.group(2)), alt


def make_features(ref, pos, alt):
    """
    Describe one mutation as numbers the models can learn from.

    ref = the original amino acid, pos = its position, alt = the new amino acid.
    Every value below is one column used by the presets above.
    """
    return {
        # How common this swap is in nature (negative = rare = suspicious)
        "blosum62": BLOSUM62[(ref, alt)],
        # New value minus old value for each physical property
        "hydrophobicity_change": HYDRO[alt] - HYDRO[ref],
        "volume_change": VOLUME[alt] - VOLUME[ref],
        "polarity_change": POLARITY[alt] - POLARITY[ref],
        "charge_change": CHARGE[alt] - CHARGE[ref],
        # 1 if the special amino acid is either the old or the new one, else 0
        "proline_involved": int("P" in (ref, alt)),
        "glycine_involved": int("G" in (ref, alt)),
        "cysteine_involved": int("C" in (ref, alt)),
        "aromatic_involved": int(ref in "FWY" or alt in "FWY"),
        # Position is "logged" so very long proteins (position 5000) don't
        # overpower short ones (position 50) just because the number is bigger
        "log_position": np.log1p(pos),
    }


# =============================================================================
# PART 1: LOAD AND CLEAN THE CLINVAR DATA
# =============================================================================
def load_data():
    """
    Load the mutations we train on.

    The first run reads the full ClinVar file and keeps only the mutations we
    can trust, then saves them to a small cache file. Later runs just read
    the cache, which takes seconds.
    """
    print("=" * 70)
    print("PART 1: LOADING CLINVAR DATA")
    print("=" * 70)

    if os.path.exists(CACHE_PATH):
        print(f"Using cached data from {CACHE_PATH}")
        df = pd.read_csv(CACHE_PATH)
    else:
        if not os.path.exists(RAW_PATH):
            raise FileNotFoundError(
                f"Could not find '{RAW_PATH}'. Download variant_summary.txt.gz from "
                "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/ "
                "and place it in the data/ folder.")
        print(f"Reading {RAW_PATH} (first run takes a few minutes) ...")
        # ClinVar rates how well each classification was reviewed with 0-4
        # "gold stars". We only keep 2 stars or more (several labs agreed, an
        # expert panel reviewed it, or it is in official guidelines) so the
        # models learn from reliable answers.
        good_review = ["criteria provided, multiple submitters, no conflicts",
                       "reviewed by expert panel", "practice guideline"]
        # The answer we want the models to learn: 0 = harmless, 1 = harmful.
        # "Uncertain" or conflicting classifications are left out because we
        # don't know the right answer for them.
        labels = {"Pathogenic": 1, "Likely pathogenic": 1, "Pathogenic/Likely pathogenic": 1,
                  "Benign": 0, "Likely benign": 0, "Benign/Likely benign": 0}
        kept = []
        # The file has millions of rows, too many to load at once, so we read
        # it 250,000 rows at a time and keep only the rows we need.
        for chunk in pd.read_csv(RAW_PATH, sep="\t", dtype=str, chunksize=250_000):
            # ClinVar renamed this column in newer files, so accept either name
            sig = "ClinicalSignificance" if "ClinicalSignificance" in chunk else "GermlineClassification"
            chunk = chunk[(chunk["Assembly"] == "GRCh38")   # current human genome map only (avoids duplicates)
                          & (chunk["Type"] == "single nucleotide variant")   # one-letter DNA typos only
                          & (chunk["ReviewStatus"].isin(good_review))        # 2+ star reviews only
                          & (chunk[sig].isin(labels))]   # drops uncertain/conflicting
            # Keep only mutations that swap one amino acid for another
            parsed = chunk["Name"].map(parse_protein_change)
            chunk = chunk[parsed.notna()]
            parsed = parsed[parsed.notna()]
            kept.append(pd.DataFrame({
                "variation_id": chunk["VariationID"].values,
                "gene": chunk["GeneSymbol"].values,
                "ref": [p[0] for p in parsed],        # original amino acid
                "position": [p[1] for p in parsed],   # where in the protein
                "alt": [p[2] for p in parsed],        # new amino acid
                "label": chunk[sig].map(labels).values,   # 0 = Benign, 1 = Pathogenic
            }))
        # The same mutation can be listed more than once; keep one copy
        df = pd.concat(kept).drop_duplicates(subset="variation_id")
        df.to_csv(CACHE_PATH, index=False)
        print(f"Saved {len(df):,} variants to {CACHE_PATH} for faster runs next time")

    # Optionally use a random subset for quicker test runs (see SETTINGS)
    if SAMPLE_SIZE is not None and len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    # Work out all the feature columns for every mutation
    feats = pd.DataFrame([make_features(r, p, a)
                          for r, p, a in zip(df["ref"], df["position"], df["alt"])])
    df = pd.concat([df.reset_index(drop=True), feats], axis=1)

    print(f"{len(df):,} missense variants from {df['gene'].nunique():,} genes")
    # Shows what share of the data is harmless vs harmful. If one side is much
    # bigger, a model could score well just by always guessing that side.
    print("\nClass balance (0 = Benign, 1 = Pathogenic):")
    print(df["label"].value_counts(normalize=True).round(3).to_string())
    return df


def split_by_gene(df, test_size):
    """
    Split the data into a training set and a testing set by GENE.

    Every gene goes entirely into train OR test, so the models are tested on
    genes they have never seen. If mutations from the same gene appeared in
    both, the models could "recognise" the gene instead of learning real
    patterns, and their scores would look better than they really are
    (this is called data leakage).
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, groups=df["gene"]))
    return df.iloc[train_idx], df.iloc[test_idx]


# =============================================================================
# PART 2: PYTORCH NEURAL NETWORK
# =============================================================================
class NeuralNetwork:
    """
    A small neural network built with PyTorch.

    It is wrapped so it can be used the same way as the scikit-learn models
    (fit to train, predict to classify, predict_proba for a confidence score).
    It also records its loss after every epoch so we can chart how well it
    is learning.
    """

    def __init__(self, epochs=30):
        # One epoch = one full pass through all the training data.
        # We tested 5, 10 and 30 epochs: 30 scored best on the presets with
        # several columns and only takes a few seconds.
        self.epochs = epochs
        # Loss = how wrong the network's guesses are (lower is better)
        self.train_losses, self.val_losses = [], []

    def fit(self, X, y, X_val, y_val):
        """
        Train the network.

        X, y         - training data and its correct answers
        X_val, y_val - separate validation data, used only to check after each
                       epoch that the network is learning general patterns
                       rather than memorising the training data
        """
        torch.manual_seed(RANDOM_STATE)
        # PyTorch works with "tensors" (its own array type), so convert the data
        X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y.values, dtype=torch.float32)
        X_val = torch.tensor(X_val, dtype=torch.float32)
        y_val = torch.tensor(y_val.values, dtype=torch.float32)

        # The network: input columns -> 32 neurons -> 16 neurons -> 1 output.
        # The output is a score that is turned into P(Pathogenic) later.
        # ReLU lets the network learn patterns that aren't simple straight lines.
        self.model = nn.Sequential(
            nn.Linear(X.shape[1], 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1),
        )
        # There are fewer harmful mutations than harmless ones, so mistakes on
        # harmful ones are counted more heavily. Without this the network could
        # mostly guess "Benign" and miss harmful mutations (low recall).
        pos_weight = torch.tensor([(len(y) - y.sum()) / y.sum()])
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        # Adam adjusts the network's weights a little after every batch
        # (lr = learning rate, how big each adjustment is)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        for epoch in range(self.epochs):
            # Training: shuffle the data, then learn from 256 mutations at a time
            self.model.train()
            for batch in torch.randperm(len(X)).split(256):
                optimizer.zero_grad()                  # clear the last adjustment
                loss = loss_fn(self.model(X[batch]).squeeze(1), y[batch])   # how wrong were we?
                loss.backward()                        # work out how to improve
                optimizer.step()                       # apply the improvement
            # After each epoch, measure loss on training and validation data.
            # If training loss keeps falling but validation loss rises, the
            # network is memorising instead of learning (overfitting).
            self.model.eval()
            with torch.no_grad():
                self.train_losses.append(loss_fn(self.model(X).squeeze(1), y).item())
                self.val_losses.append(loss_fn(self.model(X_val).squeeze(1), y_val).item())
        print(f"  Neural network: final train loss {self.train_losses[-1]:.4f}, "
              f"validation loss {self.val_losses[-1]:.4f}")
        return self

    def predict_proba(self, X):
        """Return [P(Benign), P(Pathogenic)] for each mutation (each pair adds up to 1)."""
        with torch.no_grad():
            # sigmoid squeezes the network's raw score into a 0-1 probability
            p = torch.sigmoid(self.model(torch.tensor(X, dtype=torch.float32))).squeeze(1).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """Return 1 (Pathogenic) if P(Pathogenic) is 50% or more, otherwise 0 (Benign)."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# =============================================================================
# PART 3: TRAIN AND COMPARE MODELS ON THE CHOSEN PRESET  (menu options 1-5)
# =============================================================================
def run_preset(df, name, features):
    """
    Train all three models on the columns of one preset, test them on genes
    they have never seen, then print the results and save a chart.

    Returns what is needed for menu option P (predict a new variant): the
    scaler, the trained models and the list of columns they were trained on.
    """
    print("\n" + "=" * 70)
    print(f"PRESET: {name}")
    print("=" * 70)
    print("Training on columns:", ", ".join(features))

    # 80% of genes for training, 20% for testing; part of training for validation
    train, test = split_by_gene(df, test_size=0.20)
    fit, val = split_by_gene(train, test_size=0.15)
    print(f"Training samples: {len(train):,}   Testing samples: {len(test):,}")

    # Scaling puts every column on a similar range (e.g. volume in the
    # hundreds vs charge between -2 and 2) so no column dominates just because
    # its numbers are bigger. The scaler only learns from the training data so
    # nothing about the test data leaks into training.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[features])
    X_fit, X_val, X_test = (scaler.transform(d[features]) for d in (fit, val, test))
    y_train, y_test = train["label"], test["label"]

    # The three models we compare:
    #   Logistic Regression - simple baseline; its coefficients show which
    #                         columns push a prediction towards Pathogenic
    #   Decision Tree       - asks a series of yes/no questions (as in our ML lab)
    #   Neural Network      - the PyTorch model from Part 2
    # class_weight="balanced" counts harmful mutations more heavily, for the
    # same reason as pos_weight in the neural network.
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=RANDOM_STATE),
    }
    trained = {n: m.fit(X_train, y_train) for n, m in models.items()}
    trained["Neural Network"] = NeuralNetwork().fit(X_fit, fit["label"], X_val, val["label"])

    # Test every model on the unseen genes and record its scores:
    #   Accuracy  - share of all predictions that were correct
    #   Precision - when it says "Pathogenic", how often is it right?
    #   Recall    - of the truly harmful mutations, how many did it catch?
    #   ROC-AUC   - how well it ranks harmful above harmless overall
    #               (0.5 = coin flip, 1.0 = perfect)
    results = {}
    for model_name, model in trained.items():
        preds = model.predict(X_test)
        results[model_name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        }
        print(f"\n--- {model_name} ---")
        print(classification_report(y_test, preds, target_names=["Benign", "Pathogenic"],
                                    zero_division=0))
        # The confusion matrix counts right and wrong answers:
        #   top-left = harmless called harmless    top-right = harmless called harmful
        #   bottom-left = harmful called harmless (the most serious mistake)
        #   bottom-right = harmful called harmful
        print("Confusion matrix [rows = actual Benign/Pathogenic, cols = predicted]:")
        print(confusion_matrix(y_test, preds))

    # Summary table of all three models, best recall first
    summary = pd.DataFrame(results).T.sort_values("Recall", ascending=False)
    print("\n" + "=" * 70)
    print(f"MODEL COMPARISON: {name} (pathogenic class, unseen genes)")
    print("=" * 70)
    print(summary.round(4).to_string())
    print("Recall matters most (missing a pathogenic variant is the worst error).")
    print("ROC-AUC of 0.5 means the model is just guessing.")

    # Which columns mattered most: a large positive number pushes predictions
    # towards Pathogenic, a large negative number towards Benign.
    print("\nLogistic Regression coefficients (positive = pushes towards Pathogenic):")
    coefs = pd.Series(trained["Logistic Regression"].coef_[0], index=features)
    print(coefs.sort_values(key=abs, ascending=False).round(3).to_string())

    # Charts: model comparison and neural network loss curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    # Left chart: accuracy, precision and recall for each model, side by side
    summary[["Accuracy", "Precision", "Recall"]].plot(
        kind="bar", ax=ax1, color=["#4c72b0", "#55a868", "#c44e52"], edgecolor="k")
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score on unseen genes")
    ax1.set_title(f"Model comparison: {name}")
    ax1.tick_params(axis="x", rotation=0)
    ax1.legend(loc="upper center", ncol=3)
    # Right chart: the neural network's loss after each epoch. Both lines
    # going down together means it is learning; if validation loss rises
    # while training loss falls, it is memorising (overfitting).
    net = trained["Neural Network"]
    ax2.plot(range(1, len(net.train_losses) + 1), net.train_losses, label="Training loss")
    ax2.plot(range(1, len(net.val_losses) + 1), net.val_losses, label="Validation loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Neural network training")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    # Save the chart as e.g. results_all_columns.png, then show it on screen
    file_name = f"results_{name.lower().replace(' ', '_')}.png"
    plt.savefig(file_name, dpi=150)
    print(f"\nSaved plot to {file_name}")
    plt.show()

    return scaler, trained, features


# =============================================================================
# PART 4: PREDICT NEW VARIANTS  (menu option P)
# =============================================================================
def predict_new(scaler, trained, features):
    """
    Let the user type in their own mutation and see what each model thinks.

    Uses the models from the most recent preset the user trained. The user
    types a protein change in 3-letter format, e.g. p.Arg175His (Arginine at
    position 175 changed to Histidine); the "p." at the start is optional.
    Each model prints Benign or Pathogenic and how confident it is.
    Press Enter on an empty line to return to the menu.
    """
    print("\nEnter a protein change such as p.Arg175His (blank line to go back).")
    while True:
        text = input("  variant> ").strip()
        if not text:                 # empty line -> back to the menu
            return
        # Add "p." if the user left it off, then read the amino acids and position
        parsed = parse_protein_change(text if text.startswith("p.") else "p." + text)
        if parsed is None:
            print("  Could not read that. Use the 3-letter format, e.g. p.Gly12Asp")
            continue
        # Turn the mutation into the same columns and scaling used in training
        x = scaler.transform(pd.DataFrame([make_features(*parsed)])[features])
        for model_name, model in trained.items():
            # P(Pathogenic) is the model's confidence that the mutation is
            # harmful; 0.50 or more is reported as Pathogenic
            p = model.predict_proba(x)[0, 1]
            label = "Pathogenic" if p >= 0.5 else "Benign"
            print(f"    {model_name:<20} {label:<10} P(Pathogenic)={p:.2f}")


# =============================================================================
# MENU
# =============================================================================
def main():
    """
    Load the data once, then show the menu until the user quits.

      1. Substitution score       - train on how unusual the swap is in nature
      2. Physicochemical changes  - train on changes in size, water-avoidance,
                                    polarity and charge
      3. Special amino acids      - train on whether proline, glycine, cysteine
                                    or an aromatic amino acid is involved
      4. Protein position         - train on where in the protein the change is
      5. All columns              - train on every clue from options 1-4
      P. Predict a new variant    - type in a mutation and get a prediction from
                                    the last trained preset
      0. Quit
    """
    df = load_data()
    # Remembers the models from the most recent preset, for option P
    last = None
    while True:
        print("\n" + "=" * 70)
        print("CHOOSE WHICH COLUMNS TO TRAIN ON")
        print("=" * 70)
        # Show options 1-5; the "All columns" option says "every column"
        # instead of listing all ten names
        for key, (name, cols) in PRESETS.items():
            print(f"  {key}. {name:<25} ({', '.join(cols) if len(cols) < 5 else 'every column'})")
        print("  P. Predict a new variant (uses the last trained preset)")
        print("  0. Quit")
        # .upper() means typing "p" works the same as "P"
        choice = input("Choice: ").strip().upper()

        if choice == "0":                    # Quit
            break
        elif choice in PRESETS:              # Options 1-5: train and compare models
            last = run_preset(df, *PRESETS[choice])
        elif choice == "P":                  # Predict a mutation the user types in
            if last is None:                 # nothing trained yet, so no models to ask
                print("Train a preset first.")
            else:
                predict_new(*last)
        else:                                # anything else is not a valid option
            print("Please pick one of the options listed.")


if __name__ == "__main__":
    main()
