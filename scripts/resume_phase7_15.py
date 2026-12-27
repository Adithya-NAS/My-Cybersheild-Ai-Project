
import inspect
import joblib
import numpy as np
from pathlib import Path

import phase7_15_text_improve as original

saved = (
    original.ROOT / "models" / "candidates"
    / "phase7_15_20261225_002935"
)

assert saved.is_dir()

word_path = saved / "word_vectorizer.pkl"
char_path = saved / "char_vectorizer.pkl"
label_path = saved / "label_map.pkl"

for path in [word_path, char_path, label_path]:
    assert path.is_file(), f"Missing: {path}"

# Load only our locally generated artifacts.
word = joblib.load(word_path)
char = joblib.load(char_path)
labels = joblib.load(label_path)

assert labels == original.LABEL_MAP
assert len(word.vocabulary_) <= 20000
assert len(char.vocabulary_) <= 30000

print("Saved vectorizers loaded successfully.")

source = inspect.getsource(original.main)

replacements = [
    (
        'Xtr_word = word.fit_transform(tr)',
        'word = saved_word\n    '
        'Xtr_word = word.transform(tr)'
    ),
    (
        'Xtr_char = char.fit_transform(tr)',
        'char = saved_char\n    '
        'Xtr_char = char.transform(tr)'
    ),
]

for old, new in replacements:
    assert source.count(old) == 1, (
        f"Original script mismatch: {old}"
    )
    source = source.replace(old, new, 1)

original.saved_word = word
original.saved_char = char

original.OUT = saved.parent / (
    "phase7_15_resumed_" + original.RUN
)

print("Original checkpoint:", saved)
print("New output folder:", original.OUT)
print("Skipping TF-IDF fitting.")
print("Rebuilding feature matrices.")

exec(
    compile(source, "<resume_main>", "exec"),
    original.__dict__
)

original.main()
