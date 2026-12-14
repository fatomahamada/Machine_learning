from __future__ import annotations

import html
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

FIELDS = ["age", "sex", "bmi", "children", "smoker", "region"]
SEXES = ["female", "male"]
YESNO = ["no", "yes"]
REGIONS = ["northeast", "northwest", "southeast", "southwest"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def find_file(*names: str) -> Path:
    for name in names:
        path = _search(name)
        if path is not None:
            return path
    raise FileNotFoundError(
        f"Could not find {' or '.join(repr(n) for n in names)}.\n"
        f"Looked in the models folders, the part_* folders and the gui folder under {ROOT}."
    )


def _search(name: str):
    folders = [
        ROOT / "models" / "numerical",
        ROOT / "models" / "images",
        ROOT / "models" / "text",
        ROOT / "part_a_numerical",
        ROOT / "part_b_images",
        ROOT / "part_c_text",
        ROOT / "models",
        BASE,
        BASE / "models" / "numerical",
        BASE / "models",
    ]
    for folder in folders:
        p = folder / name
        if p.is_file():
            return p.resolve()
    for p in ROOT.rglob(name):
        if p.is_file() and ".git" not in p.parts:
            return p.resolve()
    return None


def find_in(folder: str, name: str) -> Path:
    p = ROOT / folder / name
    if not p.is_file():
        raise FileNotFoundError(2, f"Could not find '{name}' in {ROOT / folder}", str(p))
    return p


def optional_in(folder: str, name: str):
    p = ROOT / folder / name
    return p if p.is_file() else None


class KNNRegressor:
    def __init__(self, k: int = 3):
        self.k = int(k)

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        dist = np.sqrt(((X[:, None, :] - self.X_train[None, :, :]) ** 2).sum(axis=2))
        idx = np.argsort(dist, axis=1)[:, : self.k]
        return self.y_train[idx].mean(axis=1)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def metrics(y, p):
    return {"RMSE": rmse(y, p), "MAE": mae(y, p), "R2": r2(y, p)}


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def validate_record(rec: dict) -> dict:
    rec = {str(k).strip().lower(): str(v).strip() for k, v in rec.items()}
    missing = [f for f in FIELDS if f not in rec or rec[f] == ""]
    if missing:
        raise ValueError("Missing field(s): " + ", ".join(missing))
    try:
        age = float(rec["age"])
        bmi = float(rec["bmi"])
        children = float(rec["children"])
    except ValueError:
        raise ValueError("age, bmi and children must be numbers.")
    sex, smoker, region = rec["sex"].lower(), rec["smoker"].lower(), rec["region"].lower()
    if sex not in SEXES:
        raise ValueError(f"sex must be one of {SEXES}.")
    if smoker not in YESNO:
        raise ValueError(f"smoker must be one of {YESNO}.")
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}.")
    if not 0 <= age <= 120:
        raise ValueError("age must be between 0 and 120.")
    if not 10 <= bmi <= 80:
        raise ValueError("bmi must be between 10 and 80.")
    if not (0 <= children <= 15 and float(children).is_integer()):
        raise ValueError("children must be a whole number between 0 and 15.")
    return {
        "age": int(round(age)), "sex": sex, "bmi": round(bmi, 2),
        "children": int(children), "smoker": smoker, "region": region,
    }


def parse_record(text: str):
    parts = [p.strip() for p in re.split(r"[,;\n]+", text.strip()) if p.strip()]
    if not parts:
        return None
    named = all(("=" in p or ":" in p) for p in parts)
    if named and any(re.split(r"[=:]", p, 1)[0].strip().lower() in FIELDS for p in parts):
        rec = {}
        for p in parts:
            k, v = re.split(r"[=:]", p, 1)
            rec[k.strip().lower()] = v.strip()
        return validate_record(rec)
    if len(parts) == len(FIELDS) and _is_number(parts[0]) and _is_number(parts[2]):
        return validate_record(dict(zip(FIELDS, parts)))
    return None


def detect_kind(raw: str):
    s = raw.strip().strip('"').strip("'")
    if Path(s).suffix.lower() in IMAGE_EXTS:
        if not Path(s).is_file():
            raise ValueError(f"Image file not found:\n{s}")
        return "image", s
    rec = parse_record(raw)
    if rec is not None:
        return "numeric", rec
    return "text", raw.strip()


def describe(kind: str, payload) -> str:
    if kind == "numeric":
        r = payload
        return (f"age {r['age']}, {r['sex']}, bmi {r['bmi']}, {r['children']} child(ren), "
                f"smoker {r['smoker']}, {r['region']}")
    if kind == "image":
        return Path(payload).name
    t = " ".join(payload.split())
    return t if len(t) <= 60 else t[:57] + "..."


def class_scores(names, probs):
    return dict(zip(names, map(float, probs)))


def make_result(label, confidence=None, probs=None, detail=""):
    return {"label": str(label), "confidence": confidence, "probs": probs, "detail": detail}


def score_report(y, pred, labels, average):
    return {"cm": confusion_matrix(y, pred, labels=labels),
            "accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, labels=labels, average=average, zero_division=0))}


class ModelGroup:
    kind = ""
    builders: list = []

    def __init__(self):
        self.models, self.errors = [], []
        for builder in self.builders:
            try:
                self.models.append(builder(self))
            except FileNotFoundError as e:
                self.errors.append(f"{builder.name}: {Path(e.filename).name if e.filename else e} not found")
            except Exception as e:
                self.errors.append(f"{builder.name}: {e}")
        if not self.models:
            raise RuntimeError(f"No {self.kind} model could be loaded.\n" + "\n".join(self.errors))

    @property
    def names(self):
        return [m.name for m in self.models]

    def predict(self, payload) -> list:
        out = []
        for m in self.models:
            try:
                out.append((m.name, m.predict(payload)))
            except Exception as e:
                out.append((m.name, {"error": str(e)}))
        return out


SPAM_KEEP = {'now', 'get', 'stop', 'call', 'free', 'win', 'won', 'winner', 'claim', 'prize', 'urgent', 'today',
             'reply', 'text', 'txt', 'mobile', 'ringtone', 'cash', 'award', 'guaranteed', 'valid'}
SMS_STOP = {'u', 'ur', 'r', 'im', 'dont', 'cant', 'wont', 'ive', 'youre', 'thats', 'its', 'da', 'lor'}
STOP_WORDS = (set(ENGLISH_STOP_WORDS) | SMS_STOP) - SPAM_KEEP

URL_RE = re.compile(
    r'(https?|ftp)://[^\s"]+'
    r'|www\d{0,3}\.[^\s<>"]+'
    r'|(?<![\w@])'
    r'([a-z0-9-]+\.)+'
    r'(com|co|org|net|uk|io|ly|me|tv|info|biz|gl)'
    r'(/[^\s<>"]*)?'
)
EMAIL_RE = re.compile(
    r'(?<![\w.])'
    r'[a-z0-9._%+\-]+'
    r'@'
    r'([a-z0-9\-]+\.)+'
    r'(com|co|org|net|uk|io|ly|me|tv|info|biz|gl|edu|gov|mil|int|in|us|ru|cn|de|fr|xyz|top|club|site|online)'
    r'(?![\w.])'
)
PHONE_RE = re.compile(
    r'(?<![\w])'
    r'\+\d{1,3}[\s.\-]?\d{6,12}'
    r'|0\d{2,4}[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}'
    r'|\b\d{5,8}\b'
    r'(?![\w])'
)


def _replace_tokens(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r'<\s*url\s*>', ' urltoken ', text, flags=re.I)
    text = re.sub(r'<\s*#\s*>', ' numtoken ', text)
    text = re.sub(r'<\s*decimal\s*>', ' decimaltoken ', text, flags=re.I)
    text = re.sub(r'<\s*time\s*>', ' timetoken ', text, flags=re.I)
    return re.sub(r'&[a-zA-Z]+;', ' ', text)


def clean_text(text: str) -> str:
    text = _replace_tokens(text)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.lower()
    text = re.sub(URL_RE, ' urltoken ', text)
    text = re.sub(EMAIL_RE, ' emailtoken ', text)
    text = re.sub(PHONE_RE, ' phonetoken ', text)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r"[^a-z\s']", '', text)
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    words = [w for w in text.split() if w not in STOP_WORDS]
    words = [re.sub(r"'", '', w) for w in words]
    return ' '.join(words)


def _text_classes():
    path = optional_in("models/text", "EncoderData.pkl")
    if path is None:
        return ["ham", "spam"]
    data = joblib.load(path)
    encoder = data["label_encoder"] if isinstance(data, dict) else data
    return [str(c) for c in encoder.classes_]


def _text_tfidf():
    data = joblib.load(find_in("models/text", "tfidf_vectorizer.pkl"))
    return data["tfidf_vectorizer"] if isinstance(data, dict) else data


def _binary_probs(p1: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - p1, p1])


class TextLogistic:
    name = "Logistic Regression"

    def __init__(self, group):
        self.model = joblib.load(find_in("models/text", "logistic_regression_model.pkl"))
        self.classes = group.classes

    def proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X) -> dict:
        probs = self.proba(X)[0]
        best = int(np.argmax(probs))
        return make_result(self.classes[best], float(probs[best]), class_scores(self.classes, probs))

    def predict_many(self, X) -> np.ndarray:
        return self.model.predict(X)


class TextSVM:
    name = "Linear SVM"

    def __init__(self, group):
        self.model = joblib.load(find_in("models/text", "linear_svm.pkl"))
        self.classes = group.classes

    def proba(self, X) -> np.ndarray:
        return _binary_probs(1 / (1 + np.exp(-self.model.decision_function(X))))

    def predict(self, X) -> dict:
        margin = float(self.model.decision_function(X)[0])
        best = int(self.model.predict(X)[0])
        probs = self.proba(X)[0]
        return make_result(self.classes[best], probs=class_scores(self.classes, probs),
                           detail=f"margin {margin:+.2f}")

    def predict_many(self, X) -> np.ndarray:
        return self.model.predict(X)


class TextEnsemble:
    name = "Ensemble"

    def __init__(self, group):
        self.lr = next((m for m in group.models if isinstance(m, TextLogistic)), None)
        self.svm = next((m for m in group.models if isinstance(m, TextSVM)), None)
        if self.lr is None or self.svm is None:
            raise ValueError("needs both the Logistic Regression and the Linear SVM models")
        self.classes = group.classes

    def proba(self, X) -> np.ndarray:
        return (self.lr.proba(X) + self.svm.proba(X)) / 2

    def predict(self, X) -> dict:
        probs = self.proba(X)[0]
        best = int(np.argmax(probs))
        return make_result(self.classes[best], float(probs[best]), class_scores(self.classes, probs),
                           "soft voting")

    def predict_many(self, X) -> np.ndarray:
        return np.argmax(self.proba(X), axis=1)


class TextModels(ModelGroup):
    kind = "text"
    builders = [TextLogistic, TextSVM, TextEnsemble]

    def __init__(self):
        self.classes = _text_classes()
        self.tfidf = _text_tfidf()
        self._test = None
        super().__init__()

    def predict(self, text: str) -> list:
        clean = clean_text(text)
        if not clean:
            return [(m.name, {"error": "nothing left after cleaning (only stop words or symbols)"})
                    for m in self.models]
        X = self.tfidf.transform([clean])
        results = super().predict(X)
        if X.nnz == 0:
            for _, r in results:
                if "error" not in r:
                    r["detail"] = "  |  ".join(filter(None, [r["detail"], "no known words"]))
        return results

    def test_set(self):
        if self._test is None:
            data = joblib.load(find_in("models/text", "data_splits_.pkl"))
            self._test = (data["x_test_tfidf"], np.asarray(data["y_test"]))
        return self._test

    def test_report(self) -> dict:
        x, y = self.test_set()
        reports = {}
        for m in self.models:
            try:
                reports[m.name] = score_report(y, m.predict_many(x), [0, 1], "binary")
            except Exception as e:
                reports[m.name] = {"error": str(e)}
        return {"labels": self.classes, "reports": reports}


def center_crop(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def hog_length(size: int) -> int:
    blocks = size // 8 - 1
    return blocks * blocks * 36 if blocks > 0 else 0


class ImageFeatures:
    HSV_BINS = (32, 16, 16)

    def __init__(self):
        path = optional_in("models/images", "pca.pkl")
        self.pca = joblib.load(path) if path is not None else None
        self.size = int(round((self.pca.n_features_in_ / 3) ** 0.5)) if self.pca is not None else None

    @property
    def available(self) -> bool:
        return self.pca is not None

    @property
    def length(self) -> int:
        return hog_length(self.size) + sum(self.HSV_BINS) + int(self.pca.n_components_)

    def _hog(self, image: np.ndarray) -> np.ndarray:
        return hog(image.mean(axis=2), orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm="L2-Hys")

    def _hsv(self, image: np.ndarray) -> np.ndarray:
        hsv = rgb2hsv(image)
        parts = [np.histogram(hsv[:, :, i], bins=b, range=(0, 1))[0] for i, b in enumerate(self.HSV_BINS)]
        return np.concatenate(parts) / (self.size * self.size)

    def transform(self, pixels: np.ndarray) -> np.ndarray:
        pixels = np.atleast_2d(pixels)
        images = pixels.reshape(-1, self.size, self.size, 3)
        hogs = np.array([self._hog(im) for im in images])
        hsvs = np.array([self._hsv(im) for im in images])
        return np.concatenate([hogs, hsvs, self.pca.transform(pixels)], axis=1)


def load_pixels(path: str, side: int, crop: bool) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if crop:
            img = center_crop(img)
        img = img.resize((side, side))
    return (np.asarray(img, dtype=np.float32) / 255.0).reshape(1, -1)


class ImageSource:
    def __init__(self, feats: ImageFeatures, path: str):
        self.feats, self.path, self._cache = feats, path, {}

    def features(self) -> np.ndarray:
        if "features" not in self._cache:
            if not self.feats.available:
                raise FileNotFoundError("models/images/pca.pkl is missing, so the HOG + HSV + PCA features cannot be built.")
            self._cache["features"] = self.feats.transform(load_pixels(self.path, self.feats.size, True))
        return self._cache["features"]

    def raw(self, side: int) -> np.ndarray:
        key = ("raw", side)
        if key not in self._cache:
            self._cache[key] = load_pixels(self.path, side, False)
        return self._cache[key]


class ImageTestSet:
    def __init__(self, feats: ImageFeatures):
        self.feats = feats
        self.prepared = None
        path = optional_in("models/images", "features_for_knn_kmeans.pkl")
        if path is not None:
            self.prepared = joblib.load(path)
        self.splits = joblib.load(find_in("models/images", "data_splits.pkl"))
        src = self.prepared or self.splits
        self.y_train = np.asarray(src["y_train"])
        self.y_valid = np.asarray(src["y_valid"])
        self.y_test = np.asarray(src["y_test"])
        self._features = None

    def features(self) -> np.ndarray:
        if self._features is None:
            if self.prepared is not None:
                self._features = np.asarray(self.prepared["x_test"])
            else:
                if not self.feats.available:
                    raise FileNotFoundError("pca.pkl is missing, so the test features cannot be built.")
                x = np.asarray(self.splits["x_test_scaled"])
                if x.shape[1] != self.feats.size * self.feats.size * 3:
                    raise ValueError("models/images/data_splits.pkl was made with a different image size than pca.pkl. Re-run the image notebooks.")
                self._features = self.feats.transform(x)
        return self._features

    def raw(self, side: int) -> np.ndarray:
        x = np.asarray(self.splits["x_test_scaled"])
        if x.shape[1] != side * side * 3:
            raise ValueError("The saved image test set was made with a different image size than this model.")
        return x


class ImageLogistic:
    name = "Logistic Regression"
    LEGACY_HOG = 324

    def __init__(self, group):
        self.model = joblib.load(find_in("models/images", "logistic_regression.pkl"))
        scaler_path = optional_in("models/images", "logistic_scaler.pkl")
        self.scaler = joblib.load(scaler_path) if scaler_path is not None else None
        self.classes = [str(c) for c in self.model.classes_]
        n = int(self.model.n_features_in_)
        feats = group.feats
        self.mode = "features" if feats.available and n == feats.length else "raw"
        if self.mode == "raw":
            self.legacy_hog = n == 32 * 32 * 3 + self.LEGACY_HOG
            pixels = n - self.LEGACY_HOG if self.legacy_hog else n
            self.side = int(round((pixels / 3) ** 0.5))
            if self.side * self.side * 3 != pixels:
                raise ValueError(f"the model expects {n} features; re-run improved_preprocessing.ipynb so pca.pkl matches it.")

    def _inputs(self, src) -> np.ndarray:
        if self.mode == "features":
            x = src.features()
        else:
            x = src.raw(self.side)
            if self.legacy_hog:
                hogs = np.array([hog(r.reshape(self.side, self.side, 3).mean(axis=2), orientations=9,
                                     pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
                                 for r in x])
                x = np.concatenate([x, hogs], axis=1)
        return self.scaler.transform(x) if self.scaler is not None else x

    def predict(self, src) -> dict:
        probs = self.model.predict_proba(self._inputs(src))[0]
        best = int(np.argmax(probs))
        return make_result(self.classes[best], float(probs[best]), class_scores(self.classes, probs))

    def predict_many(self, src) -> np.ndarray:
        return self.model.predict(self._inputs(src))


class ImageKNN:
    name = "KNN"

    def __init__(self, group):
        data = joblib.load(find_in("models/images", "knn_model.pkl"))
        self.model, self.scaler, self.encoder = data["model"], data["scaler"], data["label_encoder"]
        self.k, self.weights, self.metric = data.get("best_k"), data.get("best_weights"), data.get("best_metric")
        self.classes = [str(c) for c in self.encoder.classes_]
        if not group.feats.available or self.scaler.n_features_in_ != group.feats.length:
            raise ValueError("knn_model.pkl does not match pca.pkl; re-run improved_preprocessing.ipynb and update_knn.ipynb.")

    def predict(self, src) -> dict:
        probs = self.model.predict_proba(self.scaler.transform(src.features()))[0]
        best = int(np.argmax(probs))
        return make_result(self.classes[best], float(probs[best]), class_scores(self.classes, probs),
                           f"k={self.k}, {self.weights}, {self.metric}")

    def predict_many(self, src) -> np.ndarray:
        return self.encoder.inverse_transform(self.model.predict(self.scaler.transform(src.features())))


class ImageKMeans:
    name = "K-Means"

    def __init__(self, group):
        data = joblib.load(find_in("models/images", "kmeans_model.pkl"))
        self.model = data["model"] if isinstance(data, dict) else data
        if not group.feats.available or self.model.n_features_in_ != group.feats.length:
            raise ValueError("kmeans_model.pkl does not match pca.pkl; re-run improved_preprocessing.ipynb and update_kmeans.ipynb.")
        y_train = group.train_labels()
        if len(y_train) != len(self.model.labels_):
            raise ValueError("the saved training labels do not line up with the K-Means clusters.")
        fallback = pd.Series(y_train).mode()[0]
        self.mapping = {}
        for c in range(self.model.n_clusters):
            members = y_train[self.model.labels_ == c]
            self.mapping[c] = pd.Series(members).mode()[0] if len(members) else fallback
        self.mapping = {c: str(v) for c, v in self.mapping.items()}

    def predict(self, src) -> dict:
        cluster = int(self.model.predict(src.features())[0])
        return make_result(self.mapping[cluster], detail=f"cluster {cluster} of {self.model.n_clusters}")

    def predict_many(self, src) -> np.ndarray:
        return np.array([self.mapping[int(c)] for c in self.model.predict(src.features())])


class ImageModels(ModelGroup):
    kind = "image"
    builders = [ImageLogistic, ImageKNN, ImageKMeans]

    def __init__(self):
        self.feats = ImageFeatures()
        self._test = None
        super().__init__()
        self.classes = self.models[0].classes if hasattr(self.models[0], "classes") else []

    def train_labels(self) -> np.ndarray:
        return self.test_set().y_train

    def test_set(self) -> ImageTestSet:
        if self._test is None:
            self._test = ImageTestSet(self.feats)
        return self._test

    def predict(self, image_path: str) -> list:
        return super().predict(ImageSource(self.feats, image_path))

    def test_report(self) -> dict:
        test = self.test_set()
        labels = self.classes or sorted(map(str, np.unique(test.y_test)))
        reports = {}
        for m in self.models:
            try:
                reports[m.name] = score_report(test.y_test, m.predict_many(test), labels, "macro")
            except Exception as e:
                reports[m.name] = {"error": str(e)}
        counts = {name: [int(np.sum(y == c)) for c in labels]
                  for name, y in (("Training", test.y_train), ("Validation", test.y_valid), ("Testing", test.y_test))}
        return {"labels": labels, "reports": reports, "counts": counts}


class NumericalModels:
    def __init__(self):
        splits = joblib.load(find_file("numericalPreprocessing.pkl"))
        self.scaler = splits["scaler"]
        self.feature_names = list(splits["feature_names"])
        self.X_train = np.asarray(splits["x_train_scaled"], float)
        self.y_train = np.asarray(splits["y_train"], float)
        self.X_valid = np.asarray(splits["x_valid_scaled"], float)
        self.y_valid = np.asarray(splits["y_valid"], float)
        self.X_test = np.asarray(splits["x_test_scaled"], float)
        self.y_test = np.asarray(splits["y_test"], float)

        payload = joblib.load(find_in("models/numerical", "knn.pkl"))
        self.knn = KNNRegressor(payload["k"]).fit(payload["X_train"], payload["y_train"])
        self.best_k = self.knn.k

        self.lr = joblib.load(find_file("linearRegression.pkl"))

        self._test_cache = None
        self._k_cache = None

    def encode(self, rec: dict) -> np.ndarray:
        row = {
            "age": rec["age"], "sex": 1 if rec["sex"] == "female" else 0, "bmi": rec["bmi"],
            "children": rec["children"], "smoker": 1 if rec["smoker"] == "yes" else 0,
            "region_northwest": int(rec["region"] == "northwest"),
            "region_southeast": int(rec["region"] == "southeast"),
            "region_southwest": int(rec["region"] == "southwest"),
        }
        df = pd.DataFrame([[row[c] for c in self.feature_names]], columns=self.feature_names)
        return self.scaler.transform(df)

    def predict(self, rec: dict) -> dict:
        x = self.encode(rec)
        return {"knn": float(self.knn.predict(x)[0]), "lr": float(self.lr.predict(x)[0])}

    def test_predictions(self):
        if self._test_cache is None:
            self._test_cache = (self.y_test, self.knn.predict(self.X_test), self.lr.predict(self.X_test))
        return self._test_cache

    def k_curve(self, max_k: int = 30):
        if self._k_cache is None:
            ks = list(range(1, max_k + 1))
            scores = [rmse(self.y_valid, KNNRegressor(k).fit(self.X_train, self.y_train).predict(self.X_valid))
                      for k in ks]
            self._k_cache = (ks, scores)
        return self._k_cache

    def saved_subjects(self):
        raw = self.scaler.inverse_transform(self.X_test)
        col = {c: i for i, c in enumerate(self.feature_names)}
        subjects = []
        for i, r in enumerate(raw):
            region = "northeast"
            for name in ("northwest", "southeast", "southwest"):
                if r[col[f"region_{name}"]] > 0.5:
                    region = name
            subjects.append({
                "record": {
                    "age": int(round(r[col["age"]])), "sex": "female" if r[col["sex"]] > 0.5 else "male",
                    "bmi": round(float(r[col["bmi"]]), 2), "children": int(round(r[col["children"]])),
                    "smoker": "yes" if r[col["smoker"]] > 0.5 else "no", "region": region,
                },
                "actual": float(self.y_test[i]),
            })
        return subjects
